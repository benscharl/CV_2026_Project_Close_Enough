#include "createCustomIR.hpp"

#include <onnx/checker.h>
#include <onnx/shape_inference/implementation.h>

#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "irPrinter.hpp"
#include "layerTypes.hpp"
#include "onnx/onnx-ml.pb.h"

IR OnnxImporter::importOnnxModel(const std::string& modelPath) {
    importModelFromPath(modelPath);
    mapTensorId();

    ir_.nodes = extractNodes();
    std::unordered_set<std::string> initializerNames;
    for (const auto& init : graph_.initializer()) {
        initializerNames.insert(init.name());
    }
    for (const auto& in : graph_.input()) {
        if (initializerNames.count(in.name()) > 0) continue;
        ir_.graph_inputs.push_back(tensorMap_.at(in.name()));
    }
    for (const auto& out : graph_.output()) {
        ir_.graph_outputs.push_back(tensorMap_.at(out.name()));
    }
    // std::vector<std::byte> testValues = ir_.tensors[58].values;

    // std::vector<float> testRes(testValues.size() / sizeof(float));
    // std::memcpy(testRes.data(), testValues.data(), testValues.size());

    IRPrinter printer(ir_);
    printer.printOverview();

    for (int i = 0; i < ir_.nodes.size(); i++) {
        printer.printNodeInfo(i, ir_.nodes[i]);
    }
    // std::cout << "";
    return ir_;
}

void OnnxImporter::mapTensorId() {
    /*
    Maps every tensor with an ID. The values stored in each tensor are also
    extracted and stored in TensorInfo. Since tensors can be represented with
    different types, the tensor values are encoded with std::byte and decoded
    using their dtype once their values are needed.
    */
    for (const auto& in : graph_.input()) {
        auto [it, inserted] = tensorMap_.try_emplace(
            in.name(), static_cast<TensorId>(tensorMap_.size()));

        if (inserted) {
            std::vector<int> shape;
            for (const auto& s : in.type().tensor_type().shape().dim()) {
                shape.push_back(static_cast<int>(s.dim_value()));
            }

            ir_.tensors.push_back(
                {in.name(),
                 getTypeFromOnnx(in.type().tensor_type().elem_type()),
                 in.type().tensor_type().shape().dim_size(),
                 shape,
                 {}});
        }
    }

    for (const onnx::TensorProto& init : graph_.initializer()) {
        size_t idx = tensorMap_.size();
        auto [it, inserted] =
            tensorMap_.try_emplace(init.name(), static_cast<TensorId>(idx));

        std::vector<int> shape;
        for (const auto& s : init.dims()) shape.push_back(static_cast<int>(s));
        DType dtype = getTypeFromOnnx(init.data_type());
        std::vector<std::byte> values;
        if (init.data_location() == onnx::TensorProto::EXTERNAL) {
            readExternalData(init, values);
        } else if (!init.raw_data().empty()) {
            const std::string& raw = init.raw_data();
            values.resize(raw.size());
            std::memcpy(values.data(), raw.data(), values.size());
        } else {
            switch (dtype) {
                case DType::F32: {
                    const auto& src = init.float_data();
                    copyBytes(values, src);
                    break;
                }
                case DType::F64: {
                    const auto& src = init.double_data();
                    copyBytes(values, src);
                    break;
                }
                case DType::I64: {
                    const auto& src = init.int64_data();
                    copyBytes(values, src);
                    break;
                }
            }
        }

        TensorInfo info = {init.name(), dtype, init.dims().size(),
                           std::move(shape), std::move(values)};

        if (inserted) {
            ir_.tensors.push_back(std::move(info));
        } else {
            ir_.tensors[it->second] = std::move(info);
        }
    }
    std::unordered_map<std::string, const onnx::ValueInfoProto*>
        outputTensorLookup = buildValueInfoLookup();

    for (const auto& node : graph_.node()) {
        for (const auto& outputName : node.output()) {
            if (outputName.empty()) continue;
            auto [it, inserted] = tensorMap_.try_emplace(
                outputName, static_cast<TensorId>(tensorMap_.size()));
            if (inserted) {
                const onnx::ValueInfoProto* outputValue =
                    outputTensorLookup[outputName];

                std::vector<int> shape;
                for (const auto& s :
                     outputValue->type().tensor_type().shape().dim()) {
                    shape.push_back(static_cast<int>(s.dim_value()));
                }
                ir_.tensors.push_back(
                    {outputName,
                     getTypeFromOnnx(
                         outputValue->type().tensor_type().elem_type()),
                     outputValue->type().tensor_type().shape().dim_size(),
                     shape,
                     {}});
            }
        }
    }
}

void OnnxImporter::readExternalData(const onnx::TensorProto& init,
                                    std::vector<std::byte>& values) {
    /*
    Large tensors (e.g. the conv weights) are not stored inside the .onnx file
    but in a separate data file next to it (resnet50.onnx.data). The tensor
    only stores where to find them: the file name ("location"), where its
    bytes start ("offset") and how many bytes it has ("length").
    */
    std::string location;
    size_t offset = 0;
    size_t length = 0;
    for (const auto& entry : init.external_data()) {
        if (entry.key() == "location") {
            location = entry.value();
        } else if (entry.key() == "offset") {
            offset = std::stoull(entry.value());
        } else if (entry.key() == "length") {
            length = std::stoull(entry.value());
        }
    }
    if (location.empty()) {
        throw std::runtime_error("No external data location for " +
                                 init.name());
    }

    if (length == 0) {
        size_t numElements = 1;
        for (const auto& d : init.dims()) numElements *= d;
        length = numElements * getDTypeSize(getTypeFromOnnx(init.data_type()));
    }

    std::filesystem::path dataPath = modelDir_ / location;
    std::ifstream file(dataPath, std::ios::binary);
    if (!file) {
        throw std::runtime_error("External data file couldn't be opened: " +
                                 dataPath.string());
    }

    values.resize(length);
    file.seekg(offset);
    file.read(reinterpret_cast<char*>(values.data()), length);
    if (file.gcount() != static_cast<std::streamsize>(length)) {
        throw std::runtime_error("Couldn't read " + init.name() + " from " +
                                 dataPath.string());
    }
}

std::unordered_map<std::string, const onnx::ValueInfoProto*>
OnnxImporter::buildValueInfoLookup() {
    std::unordered_map<std::string, const onnx::ValueInfoProto*>
        outputTensorLookup;
    for (const auto& valueInfo : graph_.value_info()) {
        outputTensorLookup.try_emplace(valueInfo.name(), &valueInfo);
    }
    for (const auto& graphOutput : graph_.output()) {
        outputTensorLookup.try_emplace(graphOutput.name(), &graphOutput);
    }

    return outputTensorLookup;
}

WindowAttr OnnxImporter::extractWindowValues(const onnx::NodeProto& node) {
    /*
    Extracts the window attributes of every Conv and Pool node.
    */
    WindowAttr window{1, 1, 0, 1};
    for (const onnx::AttributeProto& attr : node.attribute()) {
        const std::string& attrName = attr.name();
        if (attrName == "pads") {
            window.pads = attr.ints(0);
        } else if (attrName == "kernel_shape") {
            window.kernelShape = attr.ints(0);
        } else if (attrName == "strides") {
            window.strides = attr.ints(0);
        } else if (attrName == "dilations") {
            window.dilations = attr.ints(0);
        }
    }

    return window;
}

int OnnxImporter::extractIValue(const std::string& valueName,
                                const onnx::NodeProto& node) {
    /*
    Extracts singular integer values that are sometimes used in the ONNX graph
    to denote the group a node belongs to.
    */
    for (const onnx::AttributeProto& attr : node.attribute()) {
        const std::string& attrName = attr.name();
        if (attrName == valueName) return attr.i();
    }

    throw std::runtime_error(valueName + " couldn't be found in " +
                             node.name());
}

void OnnxImporter::parseInputOutput(const onnx::NodeProto& node, Node& irNode) {
    /*
    Every node has input and output tensors. Each tensor was given an ID and
    stored along with its name, resulting in every node knowing what its input
    and output tensors are.
     */
    for (const auto& name : node.input()) {
        if (name.empty()) continue;
        auto it = tensorMap_.find(name);
        if (it == tensorMap_.end()) {
            throw std::runtime_error(name + " couldn't be found (input at " +
                                     node.name() + ")");
        }
        irNode.inputs.push_back(it->second);
    }
    for (const auto& name : node.output()) {
        if (name.empty()) continue;
        auto it = tensorMap_.find(name);
        if (it == tensorMap_.end()) {
            throw std::runtime_error(name + " couldn't be found (output at " +
                                     node.name() + ")");
        }
        irNode.outputs.push_back(it->second);
    }
}

void OnnxImporter::importModelFromPath(const std::string& modelPath) {
    onnx::ModelProto model;
    std::ifstream in(modelPath, std::ios::binary);
    if (!model.ParseFromIstream(&in)) {
        throw std::runtime_error("ONNX model couldn't be loaded at " +
                                 modelPath);
    }

    ir_.overview.name = std::filesystem::path(modelPath).stem().string();
    modelDir_ = std::filesystem::path(modelPath).parent_path();
    onnx::shape_inference::InferShapes(model);
    graph_ = model.graph();
}

std::vector<Node> OnnxImporter::extractNodes() {
    /*
    Walks through the ONNX graph and analyze every node. It extracts the
    attributes of each node and converts them to the custom Node IR.
     */
    std::vector<Node> nodes;
    for (const onnx::NodeProto& node : graph_.node()) {
        Node irNode;
        const std::string& nodeType = node.op_type();
        if (nodeType == "Conv") {
            ir_.overview.conv++;
            irNode.kind = OpKind::Conv;
            WindowAttr window = extractWindowValues(node);
            irNode.attrs = ConvAttr{
                window,
                extractIValue("group", node),
            };

        } else if (nodeType == "MaxPool") {
            ir_.overview.maxPool++;
            irNode.kind = OpKind::MaxPool;
            WindowAttr window = extractWindowValues(node);
            irNode.attrs = PoolAttr{
                window,
                extractIValue("ceil_mode", node),
            };
        } else if (nodeType == "Gemm") {
            ir_.overview.gemm++;
            irNode.kind = OpKind::Gemm;
            GemmAttr attrs{1.0f, 1.0f, 0, 0};
            for (const onnx::AttributeProto& attr : node.attribute()) {
                const std::string& name = attr.name();
                if (name == "beta")
                    attrs.beta = attr.f();
                else if (name == "transB")
                    attrs.transB = attr.i();
                else if (name == "alpha")
                    attrs.alpha = attr.f();
                else if (name == "transA")
                    attrs.transA = attr.i();
            }
            irNode.attrs = attrs;
        } else if (nodeType == "Relu") {
            ir_.overview.relu++;
            irNode.kind = OpKind::Relu;
        } else if (nodeType == "ReduceMean") {
            ir_.overview.reduceMean++;
            irNode.kind = OpKind::ReduceMean;
        } else if (nodeType == "Reshape") {
            ir_.overview.reshape++;
            irNode.kind = OpKind::Reshape;
        } else if (nodeType == "Add") {
            ir_.overview.add++;
            irNode.kind = OpKind::Add;
        } else {
            throw std::runtime_error("Unsupported op: " + nodeType + " (" +
                                     node.name() + ")");
        }
        irNode.name = node.name();
        parseInputOutput(node, irNode);
        nodes.push_back(std::move(irNode));
    }

    return nodes;
}