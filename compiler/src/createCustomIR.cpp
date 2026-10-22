#include "createCustomIR.hpp"

#include <onnx/checker.h>
#include <onnx/shape_inference/implementation.h>

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "layerTypes.hpp"
#include "onnx/onnx-ml.pb.h"

void OnnxImporter::importOnnxModel(const std::string& modelPath) {
    importModelFromPath(modelPath);
    tensors_ = mapTensorId();
    std::vector<Node> nodes = extractNodes();
    std::cout << "test";
}

WindowAttr OnnxImporter::extractWindowValues(const onnx::NodeProto& node) {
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
    for (const onnx::AttributeProto& attr : node.attribute()) {
        const std::string& attrName = attr.name();
        if (attrName == valueName) return attr.i();
    }

    throw std::runtime_error(valueName + " couldn't be found in " +
                             node.name());
}

std::unordered_map<std::string, TensorId> OnnxImporter::mapTensorId() {
    std::unordered_map<std::string, TensorId> tensors;
    for (const auto& in : graph_.input()) {
        tensors.try_emplace(in.name(), static_cast<TensorId>(tensors.size()));
    }
    for (const auto& init : graph_.initializer()) {
        tensors.try_emplace(init.name(), static_cast<TensorId>(tensors.size()));
    }

    return tensors;
}

void OnnxImporter::parseInputOutput(const onnx::NodeProto& node, Node& irNode) {
    for (const auto& name : node.input()) {
        if (name.empty()) continue;
        auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            throw std::runtime_error(name + " couldn't be found (input if " +
                                     node.name() + ")");
        }
        irNode.inputs.push_back(it->second);
    }
    for (const auto& name : node.output()) {
        if (name.empty()) continue;
        auto [it, inserted] =
            tensors_.try_emplace(name, static_cast<TensorId>(tensors_.size()));
        if (!inserted) {
            throw std::runtime_error(name + " was produced twice");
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
    onnx::checker::check_model(modelPath);
    onnx::shape_inference::InferShapes(model);
    graph_ = model.graph();
}

std::vector<Node> OnnxImporter::extractNodes() {
    std::vector<Node> nodes;
    for (const onnx::NodeProto& node : graph_.node()) {
        Node irNode;
        const std::string& nodeType = node.op_type();
        if (nodeType == "Conv") {
            irNode.kind = OpKind::Conv;
            WindowAttr window = extractWindowValues(node);
            irNode.attrs = ConvAttr{
                window,
                extractIValue("group", node),
            };

        } else if (nodeType == "MaxPool") {
            irNode.kind = OpKind::MaxPool;
            WindowAttr window = extractWindowValues(node);
            irNode.attrs = PoolAttr{
                window,
                extractIValue("ceil_mode", node),
            };
        } else if (nodeType == "Gemm") {
            irNode.kind = OpKind::Gemm;
            GemmAttr attrs{0, 0, 0, 0};
            for (const onnx::AttributeProto& attr : node.attribute()) {
                const std::string& name = attr.name();
                if (name == "beta")
                    attrs.beta = attr.i();
                else if (name == "transB")
                    attrs.transB = attr.i();
                else if (name == "alpha")
                    attrs.alpha = attr.i();
                else if (name == "transA")
                    attrs.transA = attr.i();
            }
            irNode.attrs = attrs;
        } else if (nodeType == "Relu") {
            irNode.kind = OpKind::Relu;
        } else if (nodeType == "ReduceMean") {
            irNode.kind = OpKind::ReduceMean;
        } else if (nodeType == "Reshape") {
            irNode.kind = OpKind::Reshape;
        } else if (nodeType == "Add") {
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

// void scanOnnx(const std::string& modelPath) {
//     std::cout << node.op_type() << "(" << node.name() << ")\n";
//     std::cout << " inputs:";
//     for (const auto& inName : node.input()) std::cout << inName << ", ";
//     std::cout << " outputs:";
//     for (const auto& outName : node.output())
//         std::cout << " " << outName << std::endl;

//     std::cout << " Attributes: [";
//     for (const auto& attr : node.attribute()) {
//         std::cout << attr.name();
//         std::cout << "normal int: " << attr.i();
//         std::cout << " ints: ";
//         for (const auto& ints : attr.ints()) std::cout << ints << ", ";
//         std::cout << "floats: ";
//         for (const auto& floats : attr.floats()) std::cout << floats << ", ";
//         std::cout << "strings: ";
//         for (const auto& strings : attr.strings()) std::cout << strings << ",
//         ";
//     }
//     std::cout << "]\n";

//     std::cout << "test";
// }