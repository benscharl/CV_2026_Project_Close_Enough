#pragma once

#include <string>
#include <unordered_map>

#include "google/protobuf/repeated_field.h"
#include "layerTypes.hpp"
#include "onnx/onnx-ml.pb.h"

class OnnxImporter {
   public:
    OnnxImporter() = default;
    void importOnnxModel(const std::string& modelPath);

   private:
    onnx::GraphProto graph_;
    IR ir_;
    std::unordered_map<std::string, TensorId> tensorMap_;
    std::unordered_map<std::string, const onnx::ValueInfoProto*>
    buildValueInfoLookup();

    void mapTensorId();
    std::vector<Node> extractNodes();

    WindowAttr extractWindowValues(const onnx::NodeProto& node);
    int extractIValue(const std::string& valueName,
                      const onnx::NodeProto& node);

    void parseInputOutput(const onnx::NodeProto& node, Node& irNode);
    void importModelFromPath(const std::string& modelPath);

    template <typename T>
    void copyBytes(std::vector<std::byte>& out,
                   const google::protobuf::RepeatedField<T>& src) {
        out.resize(src.size() * sizeof(T));
        std::memcpy(out.data(), src.data(), out.size());
    }
};