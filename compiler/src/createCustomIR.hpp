#pragma once

#include <string>
#include <unordered_map>
#include <cstring>
#include <filesystem>
#include <vector>
#include "google/protobuf/repeated_field.h"
#include "layerTypes.hpp"
#include "onnx/onnx-ml.pb.h"

class OnnxImporter {
   public:
    OnnxImporter() = default;
    IR importOnnxModel(const std::string& modelPath);

   private:
    onnx::GraphProto graph_;
    IR ir_;
    std::filesystem::path modelDir_;
    std::unordered_map<std::string, TensorId> tensorMap_;
    std::unordered_map<std::string, const onnx::ValueInfoProto*>
    buildValueInfoLookup();

    void mapTensorId();
    void readExternalData(const onnx::TensorProto& init,
                          std::vector<std::byte>& values);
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