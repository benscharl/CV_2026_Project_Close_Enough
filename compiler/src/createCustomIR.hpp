#pragma once

#include <string>
#include <unordered_map>

#include "layerTypes.hpp"
#include "onnx/onnx-ml.pb.h"

class OnnxImporter {
   public:
    OnnxImporter() = default;
    void importOnnxModel(const std::string& modelPath);

   private:
    onnx::GraphProto graph_;
    std::unordered_map<std::string, TensorId> tensors_;
    std::unordered_map<std::string, TensorId> mapTensorId();
    std::vector<Node> extractNodes();

    WindowAttr extractWindowValues(const onnx::NodeProto& node);
    Graph createIR();
    int extractIValue(const std::string& valueName,
                      const onnx::NodeProto& node);

    void parseInputOutput(const onnx::NodeProto& node, Node& irNode);
    void importModelFromPath(const std::string& modelPath);
};