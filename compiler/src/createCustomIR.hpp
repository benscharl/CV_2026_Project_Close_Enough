#pragma once

#include <string>

#include "layerTypes.hpp"
#include "onnx/onnx-ml.pb.h"

void scanOnnx(const std::string& modelPath);
WindowAttr extractWindowValues(const onnx::NodeProto& node);