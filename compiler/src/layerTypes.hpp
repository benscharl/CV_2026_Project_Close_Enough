#pragma once

#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "onnx/onnx-ml.pb.h"

struct WindowAttr {
    int dilations;
    int kernelShape;
    int pads;
    int strides;
};

struct ConvAttr {
    WindowAttr convWindow;
    int group;
};

struct PoolAttr {
    WindowAttr poolWindow;
    int ceilMode;
};

struct GemmAttr {
    int alpha;
    int beta;
    int transA;
    int transB;
};

using TensorId = int;
enum class DType { F32, F64, I64 };

inline DType getTypeFromOnnx(int t) {
    switch (t) {
        case onnx::TensorProto::INT64:
            return DType::I64;
        case onnx::TensorProto::FLOAT:
            return DType::F32;
        case onnx::TensorProto::DOUBLE:
            return DType::F64;
        default:
            throw std::runtime_error(std::to_string(t) + " not supported");
    }
}

struct TensorInfo {
    std::string name;
    DType dtype;
    int dims;
    std::vector<int> shape;
    std::vector<std::byte> values;
};

enum class OpKind {
    Conv,
    Relu,
    Add,
    MaxPool,
    ReduceMean,
    Reshape,
    Gemm,
};

struct Node {
    OpKind kind;
    std::string name;
    std::vector<TensorId> inputs;
    std::vector<TensorId> outputs;

    std::variant<std::monostate, ConvAttr, PoolAttr, GemmAttr> attrs;
};

struct IR {
    std::vector<Node> nodes;
    std::vector<TensorInfo> tensors;
    std::vector<TensorId> graph_inputs;
    std::vector<TensorId> graph_outputs;
};