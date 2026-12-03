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
    float alpha;
    float beta;
    int transA;
    int transB;
};

using TensorId = int;
enum class DType { F32, F64, I64 };

inline std::string DTypeToString(DType type) {
    switch (type) {
        case DType::F32:
            return "f32";
        case DType::F64:
            return "f64";
        case DType::I64:
            return "i64";
    }
}

inline size_t getDTypeSize(DType type) {
    switch (type) {
        case DType::F32:
            return 4;
        case DType::F64:
            return 8;
        case DType::I64:
            return 8;
    }
    return 0;
}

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

inline std::string opKindToString(OpKind kind) {
    switch (kind) {
        case OpKind::Conv:
            return "Conv";
        case OpKind::Relu:
            return "Relu";
        case OpKind::Add:
            return "Add";
        case OpKind::MaxPool:
            return "MaxPool";
        case OpKind::ReduceMean:
            return "ReduceMean";
        case OpKind::Reshape:
            return "Reshape";
        case OpKind::Gemm:
            return "Gemm";
        default:
            return "Unknown";
    }
};

struct Node {
    OpKind kind;
    std::string name;
    std::vector<TensorId> inputs;
    std::vector<TensorId> outputs;

    std::variant<std::monostate, ConvAttr, PoolAttr, GemmAttr> attrs;
};

struct IROverview {
    std::string name;
    int conv = 0;
    int relu = 0;
    int add = 0;
    int maxPool = 0;
    int gemm = 0;
    int reduceMean = 0;
    int reshape = 0;

    int nodes() {
        return conv + relu + add + maxPool + gemm + reduceMean + reshape;
    }
};

struct IR {
    IROverview overview;
    std::vector<Node> nodes;
    std::vector<TensorInfo> tensors;
    std::vector<TensorId> graph_inputs;
    std::vector<TensorId> graph_outputs;
};