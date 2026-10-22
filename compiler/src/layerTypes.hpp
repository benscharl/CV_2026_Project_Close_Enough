#pragma once

#include <unordered_map>
#include <variant>
#include <vector>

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
enum class DType { F16, F32, F64, I64 };

struct TensorInfo {
    std::string name;
    int dims;
    std::vector<int> shape;
    std::vector<float> values;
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