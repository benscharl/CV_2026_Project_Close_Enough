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
    std::vector<int> inputs;
    std::vector<int> outputs;
};