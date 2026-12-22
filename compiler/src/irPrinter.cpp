#include "irPrinter.hpp"

#include <iostream>
#include <variant>

#include "layerTypes.hpp"

void IRPrinter::printOverview() {
    std::cout << "nodes: " << ir_.overview.nodes() << " (Conv "
              << ir_.overview.conv << ", Relu " << ir_.overview.relu << ", Add "
              << ir_.overview.add << ", MaxPool " << ir_.overview.maxPool
              << ", ReduceMean " << ir_.overview.reduceMean << ", Reshape "
              << ir_.overview.reshape << ", Gemm " << ir_.overview.gemm << ")"
              << std::endl;
    std::cout << "\n";
}

void IRPrinter::printNodeInfo(int nodeIdx, Node& node) {
    std::cout << "#" << nodeIdx << "\t= " << opKindToString(node.kind) << "(";
    for (int i = 0; i < node.inputs.size(); i++) {
        TensorId& tensorId = node.inputs[i];
        std::cout << ir_.tensors[tensorId].name;
        if (i < node.inputs.size() - 1) std::cout << ", ";
    }
    std::cout << ") \t-> ";
    TensorId& outputTensor = node.outputs.at(0);
    printTensorInfo(ir_.tensors[outputTensor]);
    printNodeAttrs(node);
}

void IRPrinter::printTensorInfo(TensorInfo& info) {
    std::cout << DTypeToString(info.dtype) << "[";
    for (int i = 0; i < info.shape.size(); i++) {
        std::cout << info.shape[i];
        if (i < info.shape.size() - 1) std::cout << ",";
    }
    std::cout << "]\n";
}

void IRPrinter::printNodeAttrs(const Node& node) {
    std::visit([this](const auto& a) { printAttrs(a); }, node.attrs);
}

void IRPrinter::printAttrs(const ConvAttr& a) {
    printWindowAttrs(a.convWindow);
    std::cout << "group=" << a.group << std::endl;
}

void IRPrinter::printAttrs(const PoolAttr& a) {
    printWindowAttrs(a.poolWindow);
    std::cout << std::endl;
}

void IRPrinter::printAttrs(const GemmAttr& a) {
    std::cout << "\talpha=" << a.alpha << " beta=" << a.beta
              << " transA=" << a.transA << " transB=" << a.transB << std::endl;
}

void IRPrinter::printWindowAttrs(const WindowAttr& window) {
    auto [dilation, kernel, pad, stride] = window;
    std::cout << "\tkernel=" << kernel << "x" << kernel << " ";
    std::cout << "stride=" << stride << "x" << stride << " ";
    std::cout << "pads=" << "[";
    for (int i = 0; i < 3; i++) std::cout << pad << ",";
    std::cout << pad << "] ";
    std::cout << "dilation=" << dilation << "x" << dilation << " ";
}
