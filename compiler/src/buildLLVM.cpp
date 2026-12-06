#include "buildLLVM.hpp"

#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constant.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Value.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/FileSystem.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "layerTypes.hpp"

using namespace llvm;

void BuildLLVM::compileNet() {
    /*
    void resnet50(float* input, float* weights, float* output)
    */
    Type* f32 = builder_.getFloatTy();
    Type* ptr = builder_.getPtrTy();

    int numInputs = ir_.graph_inputs.size();
    std::vector<Type*> argTypes;
    for (int i = 0; i < numInputs; i++) {
        argTypes.push_back(ptr);  // inputs(add has 2 inputs)
    }
    argTypes.push_back(ptr); // weights
    argTypes.push_back(ptr); // output

    FunctionType* netType =
        FunctionType::get(builder_.getVoidTy(), argTypes, false);
    Function* netFunction = Function::Create(netType, Function::ExternalLinkage,
                                             ir_.overview.name, *module_);

    BasicBlock* entry = BasicBlock::Create(*context_, "entry", netFunction);
    builder_.SetInsertPoint(entry);

    // The first numInputs arguments are the graph inputs, in graph order
    for (int i = 0; i < numInputs; i++) {
        std::string inputName = ir_.tensors[ir_.graph_inputs[i]].name;
        ptrOf_[inputName] = netFunction->getArg(i);
    }
    std::string graphOutputTensorName = ir_.tensors[ir_.graph_outputs[0]].name;
    ptrOf_[graphOutputTensorName] = netFunction->getArg(numInputs + 1);

    for (const Node& node : ir_.nodes) {
        switch (node.kind) {
            case OpKind::Relu: {
                lowerRelu(node);
                break;
            }
            case OpKind::ReduceMean: {
                lowerReduceMean(node);
                break;
            }
            case OpKind::Add: {
                lowerAdd(node);
                break;
            }
            case OpKind::Reshape: {
                lowerReshape(node);
                break;
            }
            default:
                break;
                throw std::runtime_error(node.name +
                                         " contains an unsupported op.");
        }
    }

    builder_.CreateRetVoid();
}

void BuildLLVM::dump(const std::string& path) {
    if (verifyModule(*module_, &errs()))
        throw std::runtime_error("Generated IR is invalid");
    module_->print(outs(), nullptr);
}

LoopInfo BuildLLVM::beginLoop(int64_t n, StringRef name) {
    assert(n > 0 && "emitLoop needs a positive counter");

    Function* parentFunction = builder_.GetInsertBlock()->getParent();
    BasicBlock* preheader = builder_.GetInsertBlock();
    BasicBlock* header = BasicBlock::Create(*context_, name, parentFunction);
    BasicBlock* exit = BasicBlock::Create(*context_, name + ".exit");

    builder_.CreateBr(header);
    builder_.SetInsertPoint(header);

    PHINode* phi = builder_.CreatePHI(builder_.getInt64Ty(), 2, name);
    phi->addIncoming(builder_.getInt64(0), preheader);
    return {preheader, header, exit, phi, n, name.str()};
}

BasicBlock* BuildLLVM::endLoop(const LoopInfo& loopInfo) {
    auto& [preheader, header, exit, phi, n, name] = loopInfo;
    Value* next = builder_.CreateAdd(phi, builder_.getInt64(1), name + ".next",
                                     true, true);
    Value* cond =
        builder_.CreateICmpSLT(next, builder_.getInt64(n), name + ".cond");
    BasicBlock* latch = builder_.GetInsertBlock();
    builder_.CreateCondBr(cond, header, exit);
    phi->addIncoming(next, latch);

    Function* parentFunction = header->getParent();

    parentFunction->insert(parentFunction->end(), exit);
    builder_.SetInsertPoint(exit);
    return latch;
}

void BuildLLVM::lowerRelu(const Node& reluNode) {
    if (reluNode.inputs.size() != 1)
        throw std::runtime_error("ReLu node " + reluNode.name +
                                 "has more than one input.");
    TensorId inputId = reluNode.inputs[0];
    int64_t numElements = 1;
    for (int64_t i : ir_.tensors[inputId].shape) numElements *= i;
    Type* f32 = builder_.getFloatTy();
    Constant* cZero = ConstantFP::get(f32, 0.0);

    TensorInfo& in = ir_.tensors[reluNode.inputs[0]];
    TensorInfo& out = ir_.tensors[reluNode.outputs[0]];

    Value* inPtr = ptrOf_.at(in.name);
    Value* outPtr = ptrOf_.at(out.name);

    LoopInfo info = beginLoop(numElements, reluNode.name);
    Value* src = builder_.CreateInBoundsGEP(f32, inPtr, info.phi, "src");
    Value* x = builder_.CreateLoad(f32, src, "x");
    Value* y = builder_.CreateMaxNum(x, cZero);
    Value* dst = builder_.CreateInBoundsGEP(f32, outPtr, info.phi, "dst");
    builder_.CreateStore(y, dst);
    endLoop(info);
}

void BuildLLVM::lowerReduceMean(const Node& reduceMeanNode) {
    /*
    Produces LLVM IR roughly equivalent to this pseudo code:

    for (int ch = 0; ch < c; ch++) {
        int base = ch * (h * w);
        float acc = 0.0;
        for (int i = 0; i < h * w; i++) {
            acc = acc + in[base + i];
        }
        out[ch] = acc / (h * w);
    }
    */
    TensorId inputId = reduceMeanNode.inputs[0];
    const TensorInfo& inputInfo = ir_.tensors[inputId];

    TensorId axesId = reduceMeanNode.inputs[1];
    TensorInfo& axesInfo = ir_.tensors[axesId];
    std::vector<int64_t> axes = getInitIntValues(axesInfo.values);

    // Works only with opset >= 18 since axis are negative
    const int64_t rank = inputInfo.shape.size();
    int h = inputInfo.shape.at(rank + axes.at(0));
    int w = inputInfo.shape.at(rank + axes.at(1));
    int c = inputInfo.shape[1];

    Type* f32 = builder_.getFloatTy();
    TensorInfo& in = ir_.tensors[reduceMeanNode.inputs[0]];
    TensorInfo& out = ir_.tensors[reduceMeanNode.outputs[0]];

    Value* inPtr = ptrOf_.at(in.name);
    Value* outPtr = ptrOf_.at(out.name);

    LoopInfo outerLoopInfo = beginLoop(c, reduceMeanNode.name + ".outer");
    Value* base = builder_.CreateMul(
        outerLoopInfo.phi, builder_.getInt64(h * w), "base", true, true);

    LoopInfo innerLoopInfo = beginLoop(h * w, reduceMeanNode.name + ".inner");
    PHINode* acc = builder_.CreatePHI(f32, 2, "acc");
    acc->addIncoming(ConstantFP::get(f32, 0.0), innerLoopInfo.preheader);

    Value* idx = builder_.CreateAdd(base, innerLoopInfo.phi, "idx", true, true);
    Value* src = builder_.CreateInBoundsGEP(f32, inPtr, idx, "src");
    Value* x = builder_.CreateLoad(f32, src, "x");
    Value* sum = builder_.CreateFAdd(acc, x, "sum");

    BasicBlock* innerLatch = endLoop(innerLoopInfo);

    acc->addIncoming(sum, innerLatch);
    Value* mean =
        builder_.CreateFDiv(sum, ConstantFP::get(f32, double(h * w)), "mean");
    Value* dst =
        builder_.CreateInBoundsGEP(f32, outPtr, outerLoopInfo.phi, "dst");
    builder_.CreateStore(mean, dst);

    endLoop(outerLoopInfo);
}

void BuildLLVM::lowerAdd(const Node& addNode) {
    if (addNode.inputs.size() != 2)
        throw std::runtime_error("Add node " + addNode.name +
                                 " needs exactly two inputs.");

    TensorInfo& a = ir_.tensors[addNode.inputs[0]];
    TensorInfo& b = ir_.tensors[addNode.inputs[1]];
    TensorInfo& out = ir_.tensors[addNode.outputs[0]];
    if (a.shape != b.shape)
        throw std::runtime_error("Add node " + addNode.name +
                                 ": inputs with different shapes are not "
                                 "supported.");

    int64_t numElements = 1;
    for (int64_t i : out.shape) {
        numElements *= i;
    } 
    Type* f32 = builder_.getFloatTy();

    Value* aPtr = ptrOf_.at(a.name);
    Value* bPtr = ptrOf_.at(b.name);
    Value* outPtr = ptrOf_.at(out.name);

    LoopInfo info = beginLoop(numElements, addNode.name);
    Value* aSrc = builder_.CreateInBoundsGEP(f32, aPtr, info.phi, "a.src");
    Value* bSrc = builder_.CreateInBoundsGEP(f32, bPtr, info.phi, "b.src");
    Value* x = builder_.CreateLoad(f32, aSrc, "a");
    Value* y = builder_.CreateLoad(f32, bSrc, "b");
    Value* sum = builder_.CreateFAdd(x, y, "sum");
    Value* dst = builder_.CreateInBoundsGEP(f32, outPtr, info.phi, "dst");
    builder_.CreateStore(sum, dst);
    endLoop(info);
}

void BuildLLVM::lowerReshape(const Node& reshapeNode) {
    if (reshapeNode.inputs.size() != 2)
        throw std::runtime_error("Reshape node " + reshapeNode.name +
                                 " needs a data and a shape input.");

    TensorInfo& in = ir_.tensors[reshapeNode.inputs[0]];
    TensorInfo& out = ir_.tensors[reshapeNode.outputs[0]];

    int64_t inElements = 1;
    for (int64_t i : in.shape) inElements *= i;
    int64_t outElements = 1;
    for (int64_t i : out.shape) outElements *= i;
    if (inElements != outElements)
        throw std::runtime_error("Reshape node " + reshapeNode.name +
                                 ": input and output sizes differ.");

    Type* f32 = builder_.getFloatTy();
    Value* inPtr = ptrOf_.at(in.name);
    Value* outPtr = ptrOf_.at(out.name);

    LoopInfo info = beginLoop(outElements, reshapeNode.name);
    Value* src = builder_.CreateInBoundsGEP(f32, inPtr, info.phi, "src");
    Value* x = builder_.CreateLoad(f32, src, "x");
    Value* dst = builder_.CreateInBoundsGEP(f32, outPtr, info.phi, "dst");
    builder_.CreateStore(x, dst);
    endLoop(info);
}

std::vector<int64_t> BuildLLVM::getInitIntValues(
    std::vector<std::byte> encodedValues) {
    std::vector<int64_t> decodedValues(encodedValues.size() / sizeof(int64_t));
    std::memcpy(decodedValues.data(), encodedValues.data(),
                encodedValues.size());

    return decodedValues;
}