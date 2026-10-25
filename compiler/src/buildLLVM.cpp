#include "buildLLVM.hpp"

#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constant.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/FileSystem.h>

#include <cstdint>
#include <stdexcept>

#include "layerTypes.hpp"

using namespace llvm;

void BuildLLVM::compileNet() {
    /*
    void resnet50(float* input, float* weights, float* output)
    */
    Type* f32 = builder_.getFloatTy();
    Type* ptr = builder_.getPtrTy();

    FunctionType* netType =
        FunctionType::get(builder_.getVoidTy(), {ptr, ptr, ptr}, false);
    Function* netFunction = Function::Create(netType, Function::ExternalLinkage,
                                             ir_.overview.name, *module_);

    BasicBlock* entry = BasicBlock::Create(*context_, "entry", netFunction);
    builder_.SetInsertPoint(entry);
    std::string graphInputTensorName = ir_.tensors[ir_.graph_inputs[0]].name;
    std::string graphOutputTensorName = ir_.tensors[ir_.graph_outputs[0]].name;
    ptrOf_[graphInputTensorName] = netFunction->getArg(0);
    ptrOf_[graphOutputTensorName] = netFunction->getArg(2);

    for (const Node& node : ir_.nodes) {
        if (node.kind == OpKind::Relu) lowerRelu(node);
    }

    builder_.CreateRetVoid();
}

void BuildLLVM::dump(const std::string& path) {
    if (verifyModule(*module_, &errs()))
        throw std::runtime_error("Generated IR is invalid");
    module_->print(outs(), nullptr);
}

LoopInfo BuildLLVM::beginLoop(int64_t n, StringRef name) {
    assert(n > 0 && "emitLoop neds a positive counter");

    Function* parentFunction = builder_.GetInsertBlock()->getParent();
    BasicBlock* preheader = builder_.GetInsertBlock();
    BasicBlock* header = BasicBlock::Create(*context_, name, parentFunction);
    BasicBlock* exit = BasicBlock::Create(*context_, name + ".exit");

    builder_.CreateBr(header);
    builder_.SetInsertPoint(header);

    PHINode* phi = builder_.CreatePHI(builder_.getInt64Ty(), 2, name);
    phi->addIncoming(builder_.getInt64(0), preheader);
    return {header, exit, phi, n, name.str()};
}

void BuildLLVM::endLoop(const LoopInfo& loopInfo) {
    auto& [header, exit, phi, n, name] = loopInfo;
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
