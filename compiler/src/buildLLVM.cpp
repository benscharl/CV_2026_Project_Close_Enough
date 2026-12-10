#include "buildLLVM.hpp"

#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constant.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/GlobalValue.h>
#include <llvm/IR/GlobalVariable.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Value.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/Alignment.h>
#include <llvm/Support/FileSystem.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <unordered_set>

#include "layerTypes.hpp"

using namespace llvm;

void BuildLLVM::compileNet() {
    /*
    void resnet50(float* input, float* weights, float* output)
    */

    createTransitions();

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
            case OpKind::MaxPool: {
                lowerMaxPool(node);
                break;
            }
            default:
                throw std::runtime_error(node.name +
                                         " contains an unsupported op.");
                break;
        }
    }

    builder_.CreateRetVoid();
}

void BuildLLVM::dump(const std::string& path) {
    if (verifyModule(*module_, &errs()))
        errs() << "WARNING: generated IR is invalid:\n";
    module_->print(outs(), nullptr);
}

void BuildLLVM::createTransitions() {
    std::unordered_set<TensorId> graphOutputs(ir_.graph_outputs.begin(),
                                              ir_.graph_outputs.end());

    for (const Node& node : ir_.nodes) {
        if (node.kind == OpKind::Reshape) continue;
        for (TensorId tId : node.outputs) {
            if (graphOutputs.count(tId) == 1) continue;
            const TensorInfo& currTensorInfo = ir_.tensors[tId];
            int64_t n = 1;
            for (int s : currTensorInfo.shape) n *= s;

            ArrayType* ty = ArrayType::get(f32, n);
            GlobalVariable* globalVar = new GlobalVariable(
                *module_, ty, false, GlobalValue::InternalLinkage,
                ConstantAggregateZero::get(ty), currTensorInfo.name);

            globalVar->setAlignment(Align(64));
            ptrOf_[currTensorInfo.name] = globalVar;
        }
    }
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
    /*

    for (int i = 0; i < tensorSize; i++) {
        out[i] = max(in[i], 0);
    }
    */
    if (reluNode.inputs.size() != 1)
        throw std::runtime_error("ReLu node " + reluNode.name +
                                 "has more than one input.");
    TensorId inputId = reluNode.inputs[0];
    int64_t numElements = 1;
    for (int64_t i : ir_.tensors[inputId].shape) numElements *= i;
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
    /*
    Produces LLVM IR roughly equivalent to this pseudo code:

    for (i = 0; i < numElems; i++) {
        out[i] = a[i] + b[i];
    }
    */

    const TensorInfo& inA = ir_.tensors[addNode.inputs[0]];
    const TensorInfo& inB = ir_.tensors[addNode.inputs[1]];
    const TensorInfo& out = ir_.tensors[addNode.outputs[0]];

    Value* aPtr = ptrOf_.at(inA.name);
    Value* bPtr = ptrOf_.at(inB.name);
    Value* outPtr = ptrOf_.at(out.name);

    int64_t numElems = 1;
    for (int64_t i : inA.shape) numElems *= i;

    LoopInfo info = beginLoop(numElems, addNode.name);
    Value* srcA = builder_.CreateInBoundsGEP(f32, aPtr, info.phi, "srcA");
    Value* srcB = builder_.CreateInBoundsGEP(f32, bPtr, info.phi, "srcB");

    Value* xa = builder_.CreateLoad(f32, srcA, "a");
    Value* xb = builder_.CreateLoad(f32, srcB, "b");
    Value* y = builder_.CreateFAdd(xa, xb, "y");

    Value* dst = builder_.CreateInBoundsGEP(f32, outPtr, info.phi, "dst");
    builder_.CreateStore(y, dst);
    endLoop(info);
}

void BuildLLVM::lowerMaxPool(const Node& maxPoolNode) {
    /*
    Produces LLVM IR roughly equivalent to this pseudo code:

    p = padding
    k = kernel size
    s = stride

    for (c = 0; c < channels; c++) {
        inChannelStart = c * (inHeight*inWidth)
        outChannelStart = c * (outHeight*outWidth)

        for (oh = 0; oh < outHeight; oh++) {
            windowTopRow = oh * s - p
            outRowStart = outChannel + oh * outWidth

            for (ow = 0; ow < outWidth; ow++) {
                windowLeftCol = ow * s - p
                windowMax = minus infinity

                for (kh = 0; kh < k; kh++) {
                    inRow = windowTopRow + kh
                    rowInBounds = inRow < H
                    inRowStart = inChannelStart + inRow*W

                    for (kw = 0; kw < k; kw++) {
                        inCol = windowLeftCol + kw
                        colInBounds = inCol < W
                        inBounds = rowInBOunds boolAnd colInBoudns
                        inIndex = inRowStart + inCol
                        safeInINdex = inBounds ? inIndex : inChannelStart
                        inValue = in[safeInIndex]
                        candidate = inBounds ? inValue : minus infinity;
                        windowMax = max(windowMax, candidate)
                    }
                }
            outIndex = outRowStart + ow
            out[outIndex] = windowMax
            }
        }
    }
    */
    const TensorInfo& in = ir_.tensors[maxPoolNode.inputs[0]];
    const TensorInfo& out = ir_.tensors[maxPoolNode.outputs[0]];
    const PoolAttr& poolAttr = std::get<PoolAttr>(maxPoolNode.attrs);
    const WindowAttr& windAttr = poolAttr.poolWindow;

    const int64_t kernel = windAttr.kernelShape;
    const int64_t stride = windAttr.strides;
    const int64_t padding = windAttr.pads;

    const int64_t C = in.shape[1];
    const int64_t H = in.shape[2];
    const int64_t W = in.shape[3];

    const int64_t outHeight = out.shape[2];
    const int64_t outWidth = out.shape[3];

    Value* negInf = ConstantFP::getInfinity(f32, true);

    Value* inPtr = ptrOf_.at(in.name);
    Value* outPtr = ptrOf_.at(out.name);

    LoopInfo cLoop = beginLoop(C, maxPoolNode.name + ".c");
    Value* inChannelStart = builder_.CreateMul(
        cLoop.phi, builder_.getInt64(H * W), "inChannelStart", true, true);
    Value* outChannelStart =
        builder_.CreateMul(cLoop.phi, builder_.getInt64(outHeight * outWidth),
                           "outChannelStart", true, true);

    LoopInfo ohLoop = beginLoop(outHeight, maxPoolNode.name + ".oh");
    Value* windowTopRow = builder_.CreateSub(
        builder_.CreateMul(ohLoop.phi, builder_.getInt64(stride)),
        builder_.getInt64(padding), "windowTopRow");

    Value* outRowStart = builder_.CreateAdd(
        outChannelStart,
        builder_.CreateMul(ohLoop.phi, builder_.getInt64(outWidth)),
        "outRowStart");

    LoopInfo owLoop = beginLoop(outWidth, maxPoolNode.name + ".ow");
    Value* windowLeftCol = builder_.CreateSub(
        builder_.CreateMul(owLoop.phi, builder_.getInt64(stride)),
        builder_.getInt64(padding), "windowLeftCol");
    Value* windowMax = negInf;

    for (int64_t kh = 0; kh < kernel; kh++) {
        Value* inRow =
            builder_.CreateAdd(windowTopRow, builder_.getInt64(kh), "inRow");
        Value* rowInBounds =
            builder_.CreateICmpULT(inRow, builder_.getInt64(H), "rowInBounds");
        Value* inRowStart = builder_.CreateAdd(
            inChannelStart, builder_.CreateMul(inRow, builder_.getInt64(W)));

        for (int64_t kw = 0; kw < kernel; kw++) {
            Value* inCol = builder_.CreateAdd(windowLeftCol,
                                              builder_.getInt64(kw), "inCol");
            Value* colInBounds = builder_.CreateICmpULT(
                inCol, builder_.getInt64(W), "colInBounds");
            Value* inBounds =
                builder_.CreateAnd(rowInBounds, colInBounds, "inBounds");
            Value* inIndex = builder_.CreateAdd(inRowStart, inCol, "inIndex");
            Value* safeInIndex = builder_.CreateSelect(
                inBounds, inIndex, inChannelStart, "safeInINdex");
            Value* inValue = builder_.CreateLoad(
                f32, builder_.CreateInBoundsGEP(f32, inPtr, safeInIndex, "src"),
                "inValue");
            Value* candidate =
                builder_.CreateSelect(inBounds, inValue, negInf, "candidate");
            windowMax = builder_.CreateMaxNum(windowMax, candidate);
        }
    }

    Value* outIndex = builder_.CreateAdd(outRowStart, owLoop.phi, "outIndex");
    builder_.CreateStore(
        windowMax, builder_.CreateInBoundsGEP(f32, outPtr, outIndex, "dst"));

    endLoop(owLoop);
    endLoop(ohLoop);
    endLoop(cLoop);
}

std::vector<int64_t> BuildLLVM::getInitIntValues(
    std::vector<std::byte> encodedValues) {
    std::vector<int64_t> decodedValues(encodedValues.size() / sizeof(int64_t));
    std::memcpy(decodedValues.data(), encodedValues.data(),
                encodedValues.size());

    return decodedValues;
}