#include "buildLLVM.hpp"

#include <llvm/ADT/ArrayRef.h>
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
#include <llvm/Support/Casting.h>
#include <llvm/Support/FileSystem.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <unordered_set>

#include "layerTypes.hpp"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;

void BuildLLVM::compileNet() {
    /*
    void resnet50(float* input, float* weights, float* output)
    */

    createTransitions();
    loadWeights();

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

    for (int i = 0; i < ir_.nodes.size(); i++) {
        const Node& node = ir_.nodes[i];
        switch (node.kind) {
            case OpKind::Conv: {
                const Node* add = nullptr;
                const Node* relu = nullptr;
                if (options_.fuse) {
                    TensorId currId = node.outputs[0];
                    add = nextIf(i, OpKind::Add, currId);
                    if (add) {
                        currId = add->outputs[0];
                        ++i;
                    }
                    relu = nextIf(i, OpKind::Relu, currId);
                    if (relu) ++i;
                }
                lowerConv(node, add, relu);
                break;
            }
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
            case OpKind::Reshape: {
                lowerReshape(node);
                break;
            }
            case OpKind::Gemm: {
                lowerGemm(node);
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
    if (verifyModule(*module_, &errs())) {
        errs() << "WARNING: generated IR is invalid:\n";
        return;
    }
    std::error_code EC;
    raw_fd_ostream file(path, EC, sys::fs::OF_None);
    if (EC) {
        errs() << "Could not open file '" << path << "': " << EC.message()
               << "\n";
        return;
    }

    module_->print(file, nullptr);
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

void BuildLLVM::loadWeights() {
    for (const Node& node : ir_.nodes) {
        if (node.kind != OpKind::Conv && node.kind != OpKind::Gemm) continue;

        for (int i = 1; i < node.inputs.size(); i++) {
            const TensorInfo& tInfo = ir_.tensors[node.inputs[i]];
            if (ptrOf_.count(tInfo.name) == 1) continue;

            int64_t n = 1;
            for (int64_t shape : tInfo.shape) n *= shape;

            const float* weight =
                reinterpret_cast<const float*>(tInfo.values.data());
            Constant* init =
                ConstantDataArray::get(*context_, ArrayRef<float>(weight, n));
            GlobalVariable* globalVar = new GlobalVariable(
                *module_, init->getType(), true, GlobalValue::PrivateLinkage,
                init, tInfo.name);
            globalVar->setAlignment(Align(64));
            ptrOf_[tInfo.name] = globalVar;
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

    // Unroll the kernel op to increase performance since it's only 3x3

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

void BuildLLVM::lowerConv(const Node& convNode, const Node* add,
                          const Node* relu) {
    /*
    Produces LLVM IR roughly equivalent to this pseudo code:

    p = padding
    k = kernel size
    s = stride

    for (oc = 0; oc < outChannel; oc++) {
        for (oh = 0; oh < outHeight; oh++) {
            windowTopRow = oh * s - p
            for (ow = 0; ow < outWidth; ow++) {
                windowLeftCol = ow * s - p;
                sum = bias[oc]

                for (ic = 0; ic < inputChannel; ic++) {
                    inChannelStart = ic * (H * W)
                    wStart = (oc * IC + ic) * (k*k)

                    for (kh = 0; kh < k; kh++) {
                        inRow = windowTopRow + kh
                        rowInBounds = inRow < H

                        for (kw = 0; kw < k; kw++) {
                            inCol = windowLeftCol + kw
                            inBounds = rowInBOunds & (inCol < W)
                            safeInIndex = inBOunds ? inChannelStart + inRow * W
    + inCol : inChannelStart inValue = inBounds = in[safeInIndex] : 0 sum +=
    inValue * Wt[wStart + kh*k + kw]
                        }
                    }
                }
                out[(oc * outHeight + oh) * outWidth + ow] = sum
            }
        }
    }
    */
    const TensorInfo& in = ir_.tensors[convNode.inputs[0]];
    const TensorInfo& out = ir_.tensors[convNode.outputs[0]];
    const ConvAttr& convAttr = std::get<ConvAttr>(convNode.attrs);
    const WindowAttr& windAttr = convAttr.convWindow;

    const int64_t kernel = windAttr.kernelShape;
    const int64_t stride = windAttr.strides;
    const int64_t padding = windAttr.pads;

    const int64_t IC = in.shape[1];
    const int64_t H = in.shape[2];
    const int64_t W = in.shape[3];

    const int64_t outChannel = out.shape[1];
    const int64_t outHeight = out.shape[2];
    const int64_t outWidth = out.shape[3];

    Value* inPtr = ptrOf_.at(in.name);

    TensorId outId;

    if (relu)
        outId = relu->outputs[0];
    else if (add)
        outId = add->outputs[0];
    else
        outId = convNode.outputs[0];

    Value* outPtr = ptrOf_.at(ir_.tensors[outId].name);
    Value* weightPtr = ptrOf_.at(ir_.tensors[convNode.inputs[1]].name);
    Value* biasPtr = ptrOf_.at(ir_.tensors[convNode.inputs[2]].name);

    LoopInfo ocLoop = beginLoop(outChannel, convNode.name + ".oc");
    LoopInfo ohLoop = beginLoop(outHeight, convNode.name + ".oh");
    Value* windowTopRow = builder_.CreateSub(
        builder_.CreateMul(ohLoop.phi, builder_.getInt64(stride)),
        builder_.getInt64(padding), "windowTopRow");
    LoopInfo owLoop = beginLoop(outWidth, convNode.name + ".ow");
    Value* windowLeftCol = builder_.CreateSub(
        builder_.CreateMul(owLoop.phi, builder_.getInt64(stride)),
        builder_.getInt64(padding), "windowLeftCol");

    Value* srcBias =
        builder_.CreateInBoundsGEP(f32, biasPtr, ocLoop.phi, "srcBias");
    Value* bias = builder_.CreateLoad(f32, srcBias, "bias");
    BasicBlock* icPreheader = builder_.GetInsertBlock();

    LoopInfo icLoop = beginLoop(IC, convNode.name + ".ic");
    PHINode* sumPhi = builder_.CreatePHI(f32, 2, "sumPhi");
    sumPhi->addIncoming(bias, icPreheader);
    Value* sum = sumPhi;

    Value* inChannelStart = builder_.CreateMul(
        icLoop.phi,
        builder_.CreateMul(builder_.getInt64(H), builder_.getInt64(W)),
        "inChannelStart");
    Value* wStartLeft = builder_.CreateAdd(
        builder_.CreateMul(ocLoop.phi, builder_.getInt64(IC)), icLoop.phi);
    Value* wStart =
        builder_.CreateMul(wStartLeft,
                           builder_.CreateMul(builder_.getInt64(kernel),
                                              builder_.getInt64(kernel)),
                           "wStart");

    // Unroll the kernel to increase performance since they aren't larger than
    // 7x7

    for (int64_t kh = 0; kh < kernel; kh++) {
        Value* inRow =
            builder_.CreateAdd(windowTopRow, builder_.getInt64(kh), "inRow");
        Value* rowInBounds =
            builder_.CreateICmpULT(inRow, builder_.getInt64(H), "rowInBounds");

        for (int64_t kw = 0; kw < kernel; kw++) {
            Value* inCol = builder_.CreateAdd(windowLeftCol,
                                              builder_.getInt64(kw), "inCol");
            Value* inBounds = builder_.CreateAnd(
                rowInBounds,
                builder_.CreateICmpULT(inCol, builder_.getInt64(W)),
                "inBounds");
            Value* safeInIndex = builder_.CreateSelect(
                inBounds,
                builder_.CreateAdd(
                    inChannelStart,
                    builder_.CreateAdd(
                        builder_.CreateMul(inRow, builder_.getInt64(W)),
                        inCol)),
                inChannelStart, "safeInIndex");
            Value* srcIn =
                builder_.CreateInBoundsGEP(f32, inPtr, safeInIndex, "srcIn");
            Value* inValue =
                builder_.CreateSelect(inBounds, builder_.CreateLoad(f32, srcIn),
                                      ConstantFP::get(f32, 0.0), "inValue");

            Value* wIndex = builder_.CreateAdd(
                wStart,
                builder_.CreateAdd(
                    builder_.CreateMul(builder_.getInt64(kh),
                                       builder_.getInt64(kernel)),
                    builder_.getInt64(kw)),
                "wIndex");

            Value* srcWt =
                builder_.CreateInBoundsGEP(f32, weightPtr, wIndex, "srcWt");
            Value* wValue = builder_.CreateLoad(f32, srcWt, "wValue");

            sum = builder_.CreateFAdd(
                sum, builder_.CreateFMul(inValue, wValue, "prod"), "sum");
        }
    }
    BasicBlock* icLatch = builder_.GetInsertBlock();
    endLoop(icLoop);
    sumPhi->addIncoming(sum, icLatch);

    Value* outRow = builder_.CreateAdd(
        builder_.CreateMul(ocLoop.phi, builder_.getInt64(outHeight)),
        ohLoop.phi, "outRow");
    Value* outIndex = builder_.CreateAdd(
        builder_.CreateMul(outRow, builder_.getInt64(outWidth)), owLoop.phi,
        "outIndex");

    Value* result = sum;
    if (add) {
        TensorId conv = convNode.outputs[0];
        TensorId other;
        if (add->inputs[0] == conv)
            other = add->inputs[1];
        else
            other = add->inputs[0];

        Value* resPtr = ptrOf_.at(ir_.tensors[other].name);
        Value* res = builder_.CreateLoad(
            f32, builder_.CreateInBoundsGEP(f32, resPtr, outIndex), "residual");
        result = builder_.CreateFAdd(result, res, "addRes");
    }

    if (relu) result = builder_.CreateMaxNum(result, ConstantFP::get(f32, 0.0));

    builder_.CreateStore(
        result, builder_.CreateInBoundsGEP(f32, outPtr, outIndex, "dst"));

    endLoop(owLoop);
    endLoop(ohLoop);
    endLoop(ocLoop);
}

void BuildLLVM::lowerReshape(const Node& reshapeNode) {
    const TensorInfo& in = ir_.tensors[reshapeNode.inputs[0]];
    const TensorInfo& out = ir_.tensors[reshapeNode.outputs[0]];
    ptrOf_[out.name] = ptrOf_.at(in.name);
}

void BuildLLVM::lowerGemm(const Node& gemmNode) {
    /*
    Produces LLVM IR roughly equivalent to this pseudo code:

    for (sample = 0; sample < batchSize; sample++) {
        featRowStart = sample * numFeatures
        logitRowStart = sample * numClasses
        for (cls = 0; cls < numClasses; cls++) {
            weightRowStart = cls * numFeatures
            dotProd = 0.0
            for (feat = 0; feat < numFeatures; feat++) {
                featValue = feat[featRowStart + feat]
                weightValue = weights[weightRowStart + feat]
                dotProd += featValue * weightValue
            }
            logits[logitRowStart + cls] = dotProd + bias[cls]
        }
    }
    */
    const TensorInfo& featInfo = ir_.tensors[gemmNode.inputs[0]];
    const TensorInfo& weightInfo = ir_.tensors[gemmNode.inputs[1]];
    const TensorInfo& biasInfo = ir_.tensors[gemmNode.inputs[2]];
    const TensorInfo& logitInfo = ir_.tensors[gemmNode.outputs[0]];
    const GemmAttr& gemmAttr = std::get<GemmAttr>(gemmNode.attrs);

    if (gemmNode.inputs.size() != 3 || gemmAttr.transA != 0 ||
        gemmAttr.transB != 1 || gemmAttr.alpha != 1.0f || gemmAttr.beta != 1.0f)
        throw std::runtime_error(gemmNode.name +
                                 ": only ResNet50's Gemm config supported.");

    const int64_t batchSize =
        gemmAttr.transA ? featInfo.shape[1] : featInfo.shape[0];
    const int64_t numFeat =
        gemmAttr.transA ? featInfo.shape[0] : featInfo.shape[1];
    const int64_t numClasses =
        gemmAttr.transB ? weightInfo.shape[0] : weightInfo.shape[1];

    Value* featPtr = ptrOf_.at(featInfo.name);
    Value* weightPtr = ptrOf_.at(weightInfo.name);
    Value* logitPtr = ptrOf_.at(logitInfo.name);
    Value* biasPtr = ptrOf_.at(biasInfo.name);

    LoopInfo sampleLoop = beginLoop(batchSize, gemmNode.name + ".sample");
    Value* featRowStart = builder_.CreateMul(
        sampleLoop.phi, builder_.getInt64(numFeat), "featRowStart");
    Value* logitRowStart = builder_.CreateMul(
        sampleLoop.phi, builder_.getInt64(numClasses), "logitRowStart");

    LoopInfo classLoop = beginLoop(numClasses, gemmNode.name + ".classes");
    Value* weightRowStart = builder_.CreateMul(
        classLoop.phi, builder_.getInt64(numFeat), "weightRowStart");

    BasicBlock* featPreheader = builder_.GetInsertBlock();
    LoopInfo featLoop = beginLoop(numFeat, gemmNode.name + ".features");
    PHINode* dotProdPhi = builder_.CreatePHI(f32, 2, "dotProdPhi");
    dotProdPhi->addIncoming(ConstantFP::get(f32, 0.0), featPreheader);
    Value* featureIndex =
        builder_.CreateAdd(featRowStart, featLoop.phi, "featureIndex");
    Value* weightIndex =
        builder_.CreateAdd(weightRowStart, featLoop.phi, "weightIndex");

    Value* featValue = builder_.CreateLoad(
        f32,
        builder_.CreateInBoundsGEP(f32, featPtr, featureIndex, "srcFeature"),
        "featureValue");
    Value* weightValue = builder_.CreateLoad(
        f32,
        builder_.CreateInBoundsGEP(f32, weightPtr, weightIndex, "srcWeight"),
        "weightValue");
    Value* dotProd = builder_.CreateFAdd(
        dotProdPhi, builder_.CreateFMul(featValue, weightValue), "dotProd");

    BasicBlock* featLatch = builder_.GetInsertBlock();
    endLoop(featLoop);
    dotProdPhi->addIncoming(dotProd, featLatch);

    Value* logitIdx =
        builder_.CreateAdd(logitRowStart, classLoop.phi, "logitIdx");
    Value* logit = dotProd;
    Value* biasValue = builder_.CreateLoad(
        f32, builder_.CreateInBoundsGEP(f32, biasPtr, classLoop.phi),
        "biasValue");
    logit = builder_.CreateFAdd(logit, biasValue, "logit");
    builder_.CreateStore(
        logit, builder_.CreateInBoundsGEP(f32, logitPtr, logitIdx, "dst"));

    endLoop(classLoop);
    endLoop(sampleLoop);
}

const Node* BuildLLVM::nextIf(size_t pos, OpKind kind, TensorId tId) {
    if (pos + 1 >= ir_.nodes.size()) return nullptr;
    const Node& node = ir_.nodes[pos + 1];
    if (node.kind != kind) return nullptr;
    if (std::find(node.inputs.begin(), node.inputs.end(), tId) ==
        node.inputs.end())
        return nullptr;

    int uses =
        std::count(ir_.graph_outputs.begin(), ir_.graph_outputs.end(), tId);
    for (const Node& n : ir_.nodes) {
        uses += std::count(n.inputs.begin(), n.inputs.end(), tId);
    }
    if (uses == 1) return &node;
    return nullptr;
}

std::vector<int64_t> BuildLLVM::getInitIntValues(
    std::vector<std::byte> encodedValues) {
    std::vector<int64_t> decodedValues(encodedValues.size() / sizeof(int64_t));
    std::memcpy(decodedValues.data(), encodedValues.data(),
                encodedValues.size());

    return decodedValues;
}