#include <llvm/ADT/STLFunctionalExtras.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/FMF.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Value.h>

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "layerTypes.hpp"

using namespace llvm;

struct LoopInfo {
    BasicBlock* preheader;
    BasicBlock* header;
    BasicBlock* exit;
    PHINode* phi;
    int64_t n;
    std::string name;
};

struct CompileOption {
    bool resassoc;
    bool contract;
    bool fuse;
};

class BuildLLVM {
   public:
    BuildLLVM(IR ir, CompileOption options)
        : ir_(ir),
          options_(options),
          context_(std::make_unique<LLVMContext>()),
          module_(std::make_unique<Module>("AI Compiler", *context_)),
          builder_(*context_) {
        FastMathFlags fmf;
        fmf.setAllowReassoc(options_.resassoc);
        fmf.setAllowContract(options_.contract);
        builder_.setFastMathFlags(fmf);
    }

    void compileNet();
    void dump(const std::string& path);

   private:
    IR ir_;
    CompileOption options_;
    std::unique_ptr<LLVMContext> context_;
    std::unique_ptr<Module> module_;
    IRBuilder<> builder_;
    std::unordered_map<std::string, Value*> ptrOf_;
    Type* f32 = builder_.getFloatTy();

    void lowerRelu(const Node& reluNode);
    void lowerReduceMean(const Node& reduceMeanNode);
    void lowerAdd(const Node& addNode);
    void lowerMaxPool(const Node& maxPoolNode);
    void lowerConv(const Node& convNode, const Node* add = nullptr,
                   const Node* relu = nullptr);
    void lowerReshape(const Node& reshapeNode);
    void lowerGemm(const Node& gemmNode);

    const Node* nextIf(size_t size, OpKind kind, TensorId tId);

    void createTransitions();
    void loadWeights();
    void loadBias();

    LoopInfo beginLoop(int64_t n, StringRef name);
    BasicBlock* endLoop(const LoopInfo& loopInfo);

    std::vector<int64_t> getInitIntValues(std::vector<std::byte> encodedValues);
};