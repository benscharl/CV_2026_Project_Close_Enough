#include <llvm/Support/CommandLine.h>
#include <onnx/checker.h>
#include <onnx/onnx_pb.h>
#include <onnx/shape_inference/implementation.h>

#include <string>

#include "buildLLVM.hpp"
#include "createCustomIR.hpp"

static llvm::cl::opt<std::string> ModelPath("modelPath", llvm::cl::init(""));

static llvm::cl::opt<bool> Reassoc("reassoc", llvm::cl::init(false));

int main(int argc, char** argv) {
    llvm::cl::ParseCommandLineOptions(argc, argv);

    CompileOption compileOptions;
    compileOptions.resassoc = Reassoc;

    OnnxImporter importer;
    IR ir = importer.importOnnxModel(ModelPath);
    BuildLLVM b(ir, compileOptions);

    b.compileNet();
    b.dump("test_resnet2.ll");

    return 0;
}