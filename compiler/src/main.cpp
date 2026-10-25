#include <onnx/checker.h>
#include <onnx/onnx_pb.h>
#include <onnx/shape_inference/implementation.h>

#include "buildLLVM.hpp"
#include "createCustomIR.hpp"

int main(int argc, char** argv) {
    const std::string filePath = argv[1];

    OnnxImporter importer;
    IR ir = importer.importOnnxModel(filePath);
    BuildLLVM b(ir);

    b.compileNet();
    b.dump("test.ll");

    return 0;
}