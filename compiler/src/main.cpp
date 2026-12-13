#include <onnx/checker.h>
#include <onnx/onnx_pb.h>
#include <onnx/shape_inference/implementation.h>

#include "buildLLVM.hpp"
#include "createCustomIR.hpp"

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: " << argv[0] << " path_to_model"
                  << " path_to_weights\n";
        return 1;
    }
    const std::string modelPath = argv[1];
    const std::string weightPath = argv[2];

    OnnxImporter importer;
    IR ir = importer.importOnnxModel(modelPath);
    BuildLLVM b(ir);

    b.compileNet();
    b.dump("test_resnet.ll");

    return 0;
}