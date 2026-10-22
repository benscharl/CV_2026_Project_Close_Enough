#include <onnx/checker.h>
#include <onnx/onnx_pb.h>
#include <onnx/shape_inference/implementation.h>

#include "createCustomIR.hpp"

int main(int argc, char** argv) {
    const std::string filePath = argv[1];

    scanOnnx(filePath);

    return 0;
}