// main.cpp
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" void resnet50embedded(float* input, float* weights, float* output);

std::vector<float> loadFloats(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::streamsize bytes = f.tellg();
    f.seekg(0);
    std::vector<float> data(bytes / sizeof(float));
    f.read(reinterpret_cast<char*>(data.data()), bytes);
    return data;
}

int main() {
    std::vector<float> input = loadFloats("input.bin");
    std::vector<float> expected = loadFloats("expected.bin");
    std::vector<float> output(1000);

    auto start = std::chrono::steady_clock::now();
    resnet50embedded(input.data(), nullptr, output.data());
    auto end = std::chrono::steady_clock::now();

    float maxDiff = 0.0f;
    for (int i = 0; i < 1000; ++i)
        maxDiff = std::max(maxDiff, std::abs(output[i] - expected[i]));
    int ourClass =
        std::max_element(output.begin(), output.end()) - output.begin();
    int refClass =
        std::max_element(expected.begin(), expected.end()) - expected.begin();

    std::printf("max difference: %g\n", maxDiff);
    std::printf("predicted class: %d (reference: %d)\n", ourClass, refClass);
    std::printf("time: %.1f ms\n",
                std::chrono::duration<double, std::milli>(end - start).count());
}