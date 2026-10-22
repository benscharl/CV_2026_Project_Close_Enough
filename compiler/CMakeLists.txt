cmake_minimum_required(VERSION 3.20)
project(ai_compiler CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(FetchContent)

set(BUILD_ONNX_PYTHON OFF CACHE BOOL "" FORCE)
set(ONNX_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(ONNX_ML ON CACHE BOOL "" FORCE)


FetchContent_Declare(
    onnx
    GIT_REPOSITORY https://github.com/onnx/onnx.git
    GIT_TAG v1.23.2
    GIT_SHALLOW TRUE
)

FetchContent_MakeAvailable(onnx)

file(GLOB_RECURSE AI_COMPILER_SOURCES CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp
)

add_executable(ai_compiler ${AI_COMPILER_SOURCES})
target_include_directories(ai_compiler PRIVATE src)
target_link_libraries(ai_compiler PRIVATE onnx onnx_proto)