cmake_minimum_required(VERSION 3.18)
project(mitsume_ggml_bridge C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Build ggml as static libraries with clean cross-platform defaults
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_STATIC ON CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
if(IOS OR ANDROID)
    # Built on a computer for another CPU: the A13, the oldest one in an iPhone that runs iOS 26 (iPads with an A12 have
    # no dotprod and would crash). An Android phone may have no dotprod or fp16 either: the caller has to check before it
    # calls anything here. KleidiAI picks i8mm and SME2 kernels at run time.
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    set(GGML_CPU_ARM_ARCH "armv8.2-a+dotprod+fp16" CACHE STRING "" FORCE)
else()
    set(GGML_NATIVE ON CACHE BOOL "" FORCE)
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
    set(GGML_CPU_KLEIDIAI ON CACHE BOOL "" FORCE)
endif()

option(MITSUME_GGML_METAL "Enable ggml Metal backend (macOS)" OFF)
option(MITSUME_GGML_CUDA "Enable ggml CUDA backend (Linux/Windows NVIDIA)" OFF)
option(MITSUME_GGML_VULKAN "Enable ggml Vulkan backend (Linux/Windows GPU)" OFF)

set(GGML_METAL ${MITSUME_GGML_METAL} CACHE BOOL "" FORCE)
set(GGML_METAL_EMBED_LIBRARY ${MITSUME_GGML_METAL} CACHE BOOL "" FORCE)
set(GGML_CUDA ${MITSUME_GGML_CUDA} CACHE BOOL "" FORCE)
set(GGML_VULKAN ${MITSUME_GGML_VULKAN} CACHE BOOL "" FORCE)

get_filename_component(MITSUME_ENGINE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
add_subdirectory("${MITSUME_ENGINE_ROOT}/third_party/ggml" "${CMAKE_BINARY_DIR}/ggml")

add_library(mitsume_ggml_bridge STATIC
    ggml_pruner.cpp
    ggml_charlm.cpp
)
target_include_directories(mitsume_ggml_bridge PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${MITSUME_ENGINE_ROOT}/third_party/ggml/include"
)
target_link_libraries(mitsume_ggml_bridge PUBLIC ggml)
if(IOS)
    # Without it clang targets a CPU with no dotprod, and cpu_kernels.hpp falls back to slower, differently rounding code.
    target_compile_options(mitsume_ggml_bridge PRIVATE -mcpu=apple-a13)
elseif(ANDROID)
    # The same, for the CPUs that GGML_CPU_ARM_ARCH names.
    target_compile_options(mitsume_ggml_bridge PRIVATE -march=armv8.2-a+dotprod+fp16)
endif()
if(TARGET kleidiai)
    target_link_libraries(mitsume_ggml_bridge PRIVATE kleidiai)
    target_compile_definitions(mitsume_ggml_bridge PRIVATE MITSUME_GGML_USE_KLEIDIAI=1)
endif()
if(TARGET ggml-blas)
    target_compile_definitions(mitsume_ggml_bridge PRIVATE MITSUME_GGML_USE_BLAS=1)
endif()
if(NOT MSVC)
    target_compile_options(mitsume_ggml_bridge PRIVATE -O3)
endif()
