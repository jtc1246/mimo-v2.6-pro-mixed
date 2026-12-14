cmake_minimum_required(VERSION 3.20)
project(mimo LANGUAGES C CXX)
# CANN 强制 glibc 动态链接 (同 glm5.3-mixed), 整个引擎 (CUDA+NPU) 单一 libmimo.so, RPATH 自带依赖
set(CANN_HOME "$ENV{CANN_HOME}")
if(NOT CANN_HOME)
    message(FATAL_ERROR "❌ 需要设置环境变量 CANN_HOME")
endif()
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3")
set(ASCEND_CANN_PACKAGE_PATH "${CANN_HOME}" CACHE STRING "CANN installation directory")
set(SOC_VERSION "Ascend310P3" CACHE STRING "Target Ascend SoC")
set(RUN_MODE "npu")
set(ASCEND_KERNEL_LAUNCH_ONLY ON)
include("${CANN_HOME}/x86_64-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
ascendc_library(mimo_npu_kernels STATIC kernels_mimo_npu.cpp)
find_program(NVCC nvcc REQUIRED)
get_filename_component(CUDA_ROOT "${NVCC}" DIRECTORY)
set(CUDA_INC "${CUDA_ROOT}/../targets/x86_64-linux/include")
set(FATBIN "${CMAKE_BINARY_DIR}/kernels.fatbin")
add_custom_command(
    OUTPUT ${FATBIN}
    COMMAND ${NVCC} -fatbin -O3 -std=c++17 -ccbin /usr/bin/g++ -gencode arch=compute_120,code=sm_120 -gencode arch=compute_120,code=compute_120 -o ${FATBIN} ${CMAKE_SOURCE_DIR}/kernels.cu
    DEPENDS ${CMAKE_SOURCE_DIR}/kernels.cu
    VERBATIM)
add_compile_options(-Wall)
add_library(mimo SHARED mimo.cpp)
target_include_directories(mimo PRIVATE ${CUDA_INC} "${CANN_HOME}/x86_64-linux/include")
target_compile_definitions(mimo PRIVATE FATBIN_PATH="${FATBIN}")
target_compile_options(mimo PRIVATE -mavx2 -mf16c)
set_source_files_properties(mimo.cpp PROPERTIES OBJECT_DEPENDS ${FATBIN})
target_link_directories(mimo PRIVATE "${CANN_HOME}/x86_64-linux/lib64")
target_link_libraries(mimo PRIVATE mimo_npu_kernels ascendcl pthread /usr/lib64/libcuda.so.1)
target_link_options(mimo PRIVATE
    -Wl,-rpath,${CANN_HOME}/x86_64-linux/lib64
    -Wl,-rpath,/usr/local/Ascend/driver/lib64/driver
    -Wl,-rpath,/usr/local/Ascend/driver/lib64/common
    -Wl,-rpath-link,${CANN_HOME}/x86_64-linux/lib64
    -Wl,-rpath-link,/usr/local/Ascend/driver/lib64/driver
    -Wl,-rpath-link,/usr/local/Ascend/driver/lib64/common)
