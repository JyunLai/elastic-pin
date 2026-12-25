cmake_minimum_required(VERSION 3.24)
project(elastic_pin LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# GTX 1660 Ti (Turing TU116) = Compute Capability 7.5
set(CMAKE_CUDA_ARCHITECTURES 75)

add_executable(pinning_bench benchmarks/pinning_bench.cu)
target_compile_options(pinning_bench PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
)

add_executable(oom_pressure_bench benchmarks/oom_pressure_bench.cu)
target_compile_options(oom_pressure_bench PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
)
