cmake_minimum_required(VERSION 3.24)
project(elastic_pin LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# GTX 1660 Ti (Turing TU116) = Compute Capability 7.5
set(CMAKE_CUDA_ARCHITECTURES 75)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# --- Milestone 2 Core Library: libelasticpin ---
add_library(elasticpin STATIC
    src/psi_monitor.cpp
    src/slab_pool.cpp
)
target_include_directories(elasticpin PUBLIC include)
target_link_libraries(elasticpin PUBLIC CUDA::cudart Threads::Threads)
target_compile_options(elasticpin PRIVATE -O3 -Wall -Wextra)

# --- Milestone 1 & 2 Benchmarks ---
add_executable(pinning_bench benchmarks/pinning_bench.cu)
target_compile_options(pinning_bench PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
)

add_executable(oom_pressure_bench benchmarks/oom_pressure_bench.cu)
target_link_libraries(oom_pressure_bench PRIVATE elasticpin)
target_compile_options(oom_pressure_bench PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
)

# --- Milestone 2 Unit Tests ---
add_executable(test_slab_pool tests/test_slab_pool.cu)
target_link_libraries(test_slab_pool PRIVATE elasticpin)
target_compile_options(test_slab_pool PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
)

# --- Milestone 3 Multi-Model Streaming Demo (cuBLAS + NVTX3) ---
add_executable(multi_model_demo demos/multi_model_demo.cu)
target_link_libraries(multi_model_demo PRIVATE elasticpin CUDA::cublas ${CMAKE_DL_LIBS})
target_compile_options(multi_model_demo PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
)
