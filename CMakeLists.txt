cmake_minimum_required(VERSION 3.24)
project(elastic_pin VERSION 0.9.3 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(ELASTICPIN_BUILD_TESTS "Build CUDA unit tests" ON)
option(ELASTICPIN_BUILD_BENCHMARKS "Build Milestone 1/2 CUDA benchmarks" ON)
option(ELASTICPIN_BUILD_DEMOS "Build Milestone 3 multi-model cuBLAS demo" ON)
option(ELASTICPIN_BUILD_KERNELS "Build native CUDA NF4 kernels shared library" ON)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# --- Pure C++20 Core Library (GPU-architecture independent; no nvcc required) ---
add_library(elasticpin STATIC
    src/hardware.cpp
    src/psi_monitor.cpp
    src/slab_pool.cpp
    src/c_api.cpp
)
target_include_directories(elasticpin PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(elasticpin PUBLIC CUDA::cudart Threads::Threads)
target_compile_options(elasticpin PRIVATE -O3 -Wall -Wextra)

add_library(elasticpin_shared SHARED
    src/hardware.cpp
    src/psi_monitor.cpp
    src/slab_pool.cpp
    src/c_api.cpp
)
set_target_properties(elasticpin_shared PROPERTIES
    OUTPUT_NAME elasticpin
    BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}"
    INSTALL_RPATH "$ORIGIN:${CUDAToolkit_LIBRARY_DIR}"
)
target_include_directories(elasticpin_shared PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(elasticpin_shared PUBLIC CUDA::cudart Threads::Threads)
target_compile_options(elasticpin_shared PRIVATE -O3 -Wall -Wextra)

# Enable CUDA compiler only when building .cu tests/benchmarks/demos
if(ELASTICPIN_BUILD_TESTS OR ELASTICPIN_BUILD_BENCHMARKS OR ELASTICPIN_BUILD_DEMOS OR ELASTICPIN_BUILD_KERNELS)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "native" CACHE STRING "Target CUDA architectures")
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

if(ELASTICPIN_BUILD_BENCHMARKS)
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
endif()

if(ELASTICPIN_BUILD_TESTS)
  add_executable(test_slab_pool tests/test_slab_pool.cu)
  target_link_libraries(test_slab_pool PRIVATE elasticpin)
  target_compile_options(test_slab_pool PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
      $<$<COMPILE_LANGUAGE:CUDA>:-O3>
  )
endif()

if(ELASTICPIN_BUILD_DEMOS)
  add_executable(multi_model_demo demos/multi_model_demo.cu)
  target_link_libraries(multi_model_demo PRIVATE elasticpin CUDA::cublas ${CMAKE_DL_LIBS})
  target_compile_options(multi_model_demo PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
      $<$<COMPILE_LANGUAGE:CUDA>:-O3>
  )
endif()


if(ELASTICPIN_BUILD_KERNELS)
  add_library(elasticpin_kernels SHARED
      src/nf4_kernels.cu
      src/kv_kernels.cu
  )
  set_target_properties(elasticpin_kernels PROPERTIES
      OUTPUT_NAME elasticpin_kernels
      BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}"
      INSTALL_RPATH "$ORIGIN:${CUDAToolkit_LIBRARY_DIR}"
  )
  target_include_directories(elasticpin_kernels PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>$<INSTALL_INTERFACE:include>
  )
  target_link_libraries(elasticpin_kernels PUBLIC CUDA::cudart)
  target_compile_options(elasticpin_kernels PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>
  )
endif()

include(GNUInstallDirs)
install(TARGETS elasticpin elasticpin_shared
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(DIRECTORY include/elastic_pin DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

# Python wheel runtime component (used by scikit-build-core)
install(TARGETS elasticpin_shared
    LIBRARY DESTINATION elastic_pin/_lib
    COMPONENT elastic_pin_runtime
)

if(ELASTICPIN_BUILD_KERNELS)
  install(TARGETS elasticpin_kernels
      LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  )
  install(TARGETS elasticpin_kernels
      LIBRARY DESTINATION elastic_pin/_lib
      COMPONENT elastic_pin_runtime
  )
endif()
