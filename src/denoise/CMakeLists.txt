cmake_minimum_required(VERSION 3.18)
project(denoise LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

find_package(CUDAToolkit 11.7 REQUIRED)

add_library(denoise_gpu SHARED
  denoise_gpu.cpp
  denoise.h
  denoise_gpu.h
  cpu_utils.cpp
  noise_filters.cu
  bilateral_filter.cu
  guided_filter.cu
  matching_pursuit.cu
  total_variation.cu
  cuda_utils.cu
)
target_include_directories(denoise_gpu PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_compile_definitions(denoise_gpu PRIVATE
  DENOISE_BUILD
)
target_link_libraries(denoise_gpu PRIVATE
  CUDA::cudart
)
target_compile_options(denoise_gpu PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>
)
set_target_properties(denoise_gpu PROPERTIES
  OUTPUT_NAME denoise_gpu
  CUDA_STANDARD 17
  CUDA_STANDARD_REQUIRED ON
)
if(CMAKE_VERSION VERSION_GREATER "3.23")
  set_property(TARGET denoise_gpu PROPERTY CUDA_ARCHITECTURES all-major)
endif()
