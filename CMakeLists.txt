cmake_minimum_required(VERSION 3.18)

find_program(GPU_RTA_GCC13 g++-13)
if(GPU_RTA_GCC13)
    set(CMAKE_CXX_COMPILER "${GPU_RTA_GCC13}")
    set(CMAKE_CUDA_HOST_COMPILER "${GPU_RTA_GCC13}")
endif()

project(GPU_RTA_Analysis LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -march=native")

if(DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

find_package(OpenMP REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(OpenCL REQUIRED)
find_package(OpenGL REQUIRED)
find_package(X11 REQUIRED)
find_package(PNG REQUIRED)

enable_testing()

add_executable(cuda_smoke tests/cuda_smoke.cu)
set_target_properties(cuda_smoke PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)

add_executable(openmp_smoke tests/openmp_smoke.cpp)
target_link_libraries(openmp_smoke PRIVATE OpenMP::OpenMP_CXX)

add_library(gpu_rta_common STATIC
    src/common/generator.cpp
)
target_include_directories(gpu_rta_common PUBLIC src/common)
target_link_libraries(gpu_rta_common PUBLIC OpenMP::OpenMP_CXX stdc++)

add_executable(rng_test tests/rng_test.cpp)
target_link_libraries(rng_test PRIVATE gpu_rta_common)

add_executable(layout_test tests/layout_test.cpp)
target_link_libraries(layout_test PRIVATE gpu_rta_common)

add_executable(generator_test tests/generator_test.cpp)
target_link_libraries(generator_test PRIVATE gpu_rta_common)
target_compile_definitions(generator_test PRIVATE
    GPU_RTA_EVIDENCE_PATH="${CMAKE_SOURCE_DIR}/results/correctness_evidence.csv")

add_library(gpu_rta_cpu STATIC
    src/cpu/rta.cpp
    src/cpu/rta_openmp.cpp
)
target_include_directories(gpu_rta_cpu PUBLIC src/cpu src/common)
target_link_libraries(gpu_rta_cpu PUBLIC gpu_rta_common OpenMP::OpenMP_CXX)

add_executable(rta_test tests/rta_test.cpp)
target_link_libraries(rta_test PRIVATE gpu_rta_cpu gpu_rta_common)
target_compile_definitions(rta_test PRIVATE
    GPU_RTA_EVIDENCE_PATH="${CMAKE_SOURCE_DIR}/results/correctness_evidence.csv")

add_executable(rta_cpu src/cpu/rta_cli.cpp)
target_link_libraries(rta_cpu PRIVATE gpu_rta_cpu gpu_rta_common)

add_executable(rta_bench bench/rta_bench.cpp)
target_link_libraries(rta_bench PRIVATE gpu_rta_cpu gpu_rta_common)

add_executable(rta_openmp_test tests/rta_openmp_test.cpp)
target_link_libraries(rta_openmp_test PRIVATE gpu_rta_cpu gpu_rta_common)

add_library(gpu_rta_cuda STATIC
    src/cuda/rta_cuda.cu
    src/cuda/rta_gpu_session.cu
)
target_include_directories(gpu_rta_cuda PUBLIC src/cuda src/cpu src/common)
target_link_libraries(gpu_rta_cuda PUBLIC gpu_rta_cpu gpu_rta_common CUDA::cudart ${CMAKE_DL_LIBS})
set_target_properties(gpu_rta_cuda PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)

add_executable(rta_cuda_test tests/rta_cuda_test.cu)
target_link_libraries(rta_cuda_test PRIVATE gpu_rta_cuda gpu_rta_cpu gpu_rta_common)
target_compile_definitions(rta_cuda_test PRIVATE
    GPU_RTA_EVIDENCE_PATH="${CMAKE_SOURCE_DIR}/results/correctness_evidence.csv")

add_library(gpu_rta_hybrid STATIC
    src/hybrid/rta_hybrid.cpp
)
target_include_directories(gpu_rta_hybrid PUBLIC src/hybrid)
target_link_libraries(gpu_rta_hybrid PUBLIC gpu_rta_cuda gpu_rta_cpu gpu_rta_common OpenMP::OpenMP_CXX)

add_executable(rta_hybrid_test tests/rta_hybrid_test.cpp)
target_link_libraries(rta_hybrid_test PRIVATE gpu_rta_hybrid)
target_compile_definitions(rta_hybrid_test PRIVATE
    GPU_RTA_EVIDENCE_PATH="${CMAKE_SOURCE_DIR}/results/correctness_evidence.csv")

add_executable(phase_hybrid_rta_bench bench/phase_hybrid_rta_bench.cpp)
target_link_libraries(phase_hybrid_rta_bench PRIVATE gpu_rta_hybrid)

add_executable(rta_cuda_bench bench/rta_cuda_bench.cu)
target_link_libraries(rta_cuda_bench PRIVATE gpu_rta_cuda gpu_rta_cpu gpu_rta_common)

add_library(gpu_rta_phase5 STATIC
    src/cuda/rta_phase5.cu
)
target_include_directories(gpu_rta_phase5 PUBLIC src/cuda src/cpu src/common)
target_link_libraries(gpu_rta_phase5 PUBLIC gpu_rta_cuda gpu_rta_cpu gpu_rta_common CUDA::cudart)
set_target_properties(gpu_rta_phase5 PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)

add_executable(rta_phase5_test tests/rta_phase5_test.cu)
target_link_libraries(rta_phase5_test PRIVATE gpu_rta_phase5 gpu_rta_cuda gpu_rta_cpu gpu_rta_common)
target_compile_definitions(rta_phase5_test PRIVATE
    GPU_RTA_EVIDENCE_PATH="${CMAKE_SOURCE_DIR}/results/correctness_evidence.csv")

add_executable(rta_phase5_bench bench/rta_phase5_bench.cu)
target_link_libraries(rta_phase5_bench PRIVATE gpu_rta_phase5 gpu_rta_cuda gpu_rta_cpu gpu_rta_common)

add_library(gpu_rta_sim STATIC
    src/sim/simulator.cpp
)
target_include_directories(gpu_rta_sim PUBLIC src/sim src/common)
target_link_libraries(gpu_rta_sim PUBLIC gpu_rta_cpu gpu_rta_common)

add_executable(sim_test tests/sim_test.cpp)
target_link_libraries(sim_test PRIVATE gpu_rta_sim gpu_rta_cpu gpu_rta_common)
target_compile_definitions(sim_test PRIVATE
    GPU_RTA_EVIDENCE_PATH="${CMAKE_SOURCE_DIR}/results/correctness_evidence.csv")

add_library(gpu_rta_sim_openmp STATIC
    src/sim/simulator_openmp.cpp
)
target_include_directories(gpu_rta_sim_openmp PUBLIC src/sim src/common)
target_link_libraries(gpu_rta_sim_openmp PUBLIC gpu_rta_sim gpu_rta_common OpenMP::OpenMP_CXX)

add_library(gpu_rta_sim_cuda STATIC
    src/cuda/simulator_cuda.cu
    src/cuda/trial_reduction.cu
)
target_include_directories(gpu_rta_sim_cuda PUBLIC src/cuda src/sim src/common)
target_link_libraries(gpu_rta_sim_cuda PUBLIC gpu_rta_sim gpu_rta_common CUDA::cudart CUDA::curand ${CMAKE_DL_LIBS})
set_target_properties(gpu_rta_sim_cuda PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
target_compile_options(gpu_rta_sim_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>
)

add_executable(sim_cuda_test tests/sim_cuda_test.cu)
target_link_libraries(sim_cuda_test PRIVATE gpu_rta_sim_cuda gpu_rta_sim_openmp gpu_rta_sim gpu_rta_cpu gpu_rta_common)
target_compile_definitions(sim_cuda_test PRIVATE
    GPU_RTA_EVIDENCE_PATH="${CMAKE_SOURCE_DIR}/results/correctness_evidence.csv")

add_executable(sim_phase7_bench bench/sim_phase7_bench.cu)
target_link_libraries(sim_phase7_bench PRIVATE gpu_rta_sim_cuda gpu_rta_sim_openmp gpu_rta_sim gpu_rta_cpu gpu_rta_common)

add_executable(phase9_calibrate bench/phase9_calibrate.cpp)
target_include_directories(phase9_calibrate PRIVATE src/experiments)
target_link_libraries(phase9_calibrate PRIVATE gpu_rta_sim_cuda gpu_rta_sim_openmp gpu_rta_sim gpu_rta_cpu gpu_rta_common)

add_executable(phase9_experiment bench/phase9_experiment.cpp)
target_include_directories(phase9_experiment PRIVATE src/experiments)
target_link_libraries(phase9_experiment PRIVATE gpu_rta_sim_cuda gpu_rta_sim_openmp gpu_rta_sim gpu_rta_cuda gpu_rta_cpu gpu_rta_common)

add_executable(phase10_rta_throughput bench/phase10_rta_throughput.cpp)
target_link_libraries(phase10_rta_throughput PRIVATE gpu_rta_cuda gpu_rta_cpu gpu_rta_common OpenMP::OpenMP_CXX)

add_executable(phase10_sim_bench bench/phase10_sim_bench.cpp)
target_link_libraries(phase10_sim_bench PRIVATE gpu_rta_sim_cuda gpu_rta_sim_openmp gpu_rta_sim gpu_rta_cpu gpu_rta_common OpenMP::OpenMP_CXX CUDA::curand)

add_executable(phase10_sim_reduction_bench bench/phase10_sim_reduction_bench.cu)
target_link_libraries(phase10_sim_reduction_bench PRIVATE gpu_rta_sim_cuda)

add_executable(phase10_kernel_occupancy bench/phase10_kernel_occupancy.cpp)
target_link_libraries(phase10_kernel_occupancy PRIVATE gpu_rta_phase5 gpu_rta_cuda gpu_rta_sim_cuda)

add_executable(phase10_rta_mapping_bench bench/phase10_rta_mapping_bench.cu)
target_link_libraries(phase10_rta_mapping_bench PRIVATE gpu_rta_phase5 gpu_rta_cuda gpu_rta_cpu gpu_rta_common)

add_executable(phase10_openmp_profile bench/phase10_openmp_profile.cpp)
target_link_libraries(phase10_openmp_profile PRIVATE gpu_rta_cpu gpu_rta_common OpenMP::OpenMP_CXX)

add_library(gpu_rta_opencl STATIC
    src/opencl/rta_opencl.cpp
)
target_include_directories(gpu_rta_opencl PUBLIC src/opencl src/cpu src/common)
target_link_libraries(gpu_rta_opencl PUBLIC gpu_rta_cpu gpu_rta_common OpenCL::OpenCL)

add_executable(rta_opencl_test tests/rta_opencl_test.cpp)
target_link_libraries(rta_opencl_test PRIVATE gpu_rta_opencl gpu_rta_cpu gpu_rta_common)
target_compile_definitions(rta_opencl_test PRIVATE
    GPU_RTA_EVIDENCE_PATH="${CMAKE_SOURCE_DIR}/results/correctness_evidence.csv")

target_link_libraries(phase10_rta_throughput PRIVATE gpu_rta_opencl)

add_executable(phase11_opengl_heatmap
    src/visualization/phase11_opengl_heatmap.cpp
)
target_link_libraries(phase11_opengl_heatmap PRIVATE
    OpenGL::GL X11::X11 PNG::PNG)

add_executable(phase11_rta_profile bench/phase11_rta_profile.cpp)
target_link_libraries(phase11_rta_profile PRIVATE
    gpu_rta_opencl gpu_rta_cuda gpu_rta_cpu gpu_rta_common
    OpenMP::OpenMP_CXX)

add_test(NAME cuda_smoke COMMAND cuda_smoke)
add_test(NAME openmp_smoke COMMAND openmp_smoke)
add_test(NAME rng_test COMMAND rng_test)
add_test(NAME layout_test COMMAND layout_test)
add_test(NAME generator_test COMMAND generator_test)
add_test(NAME rta_test COMMAND rta_test)
add_test(NAME rta_openmp_test COMMAND rta_openmp_test)
add_test(NAME rta_cuda_test COMMAND rta_cuda_test)
add_test(NAME rta_cuda_i5 COMMAND rta_cuda_test --i5)
add_test(NAME rta_phase5_test COMMAND rta_phase5_test)
add_test(NAME sim_test COMMAND sim_test)
add_test(NAME sim_cuda_test COMMAND sim_cuda_test)
add_test(NAME sim_cuda_lane_stride COMMAND sim_cuda_test --lane-stride)
add_test(NAME sim_cuda_i5 COMMAND sim_cuda_test --i5)
add_test(NAME rta_opencl_test COMMAND rta_opencl_test)
add_test(NAME rta_hybrid_test COMMAND rta_hybrid_test)
add_test(NAME rta_hybrid_i5 COMMAND rta_hybrid_test --i5)
