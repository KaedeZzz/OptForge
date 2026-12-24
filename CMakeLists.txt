cmake_minimum_required(VERSION 3.20)
project(OptForge VERSION 0.1.0 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/EHsc> $<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>)
endif()

find_package(OpenMP)

option(OPTFORGE_ENABLE_CUDA "Build CUDA backend and benchmarks" ON)
if(OPTFORGE_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 20)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES 89)
        endif()
        find_package(CUDAToolkit REQUIRED)
    endif()
endif()

add_library(optforge STATIC
    src/quadratic.cpp
    src/diagonal_quadratic.cpp
    src/gradient_descent.cpp
    src/momentum.cpp
    src/adam.cpp
)

target_include_directories(optforge PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(OpenMP_CXX_FOUND)
    target_compile_options(optforge PUBLIC $<$<COMPILE_LANGUAGE:CXX>:${OpenMP_CXX_FLAGS}>)
    target_link_libraries(optforge PUBLIC ${OpenMP_CXX_LIBRARIES})
endif()

enable_testing()

add_executable(test_quadratic tests/test_quadratic.cpp)
target_link_libraries(test_quadratic PRIVATE optforge)

add_test(NAME quadratic COMMAND test_quadratic)

add_executable(test_diagonal_quadratic tests/test_diagonal_quadratic.cpp)
target_link_libraries(test_diagonal_quadratic PRIVATE optforge)

add_test(NAME diagonal_quadratic COMMAND test_diagonal_quadratic)

add_executable(test_gradient_descent tests/test_gradient_descent.cpp)
target_link_libraries(test_gradient_descent PRIVATE optforge)

add_test(NAME gradient_descent COMMAND test_gradient_descent)
set_tests_properties(gradient_descent PROPERTIES TIMEOUT 10)

add_executable(test_momentum tests/test_momentum.cpp)
target_link_libraries(test_momentum PRIVATE optforge)

add_test(NAME momentum COMMAND test_momentum)
set_tests_properties(momentum PROPERTIES TIMEOUT 10)

add_executable(test_adam tests/test_adam.cpp)
target_link_libraries(test_adam PRIVATE optforge)

add_test(NAME adam COMMAND test_adam)
set_tests_properties(adam PROPERTIES TIMEOUT 10)

add_executable(test_host_buffer tests/test_host_buffer.cpp)
target_link_libraries(test_host_buffer PRIVATE optforge)

add_test(NAME host_buffer COMMAND test_host_buffer)
set_tests_properties(host_buffer PROPERTIES TIMEOUT 10)

add_executable(test_concepts tests/test_concepts.cpp)
target_link_libraries(test_concepts PRIVATE optforge)

add_test(NAME concepts COMMAND test_concepts)
set_tests_properties(concepts PROPERTIES TIMEOUT 10)

add_executable(test_adam_solver tests/test_adam_solver.cpp)
target_link_libraries(test_adam_solver PRIVATE optforge)

add_test(NAME adam_solver COMMAND test_adam_solver)
set_tests_properties(adam_solver PROPERTIES TIMEOUT 10)

add_executable(gradient_descent_example examples/gradient_descent_example.cpp)
target_link_libraries(gradient_descent_example PRIVATE optforge)

add_executable(bench_stream benchmark/bench_stream.cpp)
target_link_libraries(bench_stream PRIVATE optforge)

add_executable(bench_adam benchmark/bench_adam.cpp)
target_link_libraries(bench_adam PRIVATE optforge)

if(CMAKE_CUDA_COMPILER)
    add_executable(test_device_buffer tests/test_device_buffer.cu)
    target_link_libraries(test_device_buffer PRIVATE optforge CUDA::cudart)
    add_test(NAME device_buffer COMMAND test_device_buffer)
    set_tests_properties(device_buffer PROPERTIES TIMEOUT 10)

    add_executable(bench_stream_cuda benchmark/bench_stream_cuda.cu)
    target_link_libraries(bench_stream_cuda PRIVATE optforge CUDA::cudart)

    add_executable(test_adam_cuda tests/test_adam_cuda.cu)
    target_link_libraries(test_adam_cuda PRIVATE optforge CUDA::cudart)
    if(MSVC AND OpenMP_CXX_FOUND)
        target_compile_options(test_adam_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/openmp -Xcompiler=/arch:AVX2>)
    endif()
    add_test(NAME adam_cuda COMMAND test_adam_cuda)
    set_tests_properties(adam_cuda PROPERTIES TIMEOUT 15)

    add_executable(bench_adam_cuda benchmark/bench_adam_cuda.cu)
    target_link_libraries(bench_adam_cuda PRIVATE optforge CUDA::cudart)
    if(MSVC AND OpenMP_CXX_FOUND)
        target_compile_options(bench_adam_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/openmp -Xcompiler=/arch:AVX2>)
    endif()

    add_executable(test_tv_denoising_cuda tests/test_tv_denoising_cuda.cu)
    target_link_libraries(test_tv_denoising_cuda PRIVATE optforge CUDA::cudart)
    add_test(NAME tv_denoising_cuda COMMAND test_tv_denoising_cuda)
    set_tests_properties(tv_denoising_cuda PROPERTIES TIMEOUT 15)

    add_executable(bench_tv_denoising_cuda benchmark/bench_tv_denoising_cuda.cu)
    target_link_libraries(bench_tv_denoising_cuda PRIVATE optforge CUDA::cudart)
    if(MSVC AND OpenMP_CXX_FOUND)
        target_compile_options(bench_tv_denoising_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/openmp -Xcompiler=/arch:AVX2>)
    endif()
endif()
