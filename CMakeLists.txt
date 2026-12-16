cmake_minimum_required(VERSION 3.24)
project(bitnet_compiler LANGUAGES CXX)

# C++ 20
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Find python executable
set(Python_EXECUTABLE "${CMAKE_SOURCE_DIR}/.venv/bin/python" CACHE FILEPATH "")
find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
# Find PyTorch CMake config
execute_process(
  COMMAND "${Python_EXECUTABLE}" -c "import torch; print(torch.utils.cmake_prefix_path)"
  OUTPUT_VARIABLE TORCH_CMAKE_PREFIX
  OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)
list(APPEND CMAKE_PREFIX_PATH "${TORCH_CMAKE_PREFIX}")
# TorchConfig's find_library calls also search system paths, so a Homebrew
# libtorch in /opt/homebrew/lib would shadow the venv's. Search only the venv.
set(CMAKE_FIND_USE_CMAKE_SYSTEM_PATH OFF)
set(CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH OFF)
find_package(Torch REQUIRED)
find_library(TORCH_PYTHON_LIBRARY torch_python PATHS "${TORCH_INSTALL_PREFIX}/lib" NO_DEFAULT_PATH REQUIRED)
unset(CMAKE_FIND_USE_CMAKE_SYSTEM_PATH)
unset(CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH)

# Compile listed.cpp files into a .so for the python executables
Python_add_library(bitnet_ops MODULE WITH_SOABI
  cpp/src/packer.cpp
  cpp/src/quantization.cpp
  cpp/src/parallel_kernel.cpp
  cpp/src/avx_kernel.cpp
  cpp/src/ternary_kernel.cpp
)
# Wire our cpp files with includes and PyTorch CMake build
target_include_directories(bitnet_ops PRIVATE cpp/include)
target_compile_definitions(bitnet_ops PRIVATE TORCH_EXTENSION_NAME=bitnet_ops)
target_compile_options(bitnet_ops PRIVATE ${TORCH_CXX_FLAGS})
# Build for the host CPU, so AVX-512 kernels are compiled in where the CPU has them
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_compile_options(bitnet_ops PRIVATE -march=native)
endif()
target_link_libraries(bitnet_ops PRIVATE ${TORCH_LIBRARIES} ${TORCH_PYTHON_LIBRARY})
set_target_properties(bitnet_ops PROPERTIES
  BUILD_RPATH "${TORCH_INSTALL_PREFIX}/lib"
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

# OpenMP: Apple needs Homebrew libomp for its headers
if(APPLE AND NOT DEFINED OpenMP_ROOT)
  execute_process(
    COMMAND brew --prefix libomp
    OUTPUT_VARIABLE OpenMP_ROOT
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
endif()
# Link the libomp bundled with PyTorch: loading Homebrew's copy as well aborts with OMP Error #15.
if(APPLE)
  set(OpenMP_libomp_LIBRARY "${TORCH_INSTALL_PREFIX}/lib/libomp.dylib" CACHE FILEPATH "" FORCE)
endif()
find_package(OpenMP REQUIRED COMPONENTS CXX)
target_link_libraries(bitnet_ops PRIVATE OpenMP::OpenMP_CXX)
if(APPLE)
  # PyTorch's libomp records a build-machine path as its install name; find it through our rpath.
  add_custom_command(TARGET bitnet_ops POST_BUILD
    COMMAND install_name_tool -change /opt/llvm-openmp/lib/libomp.dylib @rpath/libomp.dylib
            "$<TARGET_FILE:bitnet_ops>")
endif()
