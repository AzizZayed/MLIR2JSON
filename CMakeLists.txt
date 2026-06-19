cmake_minimum_required(VERSION 3.20.0)
project(MLIR2JSON LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17 CACHE STRING "C++ standard to conform to")
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(LLVM REQUIRED CONFIG)
find_package(MLIR REQUIRED CONFIG)
message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")

set(MLIR2JSON_EXPECTED_LLVM_MAJOR 21)
# Ensure that the LLVM version is the expected one.
if(NOT LLVM_VERSION_MAJOR STREQUAL MLIR2JSON_EXPECTED_LLVM_MAJOR)
  message(FATAL_ERROR "Found LLVM ${LLVM_PACKAGE_VERSION} at ${LLVM_DIR}, but expected major version ${MLIR2JSON_EXPECTED_LLVM_MAJOR}.")
endif()
# Ensure that the LLVM and MLIR versions match.
if(NOT LLVM_VERSION_MAJOR STREQUAL MLIR_VERSION_MAJOR)
  message(FATAL_ERROR "LLVM (${LLVM_PACKAGE_VERSION}) and MLIR (${MLIR_PACKAGE_VERSION}) versions differ.")
endif()

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})
add_definitions(${LLVM_DEFINITIONS})

set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_BINARY_DIR})

add_llvm_executable(mlir2json mlir2json.cpp)
llvm_update_compile_flags(mlir2json)

# main() only registers all dialects and parses/serializes IR; no passes,
# conversions, opt, or extensions are used, so keep the link set minimal.
get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)
set(LLVM_LINK_COMPONENTS
  Support
)

set(LIBS
  ${dialect_libs}

  MLIRParser
  MLIRIR
  MLIRSupport
)

mlir_target_link_libraries(mlir2json PRIVATE ${LIBS})
llvm_update_compile_flags(mlir2json)
mlir_check_all_link_libraries(mlir2json)

# cmake -G Ninja -S . -B build -DLLVM_DIR=~/lib/llvm/build/lib/cmake/llvm -DMLIR_DIR=~/lib/llvm/build/lib/cmake/mlir
# cmake --build build
