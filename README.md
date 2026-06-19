# MLIR2JSON

This is an MLIR serializer and deserializer that converts MLIR modules to and from JSON format.
It is designed to interface with the MLIR IR outside of the MLIR ecosystem.

## Build

First, build llvm and mlir.
The following command is what I used to build llvm and mlir but you may want to adjust the options to your needs following [these build instructions](https://llvm.org/docs/CMake.html).

```bash
cmake -G Ninja -S llvm -B build \
  -DCMAKE_C_COMPILER=clang \
  -DCMAKE_CXX_COMPILER=clang++ \
  -DLLVM_ENABLE_LLD=ON \
  -DLLVM_ENABLE_PROJECTS=mlir \
  -DLLVM_INCLUDE_TOOLS=ON \
  -DMLIR_ENABLE_BINDINGS_PYTHON=OFF \
  -DLLVM_ENABLE_BINDINGS=OFF \
  -DLLVM_INCLUDE_TESTS=OFF \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DLLVM_USE_SPLIT_DWARF=ON \
  -DLLVM_ENABLE_ASSERTIONS=ON

cmake --build build
```

Or if you are on MacOS:

```bash
cmake -G Ninja -S llvm -B build \
  -DCMAKE_C_COMPILER=clang \
  -DCMAKE_CXX_COMPILER=clang++ \
  -DLLVM_ENABLE_PROJECTS=mlir \
  -DLLVM_TARGETS_TO_BUILD=Native \
  -DLLVM_INCLUDE_TOOLS=ON \
  -DMLIR_ENABLE_BINDINGS_PYTHON=OFF \
  -DLLVM_ENABLE_BINDINGS=OFF \
  -DLLVM_INCLUDE_TESTS=OFF \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DLLVM_ENABLE_ASSERTIONS=ON \
  -DLLVM_OPTIMIZED_TABLEGEN=ON \
  -DLLVM_CCACHE_BUILD=ON

cmake --build build
```

Then, from the root of the repository, build this project.

```bash
cmake -G Ninja -S . -B build \
  -DMLIR_DIR=<llvm>/build/lib/cmake/mlir \
  -DLLVM_DIR=<llvm>/build/lib/cmake/llvm \
  -DCMAKE_BUILD_TYPE=Debug

cmake --build build
```

where `<llvm>` is the path to the llvm repository you built in the previous step.

## Usage

```bash
mlir2json to-json   <input.mlir> -o <output.json> # Convert MLIR to JSON
mlir2json from-json <input.json> -o <output.mlir> # Convert JSON to MLIR
```

## Test

You can run the tests with:

```bash
./tests/e2e.sh
```
