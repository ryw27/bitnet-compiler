Bitnet Compiler is a PyTorch FX compiler emitting AVX-512 ternary CPU kernels for BitNet b1.58

Native build/run supports Linux x86 (AVX) and Mac.

## Results
TODO

## Build

Linux configure needs the CUDA 13.2 toolkit (`nvcc`). On WSL, install `cuda-toolkit-13-2` only.

Mac configure needs Homebrew libomp: `brew install libomp`.

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target bitnet_ops
```

Debug-Build

```
cmake -S . -B build-debug -DCMAKE_BUILD_TYPE=Debug
cmake --build build-debug --target bitnet_ops
```

## Run
```
source .venv/bin/activate
uv sync
bitnetc (or uv run bitnetc)
```


Debug logs: `bitnetc --debug` (or `uv run bitnetc --debug`)

`bitnetc` loads `build/bitnet_ops*.so`.

## How it works
# Frontend compiler
Our compiler does two things:
1. Packs ternary weight parameters
2. Runs a graph pass over the BitNet b1.58 transformer model graph

The graph pass replaces the 7 ternary projection operations (`q`, `k`, `v`, `o`, `gate`, `up`, `down`) in each layer along with their surrounding scaling ops. In default PyTorch, `AutoBitLinear` runs a fake quantization chain before `aten.linear`, simulating INT8 rounding and clamping in float32 before rescaling back to bfloat16 so standard float linear kernels can run. PyTorch does not natively support matrix multiplication on ternary weights, paying overhead of fake quantization. Our pass bypasses this fake-quant chain and routes the unquantized activations (which are also packed tightly together) straight into our custom C++ kenrel.

# Packer
Our packer is written in C++ and packs the weights as tightly as possible in order to fit as many weights in the processor cache as possible. Although it is technically possible to pack 5 weights per byte since each weight only needs 1.58 bits, this is not friendly to AVX-512. Thus, we use 2 bits per weight with the following representation:
    - 00 -> 0
    - 01 -> 1
    - 10 -> -1

We calculate projections by taking: $Y = XW^T$. Thus, we store weights in row major fashion, packing 4 weights per byte aligned along a multiple of 64 to ensure that we have a clean fit of 64 * 4 = 256 weights per cache line.



