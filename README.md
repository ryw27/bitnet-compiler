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
