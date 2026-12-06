Bitnet Compiler is a PyTorch FX compiler emitting AVX-512 ternary CPU kernels for BitNet b1.58

Native build/run currently supports Linux x86 only (AVX).

## Build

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
