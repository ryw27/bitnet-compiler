#!/bin/bash
# Head-to-head: Microsoft bitnet.cpp (I2_S) on same GL class as our Torch benches.
# Matches our E2E shape as closely as llama-bench allows: prompt=128, gen=16, threads=4.
#SBATCH --job-name=bitnet-cpp
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=bitnetcpp-%j.log

set -euo pipefail

module load gcc/13.2.0 cmake/4.0.3
export OMP_NUM_THREADS=4
export CC=gcc CXX=g++

BITNET_ROOT="${BITNET_ROOT:-$HOME/BitNet}"
MODEL_DIR="${BITNET_ROOT}/models/BitNet-b1.58-2B-4T"
GGUF="${MODEL_DIR}/ggml-model-i2_s.gguf"
OUT_DIR="${HOME}/bitnet-compiler/bench/results"
# Use the uv-managed 3.12 from bitnet-compiler — system python is 3.6 and breaks pip.
PY="${HOME}/bitnet-compiler/.venv/bin/python"
mkdir -p "$OUT_DIR" "$MODEL_DIR"

echo "== node"
hostname
date -Is
lscpu | grep "Model name"
nproc
"$PY" -V
echo "BITNET_ROOT=$BITNET_ROOT"

cd "$BITNET_ROOT"
rm -rf .venv  # drop any broken system-python venv from prior attempts

echo "== codegen TL2 headers (include needed even with TL2=OFF)"
"$PY" utils/codegen_tl2.py --model bitnet_b1_58-3B --BM 160,320,320 --BK 96,96,96 --bm 32,32,32
test -f include/bitnet-lut-kernels.h

echo "== cmake configure (I2_S / MAD path; TL2 LUT off; gcc)"
rm -rf build
cmake -B build \
  -DBITNET_X86_TL2=OFF \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=gcc \
  -DCMAKE_CXX_COMPILER=g++ \
  -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_EXAMPLES=ON \
  -DLLAMA_BUILD_COMMON=ON \
  -DGGML_OPENMP=ON

echo "== build"
cmake --build build --config Release -j 8
test -x build/bin/llama-bench

if [[ ! -s "$GGUF" ]]; then
  echo "== download GGUF"
  "$HOME/bitnet-compiler/.venv/bin/hf" download microsoft/BitNet-b1.58-2B-4T-gguf \
    --local-dir "$MODEL_DIR"
fi
ls -lh "$GGUF"

echo "== llama-bench (align to our E2E: p=128, n=16, t=4, r=5)"
build/bin/llama-bench \
  -m "$GGUF" \
  -n 16 \
  -p 128 \
  -t 4 \
  -ngl 0 \
  -b 1 \
  -r 5 \
  | tee "$OUT_DIR/bitnetcpp_llama_bench_p128_n16_t4.txt"

echo "== llama-bench (their common: p=128, n=128, t=4)"
build/bin/llama-bench \
  -m "$GGUF" \
  -n 128 \
  -p 128 \
  -t 4 \
  -ngl 0 \
  -b 1 \
  -r 5 \
  | tee "$OUT_DIR/bitnetcpp_llama_bench_p128_n128_t4.txt"

echo "== artifacts"
ls -la "$OUT_DIR"/bitnetcpp_*
date -Is
echo "DONE"
