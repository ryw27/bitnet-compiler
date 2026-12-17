#!/bin/bash
# Full paper suite on one node:
#   correctness → kernel ablation → E2E (eager|ternary|inductor) → bitnet.cpp → perf
#SBATCH --job-name=bitnet-full
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=bench-full-%j.log

set -euo pipefail

module load gcc/13.2.0 cmake/4.0.3
export OMP_NUM_THREADS=4
export TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
export TORCHINDUCTOR_COMPILE_THREADS=4
export CC=gcc CXX=g++

REPO="${SLURM_SUBMIT_DIR:-$HOME/bitnet-compiler}"
BITNET_ROOT="${BITNET_ROOT:-$HOME/BitNet}"
GGUF="${BITNET_ROOT}/models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf"
OUT="$REPO/bench/results"
cd "$REPO"

echo "== methodology"
cat <<'EOF'
Full suite (one node, threads=4, CPU Torch)
[0] correctness.py — packed/unpacked kernel agreement
[A] kernel.py — flagship vs bf16/ActQuant + all-kernel ablation
[B] model.py — HF eager | ternary combined | inductor (KV-cache)
[C] bitnet.cpp llama-bench — I2_S pp128 / tg16 / tg128
[D] perf stat — flagship probe
EOF

echo "== node"
hostname
date -Is
lscpu | grep "Model name"
.venv/bin/python - <<'PY'
import torch
from bitnet_compiler.compiler import KERNEL
print(f"torch={torch.__version__} KERNEL={KERNEL}")
PY

echo "== build bitnet_ops"
rm -rf build-node
cmake -S . -B build-node -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build build-node --target bitnet_ops -j 8 | tail -1
mkdir -p build
rm -f build/bitnet_ops*.so
cp build-node/bitnet_ops*.so build/

rm -rf bench/results
mkdir -p bench/results

echo "== 0 correctness"
.venv/bin/python bench/correctness.py | tee bench/results/correctness.txt

echo "== A kernel ablation"
.venv/bin/python bench/kernel.py
test -n "$(ls bench/results/kernel_*.csv 2>/dev/null)"

echo "== B e2e eager | ternary | inductor"
# Allow full inductor attempt (budget 75m >> this job)
.venv/bin/python bench/model.py
test -n "$(ls bench/results/model_*.csv 2>/dev/null)"

echo "== C bitnet.cpp"
if [[ ! -x "$BITNET_ROOT/build/bin/llama-bench" ]]; then
  echo "llama-bench missing — building BitNet (I2_S, TL2 off)"
  cd "$BITNET_ROOT"
  PY="$REPO/.venv/bin/python"
  "$PY" utils/codegen_tl2.py --model bitnet_b1_58-3B --BM 160,320,320 --BK 96,96,96 --bm 32,32,32
  rm -rf build
  cmake -B build -DBITNET_X86_TL2=OFF -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ \
    -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_COMMON=ON -DGGML_OPENMP=ON
  cmake --build build --config Release -j 8
  cd "$REPO"
fi
test -s "$GGUF"
"$BITNET_ROOT/build/bin/llama-bench" -m "$GGUF" -n 16 -p 128 -t 4 -ngl 0 -b 1 -r 5 \
  | tee bench/results/bitnetcpp_p128_n16_t4.txt
"$BITNET_ROOT/build/bin/llama-bench" -m "$GGUF" -n 128 -p 128 -t 4 -ngl 0 -b 1 -r 5 \
  | tee bench/results/bitnetcpp_p128_n128_t4.txt

echo "== D perf"
PERF_EVENTS=cycles,instructions,cache-references,cache-misses,branches,branch-misses,task-clock
perf stat -e "$PERF_EVENTS" -o bench/results/perf_kernel.txt -- \
  .venv/bin/python bench/perf_probe.py --iters 200
cat bench/results/perf_kernel.txt

echo "== artifacts"
ls -la bench/results/
date -Is
echo DONE
