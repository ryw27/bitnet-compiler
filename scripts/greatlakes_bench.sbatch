#!/bin/bash
# Paper bench suite. Target: finish in ~2h so results are available for write-up.
# Order: kernels → perf → e2e (eager|ternary first, Inductor last / skippable).
#SBATCH --job-name=bitnet-bench
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=bench-%j.log

set -euo pipefail

module load gcc/13.2.0 cmake/4.0.3
export OMP_NUM_THREADS=4 TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
export TORCHINDUCTOR_COMPILE_THREADS=4

echo "== methodology"
cat <<'EOF'
BitNet b1.58 ternary CPU kernels — 2h paper measurement plan
Node: 1× standard, Release -march=native, threads=4, CPU Torch

[A] Kernel microbench (bench/kernel.py)
    Flagship combined vs bf16 + ActQuant; M=1,128 × proj shapes
    Light research: avx + parallel, M=1 only on q/o + down

[B] perf stat on flagship kernel probe

[C] End-to-end (bench/model.py) — eager → ternary → inductor
    Prefill S=128 | Decode ctx=128 (+8 tokens)
    Inductor skipped if wall already >75m (CSV already flushed)
EOF

echo "== node"
hostname
date -Is
lscpu | grep "Model name"
grep -o 'avx512[a-z_]*' /proc/cpuinfo | sort -u | tr '\n' ' '
echo
.venv/bin/python - <<'PY'
import torch
from bitnet_compiler.compiler import KERNEL
print(f"torch={torch.__version__} cuda={torch.version.cuda} KERNEL={KERNEL}")
PY

echo "== build"
rm -rf build-node
cmake -S . -B build-node -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build build-node --target bitnet_ops -j 8 | tail -1
mkdir -p build
rm -f build/bitnet_ops*.so
cp build-node/bitnet_ops*.so build/
ls -la build/bitnet_ops*.so

rm -rf bench/results
mkdir -p bench/results

echo "== A kernel"
.venv/bin/python bench/kernel.py
test -n "$(ls bench/results/kernel_*.csv 2>/dev/null)"

echo "== B perf stat"
PERF_EVENTS=cycles,instructions,cache-references,cache-misses,branches,branch-misses,task-clock
perf stat -e "$PERF_EVENTS" -o bench/results/perf_kernel.txt -- \
  .venv/bin/python bench/perf_probe.py --iters 200
cat bench/results/perf_kernel.txt

echo "== C e2e (eager | ternary | inductor-if-budget)"
.venv/bin/python bench/model.py
test -n "$(ls bench/results/model_*.csv 2>/dev/null)"

echo "== artifacts"
ls -la bench/results/
date -Is
echo "DONE"
