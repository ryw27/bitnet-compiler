#!/bin/bash
# Re-bench after N-tile parallel AVX rewrite (decode-focused).
#SBATCH --job-name=bitnet-par
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=bench-par-%j.log

set -euo pipefail

module load gcc/13.2.0 cmake/4.0.3
export OMP_NUM_THREADS=4 TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1

echo "== node"; hostname; date -Is; lscpu | grep "Model name"
.venv/bin/python - <<'PY'
import torch
from bitnet_compiler.compiler import KERNEL
print(f"torch={torch.__version__} KERNEL={KERNEL} threads={torch.get_num_threads()}")
PY

echo "== build"
rm -rf build-node
cmake -S . -B build-node -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build build-node --target bitnet_ops -j 8 | tail -1
mkdir -p build
rm -f build/bitnet_ops*.so
cp build-node/bitnet_ops*.so build/

rm -rf bench/results
mkdir -p bench/results

echo "== A kernel (flagship + research)"
.venv/bin/python bench/kernel.py
test -n "$(ls bench/results/kernel_*.csv 2>/dev/null)"

echo "== B e2e eager|ternary only (skip inductor for turnaround)"
.venv/bin/python - <<'PY'
# Patch: run model main path without inductor by setting budget gate to 0 after eager+ternary
# Easier: invoke model with env BITNET_SKIP_INDUCTOR=1
import os
os.environ["BITNET_SKIP_INDUCTOR"] = "1"
import bench.model as m
# Force skip before inductor
m.BUDGET_SKIP_INDUCTOR_S = 0
m.main()
PY

echo "== C perf"
PERF_EVENTS=cycles,instructions,cache-references,cache-misses,branches,branch-misses,task-clock
perf stat -e "$PERF_EVENTS" -o bench/results/perf_kernel.txt -- \
  .venv/bin/python bench/perf_probe.py --iters 200
cat bench/results/perf_kernel.txt

echo "== artifacts"; ls -la bench/results/; date -Is; echo DONE
