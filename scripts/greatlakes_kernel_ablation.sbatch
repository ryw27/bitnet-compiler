#!/bin/bash
# Full kernel ablation (all variants). No E2E.
#SBATCH --job-name=bitnet-ablate
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --output=bench-ablate-%j.log

set -euo pipefail
module load gcc/13.2.0 cmake/4.0.3
export OMP_NUM_THREADS=4

echo "== node"; hostname; date -Is; lscpu | grep "Model name"

rm -rf build-node
cmake -S . -B build-node -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build build-node --target bitnet_ops -j 8 | tail -1
mkdir -p build
rm -f build/bitnet_ops*.so
cp build-node/bitnet_ops*.so build/

rm -rf bench/results
mkdir -p bench/results
.venv/bin/python bench/kernel.py
ls -la bench/results/
date -Is
echo DONE
