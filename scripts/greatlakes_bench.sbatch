#!/bin/bash
# Slurm job: build on the compute node, then run the kernel and model benchmarks.
# Submitted by scripts/greatlakes_bench.sh, which sets the account and working directory.
#SBATCH --job-name=bitnet-bench
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=bench-%j.log

set -euo pipefail
# 4 hours: the scalar kernels take minutes per forward pass, and bench/perf.py runs everything again

# gcc 13: the default gcc 8.5 can't build C++20, which PyTorch's runtime compiler also needs.
# cuda: the CUDA build of PyTorch asks for nvcc when CMake configures.
module load gcc/13.2.0 cmake/4.0.3 cuda/13.2.1
export OMP_NUM_THREADS=4 TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1

echo "== node"
hostname
lscpu | grep "Model name"
grep -o 'avx512[a-z_]*' /proc/cpuinfo | sort -u | tr '\n' ' '
echo

# Baseline, independent of our build. Set up once with scripts/greatlakes_bitnetcpp_setup.sh.
if [[ -x ~/BitNet/build/bin/llama-bench ]]; then
    echo "== bitnet.cpp"
    .venv/bin/python bench/bitnetcpp.py ~/BitNet || echo "bench/bitnetcpp.py failed (exit $?)"
fi

# Build here, not on the login node: -march=native targets the CPU that does the build.
echo "== build"
rm -rf build-node
cmake -S . -B build-node -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build build-node --target bitnet_ops -j 8 | tail -1
mkdir -p build
rm -f build/bitnet_ops*.so
cp build-node/bitnet_ops*.so build/

echo "== kernel"
.venv/bin/python bench/kernel.py || echo "bench/kernel.py failed (exit $?)"

echo "== model"
.venv/bin/python bench/model.py || echo "bench/model.py failed (exit $?)"

echo "== generate"
# Prefill and decode with a static KV cache, at 128 and 1024 prompt tokens
.venv/bin/python bench/generate.py || echo "bench/generate.py failed (exit $?)"

echo "== perf"
# Hardware counters, in runs separate from the timing above
.venv/bin/python bench/perf.py || echo "bench/perf.py failed (exit $?)"
