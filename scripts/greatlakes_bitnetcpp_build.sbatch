#!/bin/bash
# Slurm job: build bitnet.cpp in ~/BitNet on a compute node (its build targets the CPU it runs
# on). Submitted by scripts/greatlakes_bitnetcpp_setup.sh.
#SBATCH --job-name=bitnetcpp-build
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=bitnetcpp-build-%j.log

set -euo pipefail
cd ~/BitNet

# bitnet.cpp builds with clang (18 or newer). clang must use gcc 13's libstdc++: the system gcc
# 8.5's needs -lstdc++fs for std::filesystem, so linking fails. Lmod won't load the gcc and llvm
# modules together, so name gcc 13's prefix directly. The rpaths let the binaries find gcc 13's
# libstdc++ and llvm's OpenMP runtime (libomp) at run time without loading either module.
module load llvm/22.1.3 cmake/4.0.3
GCC_ROOT=/sw/pkgs/arc/gcc/13.2.0
LLVM_LIBS=$LLVM_ROOT/lib/x86_64-unknown-linux-gnu
export CFLAGS="--gcc-toolchain=$GCC_ROOT" CXXFLAGS="--gcc-toolchain=$GCC_ROOT"
export LDFLAGS="--gcc-toolchain=$GCC_ROOT -Wl,-rpath,$GCC_ROOT/lib64 -Wl,-rpath,$LLVM_LIBS"

hostname
lscpu | grep "Model name"
rm -rf build
# -md with the prebuilt i2_s model already present: setup_env.py only generates code and builds
.venv/bin/python setup_env.py -md models/BitNet-b1.58-2B-4T -q i2_s
# Must run with no modules loaded: the benchmark job loads gcc, not llvm
module purge
ldd build/bin/llama-bench | grep "not found" && exit 1
ls build/bin/llama-bench
