#!/usr/bin/env bash
# One-time setup of bitnet.cpp (github.com/microsoft/BitNet) on Great Lakes, as a baseline for
# bench/bitnetcpp.py. Run from your machine; needs a live SSH connection (see
# scripts/greatlakes_setup.sh). Clones it to ~/BitNet, outside our repo, downloads Microsoft's
# prebuilt i2_s model (1.2 GB), and builds it in a compute-node job.

set -euo pipefail
cd "$(dirname "$0")/.."

GL_HOST="${GL_HOST:-greatlakes}"
SLURM_ACCOUNT="${SLURM_ACCOUNT:-cse583f26_class}"

# Its own venv: setup_env.py only needs pip and gguf-py here. huggingface_hub 1.0+ names its
# CLI `hf`, not `huggingface-cli`.
ssh -o BatchMode=yes "$GL_HOST" bash -s <<'EOF'
set -euo pipefail
cd ~
[[ -d BitNet ]] || git clone --recursive https://github.com/microsoft/BitNet.git
cd BitNet
export UV_CACHE_DIR=~/.cache/uv
[[ -x .venv/bin/python ]] || ~/.local/bin/uv venv -q --seed --managed-python -p 3.11 .venv
~/.local/bin/uv pip install -q -p .venv/bin/python "huggingface_hub[cli]" 3rdparty/llama.cpp/gguf-py
.venv/bin/hf download microsoft/BitNet-b1.58-2B-4T-gguf --local-dir models/BitNet-b1.58-2B-4T
EOF

scp -q scripts/greatlakes_bitnetcpp_build.sbatch "$GL_HOST:BitNet/build.sbatch"
job=$(ssh -o BatchMode=yes "$GL_HOST" \
    "cd ~/BitNet && sbatch --parsable --account=$SLURM_ACCOUNT build.sbatch")
echo "Submitted build job $job; waiting for it to finish (about 15 minutes)"
ssh -o BatchMode=yes "$GL_HOST" \
    "while squeue -h -j $job 2>/dev/null | grep -q .; do sleep 20; done
     sacct -j $job -X -n -o State,Elapsed,NodeList; tail -5 ~/BitNet/bitnetcpp-build-$job.log"
