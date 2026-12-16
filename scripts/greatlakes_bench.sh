#!/usr/bin/env bash
# Run the benchmarks on a Great Lakes compute node, from your machine: syncs the code, submits
# scripts/greatlakes_bench.sbatch, waits for it, prints its log, and copies the results to
# bench/results/greatlakes/.
#
#   scripts/greatlakes_bench.sh
#
# Needs scripts/greatlakes_setup.sh to have run once, and a live SSH connection.

set -euo pipefail
cd "$(dirname "$0")/.."

GL_HOST="${GL_HOST:-greatlakes}"
GL_DIR="${GL_DIR:-bitnet-compiler}"
SLURM_ACCOUNT="${SLURM_ACCOUNT:-cse583f26_class}"

scripts/greatlakes_sync.sh

job=$(ssh -o BatchMode=yes "$GL_HOST" \
    "cd ~/$GL_DIR && sbatch --parsable --account=$SLURM_ACCOUNT scripts/greatlakes_bench.sbatch")
echo "Submitted job $job; waiting for it to finish"

ssh -o BatchMode=yes "$GL_HOST" \
    "while squeue -h -j $job 2>/dev/null | grep -q .; do sleep 20; done"
ssh -o BatchMode=yes "$GL_HOST" "sacct -j $job -X -n -o State,Elapsed,NodeList; cat ~/$GL_DIR/bench-$job.log"

mkdir -p bench/results/greatlakes
rsync -a "$GL_HOST:$GL_DIR/bench/results/" bench/results/greatlakes/
echo "Copied results to bench/results/greatlakes/"
