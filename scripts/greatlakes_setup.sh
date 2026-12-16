#!/usr/bin/env bash
# One-time Great Lakes setup, run from your machine: copies the code and model, installs uv,
# and creates the venv.
#
# First add to ~/.ssh/config (so later ssh calls reuse one login):
#
#   Host greatlakes
#     HostName greatlakes.arc-ts.umich.edu
#     User <uniqname>
#     ControlMaster auto
#     ControlPath ~/.ssh/cm-%r@%h:%p
#     ControlPersist 8h
#
# then log in once in a real terminal and approve Duo:
#
#   ssh -o PubkeyAuthentication=no greatlakes

set -euo pipefail
cd "$(dirname "$0")/.."

GL_HOST="${GL_HOST:-greatlakes}"
GL_DIR="${GL_DIR:-bitnet-compiler}"

if ! ssh -o BatchMode=yes "$GL_HOST" true 2>/dev/null; then
    echo "No SSH connection to $GL_HOST. Log in first: ssh -o PubkeyAuthentication=no $GL_HOST" >&2
    exit 1
fi

scripts/greatlakes_sync.sh --models

# uv's own Python (--managed-python): the system Python 3.12 has no headers, so CMake can't
# find Python's Development.Module.
ssh -o BatchMode=yes "$GL_HOST" bash -s <<EOF
set -euo pipefail
if [[ ! -x ~/.local/bin/uv ]]; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
cd ~/$GL_DIR
~/.local/bin/uv sync --managed-python
EOF
echo "Great Lakes setup done. Run benchmarks with scripts/greatlakes_bench.sh"
