#!/usr/bin/env bash
# Copy this checkout's files to Great Lakes: tracked files with any uncommitted changes, and new
# files git doesn't ignore.
#
#   scripts/greatlakes_sync.sh            code only
#   scripts/greatlakes_sync.sh --models   code and models/ (2.2 GB; needed once)
#
# Needs a live SSH connection to $GL_HOST: see scripts/greatlakes_setup.sh.

set -euo pipefail
cd "$(dirname "$0")/.."

GL_HOST="${GL_HOST:-greatlakes}"
GL_DIR="${GL_DIR:-bitnet-compiler}"  # relative to the home directory on Great Lakes

ssh -o BatchMode=yes "$GL_HOST" "mkdir -p $GL_DIR"
# Skip tracked files deleted in the working tree (macOS rsync has no --ignore-missing-args)
git ls-files --cached --others --exclude-standard \
    | while IFS= read -r f; do [[ -e "$f" ]] && echo "$f"; done \
    | rsync -a --files-from=- . "$GL_HOST:$GL_DIR/"
echo "Synced code to $GL_HOST:$GL_DIR"

if [[ "${1:-}" == "--models" ]]; then
    rsync -a --partial models/ "$GL_HOST:$GL_DIR/models/"
    echo "Synced models to $GL_HOST:$GL_DIR/models"
fi
