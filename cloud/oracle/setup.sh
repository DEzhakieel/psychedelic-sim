#!/usr/bin/env bash
# Install the project and its EEG dependencies on an Ubuntu 24.04 VM.
#
# Usage:
#   bash setup.sh https://github.com/<user>/<private-repo>.git
#
# The repository must be private. Use an SSH URL and a deploy key instead if
# you do not want to store a GitHub token on the VM.

set -euo pipefail

REPO_URL="${1:-${REPO_URL:-}}"
if [[ -z "$REPO_URL" ]]; then
    echo "usage: $0 <git-url>" >&2
    exit 1
fi

PROJECT_DIR="${PROJECT_DIR:-$HOME/psychedelic-sim}"

echo "== System packages =="
sudo apt-get update
sudo apt-get install -y \
    build-essential \
    git \
    libgomp1 \
    python3-pip \
    python3-venv

echo "== Repository =="
if [[ -d "$PROJECT_DIR/.git" ]]; then
    git -C "$PROJECT_DIR" pull --ff-only
else
    git clone "$REPO_URL" "$PROJECT_DIR"
fi

cd "$PROJECT_DIR"

echo "== Python environment =="
python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip wheel
python -m pip install -e ".[eeg,dev]"

echo "== Sanity check =="
python -c "import mne, numpy, scipy; print('mne', mne.__version__)"
if [[ "${SKIP_TESTS:-0}" != "1" ]]; then
    python -m pytest -q
fi

echo
echo "Setup complete: $PROJECT_DIR"
df -h "$PROJECT_DIR"
