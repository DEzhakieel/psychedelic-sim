#!/usr/bin/env bash
# Stream the EEG features and fit the simulator on the VM.
#
# Optional environment variables:
#   DATASET=all|psilocybin|dmt|ayahuasca   (default: all)
#   LIMIT=3                                 (testing subset, unset by default)
#   FIT_SEED=42
#
# Run inside tmux so an SSH disconnect does not stop the job:
#   tmux new -s fit
#   bash run.sh
#   # detach with Ctrl-b d; reattach with: tmux attach -t fit

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/psychedelic-sim}"
cd "$PROJECT_DIR"
# shellcheck disable=SC1091
source .venv/bin/activate

DATASET="${DATASET:-all}"
LIMIT="${LIMIT:-}"
FIT_SEED="${FIT_SEED:-42}"

fetch_args=(--dataset "$DATASET" --output features/features.csv)
if [[ -n "$LIMIT" ]]; then
    fetch_args+=(--limit "$LIMIT")
fi

mkdir -p features outputs/fit artifacts

echo "== Feature extraction ($DATASET) =="
python scripts/fetch_features.py "${fetch_args[@]}"

echo "== Fit =="
psychedelic-sim --fit \
    --fit-input features/features.csv \
    --fit-out outputs/fit \
    --seed "$FIT_SEED"

echo "== Artifacts =="
tar -czf artifacts/psychedelic-fit.tar.gz \
    features/features.csv \
    outputs/fit
sha256sum artifacts/psychedelic-fit.tar.gz | tee artifacts/SHA256SUMS
du -h artifacts/psychedelic-fit.tar.gz
echo
echo "Retrieve with:"
echo "  scp ubuntu@<public-ip>:$PROJECT_DIR/artifacts/psychedelic-fit.tar.gz ."
