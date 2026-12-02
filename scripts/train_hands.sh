#!/bin/bash
# Train Sprout hand pose tracking (PRESET[hands]) on clips of sprout_tests/scripts/record_hand_clips.py.
# Usage: bash scripts/train_hands.sh <log_dir> <clip file> [extra train.py flags]
# PRESET_NAME: hands (default) or hands_dr. PYTHON: the interpreter, for example the sprout_tests environment (it has blinkmimic as an editable package).
# expandable_segments: the imagined rollouts of Sprout call the forward kinematics in every observation, and without it
# the fragmented torch cache and the graph pools fill a 32 GB GPU that other processes share.
set -eu
cd "$(dirname "$0")/.."
source scripts/presets.sh
LOG_DIR=${1:?usage: bash scripts/train_hands.sh <log_dir> <clip file> [train.py flags]}; shift
CLIPS=${1:?usage: bash scripts/train_hands.sh <log_dir> <clip file> [train.py flags]}; shift
mkdir -p "$LOG_DIR"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
PYTHONPATH=src ${PYTHON:-uv run python} -u -m blinkmimic.train --log_dir "$LOG_DIR" ${PRESET[${PRESET_NAME:-hands}]} --clips "$CLIPS" "$@" 2>&1 \
  | tee "$LOG_DIR/stdout.log"
