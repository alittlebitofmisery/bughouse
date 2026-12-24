#!/bin/bash
# Starts the overnight training, or carries on from its last save. Does nothing if it is already running.
cd "$(dirname "$0")/.." || exit 1
if [ -f runs/overnight/net.pt ]; then echo "The overnight training is already finished."; exit 0; fi
if [ -f runs/overnight.pid ] && ps -p "$(cat runs/overnight.pid)" -o command= 2>/dev/null | grep -q train_onemind; then
  echo "The training is already running."; exit 0
fi
mkdir -p runs
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PY=${PY:-.venv/bin/python}
nohup "$PY" train/train_onemind.py ${GPU_FLAG---gpu-only} --data ${DATA:-training_data/onemind_*.npz} \
  --out runs/overnight --ch "${CH:-96}" --blocks "${BLOCKS:-10}" --epochs "${EPOCHS:-10}" --value-weight 0.25 \
  --pause-file runs/PAUSE ${EXTRA:-} >> runs/overnight.log 2>&1 &
echo $! > runs/overnight.pid
# Keep the Mac awake until the training ends.
if command -v caffeinate >/dev/null; then nohup caffeinate -i -w "$(cat runs/overnight.pid)" >/dev/null 2>&1 & fi
echo "Training started."
