#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
mkdir -p runs; touch runs/PAUSE
running() { [ -f runs/overnight.pid ] && ps -p "$(cat runs/overnight.pid)" -o command= 2>/dev/null | grep -q train_onemind; }
for i in $(seq 60); do
  running || { echo "Paused. (No training was running.)"; exit 0; }
  [ "$(grep -E '^(PAUSED|RESUMED|step|==)' runs/overnight.log | tail -1 | cut -c1-6)" = PAUSED ] && { echo "Paused and saved. The GPU is free. You can close this window."; exit 0; }
  sleep 1
done
echo "The training has not paused yet. Look again in a minute: tail runs/overnight.log"
