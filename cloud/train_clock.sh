#!/bin/bash
# Clock-aware one-mind net on a rented GPU: record real-clock games on the CPU cores, then train on the GPU.
#   GAMES=30000 EPOCHS=6 bash cloud/train_clock.sh
# INIT: weights to start from (96 channels, 10 blocks). Safe to run again: it carries on where it stopped.
set -e
cd "$(dirname "$0")/.."
bash cloud/setup.sh
GAMES=${GAMES:-30000}; EPOCHS=${EPOCHS:-6}; INIT=${INIT:-runs/overnight/net.pt}
[ -f "$INIT" ] || { echo "No starting net at $INIT. Run cloud/finish_run.sh first, or set INIT."; exit 1; }
mkdir -p runs games
if [ ! -f games/timed.npz ]; then
  python3 train/fsf_gen.py --real-clocks --nodes 8000 --engine engine/src/stockfish --out games/timed --seed 20000000 --games "$GAMES"
  python3 train/onemind_data.py --data games/timed --out games/timed.npz
fi
python3 train/train_onemind.py --gpu-only --data games/timed.npz training_data/onemind_*.npz --init "$INIT" \
  --out runs/clock --ch 96 --blocks 10 --epochs "$EPOCHS" --lr 1e-3 --value-weight 0.25 2>&1 | tee -a runs/clock.log
tar czf onemind_clock.tar.gz -C runs clock/net.pt clock/log.jsonl clock.log
echo "FINISHED. Download $(pwd)/onemind_clock.tar.gz, then terminate the machine."
