#!/bin/bash
# Self-play on a rented NVIDIA GPU: play, train, test, save, repeat. HOURS sets how long (default 3).
# Run it again to carry on. "touch runs/selfplay/stop" stops it with everything saved.
set -eo pipefail
cd "$(dirname "$0")/.."
bash cloud/setup.sh
python3 -c "import torch, sys; ok = torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0) if ok else 'none found'); sys.exit(not ok)"
mkdir -p runs
python3 train/selfplay_loop.py --out runs/selfplay --init "${INIT:-models/onemind_clock.pt}" --engine engine/src/stockfish --hours "${HOURS:-3}" \
  --old training_data/onemind_*.npz ${EXTRA:-} 2>&1 | tee -a runs/selfplay.log
tar czf onemind_selfplay.tar.gz -C runs selfplay.log selfplay/log.jsonl selfplay/ckpt.pt $(cd runs && ls selfplay/*.pt | grep -v ckpt)
echo "FINISHED: $(pwd)/onemind_selfplay.tar.gz"
