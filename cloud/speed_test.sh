#!/bin/bash
# Short self-play speed test on a rented NVIDIA GPU: about 15 minutes. Prints the numbers and exits.
set -eo pipefail
cd "$(dirname "$0")/.."
bash cloud/setup.sh
python3 -c "import torch, sys; ok = torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0) if ok else 'none found'); sys.exit(not ok)"
mkdir -p runs
{
  timeout 300 python3 tests/test_cpp.py
  timeout 400 python3 cloud/bench_selfplay.py
  timeout 900 python3 train/selfplay_loop.py --out runs/speed --init models/onemind_clock.pt --engine engine/src/stockfish \
    --old training_data/onemind_timed1.npz training_data/onemind_timed2.npz --rounds 1 --positions 150000 --test-games 200 --fairy-games 60
} 2>&1 | tee runs/speed.log
echo "FINISHED: runs/speed.log"
