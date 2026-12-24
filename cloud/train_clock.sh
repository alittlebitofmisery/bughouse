#!/bin/bash
# Big clock-aware one-mind net on a rented NVIDIA GPU. Everything it needs is in the repo.
# Saves every 5 minutes and after each pass; run it again to carry on. Exits with an error if training fails.
set -eo pipefail
cd "$(dirname "$0")/.."
python3 -c "import torch, numpy" 2>/dev/null || python3 -m pip install -q numpy torch
python3 -c "import torch, sys; ok = torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0) if ok else 'none found'); sys.exit(not ok)"
mkdir -p runs
python3 train/train_onemind.py --gpu-only --out runs/clock --ch 96 --blocks 10 --epochs "${EPOCHS:-8}" ${EXTRA:-} \
  --lr 1e-3 --value-weight 0.25 --init checkpoints/clock_init.pt --data training_data/onemind_*.npz 2>&1 | tee -a runs/clock.log
[ -f runs/clock/net.pt ] || { echo "Training stopped early. Run this script again to carry on."; exit 1; }
tar czf onemind_clock.tar.gz -C runs clock/net.pt clock/log.jsonl $(cd runs && ls clock/net_ep*.pt) clock.log
echo "FINISHED: $(pwd)/onemind_clock.tar.gz"
