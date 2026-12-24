#!/bin/bash
# Finishes the paused one-mind run (56% done) on a rented NVIDIA GPU, then packs the results.
# Safe to run again if the machine restarts: it carries on from the last save.
set -e
cd "$(dirname "$0")/.."
python3 -c "import torch, numpy" 2>/dev/null || python3 -m pip install -q numpy torch
python3 -c "import torch, sys; ok = torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0) if ok else 'none found'); sys.exit(not ok)"
mkdir -p runs
[ -d runs/overnight ] || cp -r checkpoints/overnight runs/overnight
D=training_data
python3 train/train_onemind.py --gpu-only --out runs/overnight --ch 96 --blocks 10 --epochs 10 --value-weight 0.25 \
  --data $D/onemind_best1.npz $D/onemind_fsf1.npz $D/onemind_selfplay13.npz $D/onemind_selfplay14.npz 2>&1 | tee -a runs/overnight.log
[ -f runs/overnight/net.pt ] || { echo "Training stopped early. Run this script again to carry on."; exit 1; }
tar czf onemind_finished.tar.gz -C runs overnight/net.pt overnight/log.jsonl $(cd runs && ls overnight/net_ep*.pt) overnight.log
echo; echo "FINISHED. Download $(pwd)/onemind_finished.tar.gz, then stop the machine."
