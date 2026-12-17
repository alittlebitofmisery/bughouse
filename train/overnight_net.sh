#!/usr/bin/env bash
# Overnight: deeper self-play data, retrain the value net, test it.
#   train/overnight_net.sh ENGINE OUTDIR [GEN_HOURS] [NODES]
# Data goes to OUTDIR/data in chunks of 100 games, so a stop loses at most one chunk.
set -u
ENGINE=$1; OUT=$2; HOURS=${3:-6}; NODES=${4:-200000}
cd "$(dirname "$0")/.."
mkdir -p "$OUT/data" "$OUT/chunks"
end=$(( $(date +%s) + $(python3 -c "print(int($HOURS*3600))") ))
seed=200000
while [ "$(date +%s)" -lt "$end" ]; do
  if [ ! -f "$OUT/chunks/$seed.json" ]; then
    BH_ALL_BASELINE=1 BH_RANDOM_PLIES=4 BH_LOG_DIR="$OUT/data" BH_UNIFORM_MS=1000 BH_THINK_NODES=$NODES \
      python3 sim/match.py --engine "$ENGINE" --games 100 --seed $seed --out "$OUT/chunks/$seed.json" > /dev/null 2>&1
    echo "$(date -u +%H:%M) chunk $seed done, $(ls "$OUT/data" | wc -l) game files" >> "$OUT/progress.log"
  fi
  seed=$((seed + 100))
done
python3 train/train_value.py --data "$OUT/data" --out models/value_deep.npz --epochs 15 > "$OUT/train_log.txt" 2>&1
echo "$(date -u +%H:%M) trained" >> "$OUT/progress.log"
for s in 2000 3000; do
  BH_UNIFORM_MS=1000 BH_PLANNER='{"brain": true, "brain_cfg": {"version": 2, "judge": "net", "net_path": "models/value_deep.npz"}}' \
    python3 sim/match.py --engine "$ENGINE" --games 80 --seed $s --out "$OUT/net_deep_seed$s.json" > /dev/null 2>&1
  echo "$(date -u +%H:%M) match seed $s done" >> "$OUT/progress.log"
done
echo "$(date -u +%H:%M) ALL DONE" >> "$OUT/progress.log"
