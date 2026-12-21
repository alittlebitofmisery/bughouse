#!/usr/bin/env bash
# Self-play data: the recommended planner on both teams, 20-game chunks, until /tmp/sp2/stop exists.
# Expects the recommended BH_PLANNER json in /tmp/best.json. Game files go to /tmp/sp2/data.
# gen.sh WORKER : self-play chunks of 20 games until /tmp/sp2/stop exists
W=$1; P=$(cat /tmp/best.json); k=0
cd /home/user/bughouse
while [ ! -f /tmp/sp2/stop ]; do
  seed=$((1900000 + 1000*W + 10*k)); out=/tmp/sp2/chunks/$seed.json
  if [ ! -f $out ]; then
    BH_LOG_DIR=/tmp/sp2/data BH_RANDOM_PLIES=4 BH_THINK_NODES=100000 BH_UNIFORM_MS=1000 BH_PLANNER="$P" BH_OPP_PLANNER="$P" \
      python3 sim/match.py --engine /tmp/fsfsrc/src/stockfish --games 20 --procs 1 --seed $seed --out $out.tmp > /dev/null 2>&1 && mv $out.tmp $out
  fi
  k=$((k+1))
done
