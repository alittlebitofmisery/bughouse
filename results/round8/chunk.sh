#!/usr/bin/env bash
# chunk.sh NAME SEED CHUNK PLANNER_JSON : 20 games = games 20*CHUNK..+19 of an 80-game match at SEED
NAME=$1; SEED=$2; K=$3; P=$4
OUT=/tmp/f7/chunks/${NAME}_seed${SEED}_c$K.json
[ -f $OUT ] && exit 0
cd /home/user/bughouse
BH_START_LINE="e2e4 e7e5" BH_THINK_NODES=100000 BH_UNIFORM_MS=1000 BH_PLANNER="$P" \
  python3 sim/match.py --engine /tmp/fsfsrc/src/stockfish --games 20 --procs 1 --seed $((SEED + 10*K)) --out $OUT.tmp > /dev/null 2>&1 && mv $OUT.tmp $OUT
