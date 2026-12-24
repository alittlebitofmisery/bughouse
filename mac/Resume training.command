#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
rm -f runs/PAUSE
./mac/overnight.sh          # starts it again if the Mac was restarted; otherwise it just carries on
sleep 4; tail -2 runs/overnight.log 2>/dev/null
echo "You can close this window."
