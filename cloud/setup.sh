#!/bin/bash
# Prepares a rented Linux machine: Python packages, the Fairy-Stockfish engine, and the fast rules library.
set -e
cd "$(dirname "$0")/.."
export PIP_BREAK_SYSTEM_PACKAGES=1        # a rented machine is ours alone
command -v g++ >/dev/null && command -v make >/dev/null || { apt-get update -qq && apt-get install -y -qq g++ make; }
python3 -c "import torch, numpy" 2>/dev/null || python3 -m pip install -q numpy torch
python3 -c "import setuptools, wheel" 2>/dev/null || python3 -m pip install -q setuptools wheel
if [ ! -x engine/src/stockfish ]; then
  [ -d engine ] || git clone -q https://github.com/fairy-stockfish/Fairy-Stockfish.git engine
  git -C engine checkout -q 4779441312a5ddfbee5e340ce46a6b95d23cd421
  make -C engine/src -j12 build ARCH=x86-64-modern > /tmp/engine_build.log 2>&1
fi
if ! python3 -c "import pyffish" 2>/dev/null; then
  rm -rf /tmp/pyffish_src && cp -r engine /tmp/pyffish_src && rm -f /tmp/pyffish_src/src/*.o
  git -C /tmp/pyffish_src apply "$PWD/tools/pyffish-fast.patch"
  python3 -m pip install -q --no-deps /tmp/pyffish_src
fi
python3 - <<'P'
import time, pyffish as sf
f = sf.start_fen("bughouse"); t = time.time()
for _ in range(200): sf.legal_moves("bughouse", f, [])
ms = (time.time() - t) * 5
print(f"rules library: {ms:.3f} ms per call" + ("" if ms < 0.5 else "  (slow version: pip uninstall pyffish and run this again)"))
P
echo "Setup done."
