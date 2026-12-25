#!/usr/bin/env bash
# Rebuilds the engines for the play page. Needs Emscripten (source emsdk_env.sh first), and torch for the net.
#   bash play/build.sh [net.pt]        # default: models/onemind_selfplay3.pt
# A newer net only needs:  python3 play/export_net.py models/NEW.pt play/net.txt
set -euo pipefail
cd "$(dirname "$0")"
FSF_COMMIT=4779441312a5ddfbee5e340ce46a6b95d23cd421
python3 export_net.py "${1:-../models/onemind_selfplay3.pt}" net.txt
LINK="-sMODULARIZE=1 -sENVIRONMENT=web,worker,node -sALLOW_MEMORY_GROWTH=1 -sASSERTIONS=0 -sINCOMING_MODULE_JS_API=wasmBinary,print,printErr,locateFile -sEXPORTED_RUNTIME_METHODS=ccall,HEAPU8"

em++ -O3 -std=c++17 -msimd128 -ffast-math src/web.cpp -o onemind.js $LINK -sEXPORT_NAME=OneMind -sINITIAL_MEMORY=64MB \
    -sEXPORTED_FUNCTIONS=_web_load,_web_begin,_web_run,_web_result,_bh_legal,_bh_play,_malloc,_free

if [ ! -d build/fsf ]; then
    git clone -q https://github.com/fairy-stockfish/Fairy-Stockfish.git build/fsf
    git -C build/fsf checkout -q $FSF_COMMIT
    git -C build/fsf apply "$PWD/src/fairy-stockfish-web.patch"
fi
mkdir -p build/obj
FLAGS="-O3 -flto -DNDEBUG -std=c++17 -DWEB_BUILD -DNNUE_EMBEDDING_OFF -DIS_64BIT -DUSE_POPCNT -msimd128 -fno-exceptions"
(cd build/fsf/src && ls *.cpp syzygy/*.cpp nnue/*.cpp nnue/features/*.cpp | grep -v -e pyffish -e ffishjs \
    | xargs -P"$(nproc)" -I{} sh -c "em++ $FLAGS -c {} -o ../../obj/\$(basename {}).o")
em++ $FLAGS build/obj/*.o -o fairy.js $LINK -sEXPORT_NAME=FairyStockfish -sINITIAL_MEMORY=96MB -sSTACK_SIZE=4MB -sEXPORTED_FUNCTIONS=_main,_fsf_command
ls -la net.txt onemind.* fairy.*
