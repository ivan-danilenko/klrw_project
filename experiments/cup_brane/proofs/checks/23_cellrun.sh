#!/bin/bash
# 23, round 7: run the cell decomposition (23_gtstrat2.py --cell) for a list of cells, one job at a time, under the watchdog.
# Usage: bash 23_cellrun.sh "Dspin 5" Dspin_5 "EXTRA OPTIONS" CELL1 CELL2 ...
#   e.g. bash 23_cellrun.sh "Dspin 5" Dspin_5 "" +++++ +++--
# data 23_data/cells/<TAG>_<CELL>.json(l), logs 23_logs/cell_<TAG>_<CELL>.log
cd "$(dirname "$0")"
CASE="$1"; TAG="$2"; EXTRA="$3"; shift 3
for S in "$@"; do
  python3 22_watch.py --mem-gb 8 --timeout ${CELL_TIMEOUT:-1800} --log 23_logs/cell_${TAG}_$S.log -- \
    sage -python 23_gtstrat2.py $CASE $S --cell --char 32003 --split --workers ${CELL_WORKERS:-4} $EXTRA \
    --jsonl 23_data/cells/${TAG}_$S.jsonl --json 23_data/cells/${TAG}_$S.json
done
