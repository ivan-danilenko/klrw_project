#!/bin/bash
# 23, round 7: run 23_cells7.py for a list of cells, one job at a time, under the watchdog (8 GB).
# Usage: bash 23_cellrun7.sh "Dq 6" Dq_6 "EXTRA OPTIONS" CELL1 CELL2 ...
# data 23_data/cells7/<TAG>_<CELL>.json(l), logs 23_logs/c7_<TAG>_<CELL>.log
# env: TASK_TIMEOUT (per stratum, default 600 s), CELL_TIMEOUT (whole cell, default 7200 s), WORKERS (default 4)
cd "$(dirname "$0")"
CASE="$1"; TAG="$2"; EXTRA="$3"; shift 3
for S in "$@"; do
  python3 22_watch.py --mem-gb 8 --timeout ${CELL_TIMEOUT:-7200} --log 23_logs/c7_${TAG}_$S.log -- \
    sage -python 23_cells7.py $CASE $S --cell --char 32003 --split --workers ${WORKERS:-4} \
    --task-timeout ${TASK_TIMEOUT:-600} $EXTRA \
    --jsonl 23_data/cells7/${TAG}_$S.jsonl --json 23_data/cells7/${TAG}_$S.json > /dev/null
  grep -E "components with|KILLED" 23_logs/c7_${TAG}_$S.log | tail -2
done
