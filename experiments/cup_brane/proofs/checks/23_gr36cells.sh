#!/bin/bash
# 23, round 6: the components of Lambda in T^*Gr(3,6), cell by cell (repelling Schubert cell of every fixed point except
# 456, whose cell is the whole chart, done in round 3: 23_data/gr36_all_456.json).  One job at a time, under the watchdog.
# Usage: bash 23_gr36cells.sh S1 S2 ...   (e.g. 123 124 125)
cd "$(dirname "$0")"
for S in "$@"; do
  extra=""
  if [ ${#S} -eq 3 ]; then
    d=$(( ${S:0:1} + ${S:1:1} + ${S:2:1} - 6 ))
    if [ $d -ge 8 ]; then extra="--minors-from 8"; fi
  fi
  python3 22_watch.py --mem-gb 6 --timeout 3600 --log 23_logs/gr36cell_$S.log -- \
    sage -python 23_gtstrat2.py A 3 6 $S --cell --char 32003 --split --workers 4 $extra \
    --jsonl 23_data/cells/A_3_6_$S.jsonl --json 23_data/cells/A_3_6_$S.json
done
