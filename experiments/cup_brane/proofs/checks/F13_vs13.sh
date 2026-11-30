#!/bin/bash
# F13: component-by-component cross-check of F13_rec.py against 13_lib on the forcing words (one job at a time, 4 GB)
cd "$(dirname "$0")"
for w in "1 132213221" "2 213221332" "1 122132231" "2 221322123" "1 122132233" "1 11221122" "2 213221322"; do
  set -- $w
  python3 22_watch.py --mem-gb 4 --timeout 1800 --log F13_logs/vs13_$2.log -- sage -python F13_vs13.py A 3 $1 $2
  grep -E "^RESULT|watchdog: exit|killed" F13_logs/vs13_$2.log >> F13_logs/vs13_summary.log
done
echo DONE >> F13_logs/vs13_summary.log
