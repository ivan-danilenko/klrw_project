#!/bin/bash
# 25 Part 1, batch 3: rerun of D_5 w1 at one cup state (dual only) with cache clearing inside the fibre loop
# (the batch-2 run was killed at 6 GB, 25_logs/dual_D5_w1_cup1_dual.log).  Waits for batch 2.
cd "$(dirname "$0")"
while pgrep -f 25_batch2.sh > /dev/null; do sleep 30; done
L=25_logs/dual_D5_w1_cup1_dual_rerun.log; echo "# start $(date '+%Y-%m-%d %H:%M:%S'); prediction (P1)" > $L
python3 22_watch.py --mem-gb 6 --timeout 9000 --log $L -- sage -python 25_dual.py 22_data/brane_D5_w1.json.gz --states cup --cupmax 1 --only dual --tag D5_w1_cup1_dual_rerun
echo "batch3 done $(date)"
