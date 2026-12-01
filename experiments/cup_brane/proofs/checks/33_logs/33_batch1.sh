#!/bin/sh
# 33 batch 1: sweeps (each light; run sequentially under the watchdog, one at a time)
cd "$(dirname "$0")/.."
for args in "A 5 all 3" "A 6 all 3" "D 4 all 3" "D 5 all 3" "D 6 all 3" "E 6 all 2" "D 7 all 2" "A 7 all 2"; do
  set -- $args
  python3 22_watch.py --mem-gb 4 --timeout 7200 --log 33_logs/sweep_$1$2_$3_m$4.log -- python3 33_sweep.py $1 $2 $3 $4
done
python3 22_watch.py --mem-gb 6 --timeout 14400 --log 33_logs/sweep_E7_sample_m2.log -- python3 33_sweep.py E 7 sample 2 200
echo BATCH1 DONE
