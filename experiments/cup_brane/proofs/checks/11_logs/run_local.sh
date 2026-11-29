#!/bin/bash
cd /Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks
for f in A7_W4_15_piece_6-11-12-15_mon E6_W1_14_piece_6-12-13-14_mon E6_W1_14_piece_7-10-11-14_mon E6_W6_14_piece_7-11-13-14_mon E6_W6_14_piece_8-9-10-14_mon E7_W7_15_piece_8-12-14-15_mon E7_W7_15_piece_9-10-11-15_mon D6_W6_6432154326435_piece_6-7-10-11-12-13; do
  sage -python 11_local.py 08_data/$f.json plus print > 11_logs/local_${f}_Hplus.log 2>&1
  sage -python 11_local.py 08_data/$f.json > 11_logs/local_${f}_H.log 2>&1
done
sage -python 11_local.py 08_data/D6_W6_13_piece_7-11-12-13_mon.json > 11_logs/local_D6_13_H.log 2>&1
