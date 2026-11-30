#!/bin/bash
# 25 Part 1, batch 1: negative controls and single envelopes on sl_4 w2; sampled tests on D_4 w1, D_4 w3, sl_5 w2.
# One job at a time, each under the watchdog (6 GB).  Predictions (P1)-(P4) recorded in 25_selfduality.md at 03:10.
cd "$(dirname "$0")"
run() { tag=$1; shift; L=25_logs/dual_$tag.log; echo "# start $(date '+%Y-%m-%d %H:%M:%S')" > $L;
        python3 22_watch.py --mem-gb 6 --timeout 7000 --log $L -- sage -python 25_dual.py "$@" --tag $tag; }
run A3_w2_drop5_one 22_data/brane_A3_w2.json.gz --states all --sub drop:5
run A3_w2_upto3_one 22_data/brane_A3_w2.json.gz --states all --sub upto:3
for k in 0 1 2 3 4 5; do run A3_w2_env${k}_one 22_data/brane_A3_w2.json.gz --states all --sub env:$k; done
run D4_w1_r2_s12b6_one 22_data/brane_D4_w1_r2.json.gz --states 12 --between 6 --seed 1
run D4_w3_r2_s12b6_one 22_data/brane_D4_w3_r2.json.gz --states 12 --between 6 --seed 2
run A4_w2_canon_r2_s12b6_one 22_data/brane_A4_w2_canon_r2.json.gz --states 12 --between 6 --seed 3
run D4_w1_r2_cup_rand2 22_data/brane_D4_w1_r2.json.gz --states cup --params rand:2
run A4_w2_canon_r2_cup_rand3 22_data/brane_A4_w2_canon_r2.json.gz --states cup --params rand:3
echo "batch1 done $(date)"
