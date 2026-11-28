#!/bin/bash
cd /Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks
for rw in "1 1122112" "1 1221322" "1 1322132" "2 2112211" "2 2132213" "2 2211221" "2 2213221"; do
  set -- $rw
  sage -python 11_step.py A 3 $1 $2 rmin=3 l1 > 11_logs/step_A3_W$1_$2_r3.log 2>&1
done
sage -python 11_step.py A 3 1 1221122 rmin=2 l1 > 11_logs/step_A3_W1_1221122_r2.log 2>&1
