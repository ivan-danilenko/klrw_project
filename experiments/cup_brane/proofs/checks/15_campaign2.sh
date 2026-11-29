#!/bin/bash
# 15 -- regression of rule M' (flag mu2) on every case with N data (comparison term by term) and on samples
cd "$(dirname "$0")"
run() { tag=$1; shift; timeout ${T:-7200} python3 15_gen.py "$@" --flags mu2 > 15_logs/campaign2_$tag.log 2>&1; }
run A4_w2 A 4 2 --compare
run A5_w2 A 5 2 --compare
run D5_w1 D 5 1 --compare
run A5_w3 A 5 3 --steps 2 --compare
run D5_w5 D 5 5 --steps 2,3,16,17 --compare
run A6_w2 A 6 2 --steps 2,3,24,28 --compare
run D5_w5s D 5 5 --sample 96
