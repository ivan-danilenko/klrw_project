#!/bin/bash
# 15 -- test campaign of the corrected generator (15_gen.py, flags mu1) on all cases; one log per case
cd "$(dirname "$0")"
run() { tag=$1; shift; timeout ${T:-7200} python3 15_gen.py "$@" --flags mu1 > 15_logs/campaign_$tag.log 2>&1; }
run A3_w2 A 3 2
run A4_w2 A 4 2 --compare
run D4_w1 D 4 1
run D4_w3 D 4 3
run D5_w1 D 5 1 --compare
run A5_w2 A 5 2 --compare
run D5_w5 D 5 5 --sample 128
run D6_w1 D 6 1 --sample 128
run A6_w2 A 6 2 --sample 96
run A5_w3 A 5 3 --sample 96
run E6_w1 E 6 1 --sample 48 --steps 0,1,2,3,4,5,6,7,8,9,10,11
