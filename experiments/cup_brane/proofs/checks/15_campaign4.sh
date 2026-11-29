#!/bin/bash
# 15 -- final test campaign of rules A + M3 (flag mu3): comparison with N wherever N exists, D^2 = 0 elsewhere
cd "$(dirname "$0")"
run() { tag=$1; shift; timeout ${T:-5000} python3 15_gen.py "$@" --flags mu3 > 15_logs/campaign4_$tag.log 2>&1; }
case "$1" in
 a) run D5_w5 D 5 5 --steps 2,3,16,17 --compare; run D5_w1 D 5 1 --compare; run D5_w5s D 5 5 --sample 96 ;;
 b) run A6_w2 A 6 2 --steps 0,2,3 --compare; run A5_w2 A 5 2 --compare ;;
 c) run A3_w2 A 3 2; run A4_w2 A 4 2 --compare; run D4_w1 D 4 1; run D4_w3 D 4 3; run A5_w3 A 5 3 --steps 2 --compare; run D6_w1 D 6 1 --sample 96; run A6_w2s A 6 2 --sample 64; run A5_w3s A 5 3 --sample 64 ;;
esac
