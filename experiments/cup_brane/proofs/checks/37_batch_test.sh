#!/bin/sh
# 37 -- the decisive runs of P37.1 / P37.2 on the test cases (one job at a time).  Run from experiments/cup_brane.
# Each log starts with the SHA-256 and the contents of the prediction file.
PRED=proofs/checks/37_data/pred_P37_1.txt
for c in D5_w1 A5_w2 A5_w3 D5_w5; do
  caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 4 --timeout 21600 --log proofs/checks/37_logs/rule_$c.log -- sage -python proofs/checks/37_rule.py $c --pred $PRED
  caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 4 --timeout 10800 --log proofs/checks/37_logs/struct_$c.log -- sage -python proofs/checks/37_struct.py $c --pred $PRED --show 3
done
