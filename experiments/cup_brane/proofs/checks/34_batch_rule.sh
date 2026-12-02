#!/bin/sh
# 34: Rule 32.8 at all whole types (products-free; polynomial representation), all seven cases, one after the other.
# Run from experiments/cup_brane:   sh proofs/checks/34_batch_rule.sh
for c in A3_w2 A4_w2 D4_w1 D5_w1 A5_w2 A5_w3 D5_w5; do
  if [ -f proofs/checks/34_data/rule_$c.json.gz ]; then echo "skip $c"; continue; fi
  python3 proofs/checks/22_watch.py --mem-gb 3 --timeout 10800 --log proofs/checks/34_logs/rule_$c.log -- sage -python proofs/checks/34_rule.py $c
done
