#!/bin/sh
# 37 -- finding cases (sl_4 w2, D_4 w1, sl_5 w2): fast-path validation and the rule at every pair.
# Run from experiments/cup_brane.
for c in A3_w2 D4_w1 A4_w2; do
  caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 3 --timeout 3600 --log proofs/checks/37_logs/fastcheck_$c.log -- sage -python proofs/checks/37_fastcheck.py $c
  caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 3 --timeout 3600 --log proofs/checks/37_logs/rule_$c.log -- sage -python proofs/checks/37_rule.py $c --slowcheck 4
done
for c in A3_w2 D4_w1 A4_w2; do
  caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 3 --timeout 3600 --log proofs/checks/37_logs/struct_$c.log -- sage -python proofs/checks/37_struct.py $c --show 3
done
