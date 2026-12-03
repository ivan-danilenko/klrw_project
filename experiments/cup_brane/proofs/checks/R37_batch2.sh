#!/bin/sh
# R37 -- second batch (one job at a time).  Run from experiments/cup_brane.  Restartable: rule runs skip finished pairs.
W="caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 4"
$W --timeout 7200 --log proofs/checks/R37_logs/compl_A5_w3_400.log -- sage -python proofs/checks/R37_compl.py A5_w3 400 --seed 3733
for c in D5_w1 A5_w2 A5_w3 D5_w5; do
  $W --timeout 7200 --log proofs/checks/R37_logs/klrw_${c}_40.log -- sage -python proofs/checks/R37_klrw.py $c 40
done
$W --timeout 21600 --log proofs/checks/R37_logs/rule_D5_w1_all.log -- sage -python proofs/checks/R37_rule.py D5_w1 --tag D5_w1_all
$W --timeout 21600 --log proofs/checks/R37_logs/rule_A5_w2_all.log -- sage -python proofs/checks/R37_rule.py A5_w2 --tag A5_w2_all
$W --timeout 43200 --log proofs/checks/R37_logs/rule_A5_w3_all.log -- sage -python proofs/checks/R37_rule.py A5_w3 --tag A5_w3_all
$W --timeout 64800 --log proofs/checks/R37_logs/rule_D5_w5_all.log -- sage -python proofs/checks/R37_rule.py D5_w5 --tag D5_w5_all
