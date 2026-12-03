#!/bin/sh
# R37 -- third batch (one job at a time): larger element-level samples, then the D_5 w5 rule run at ALL whole pairs with b >= 2 (restartable).
# Run from experiments/cup_brane.
W="caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 4"
$W --timeout 3600 --log proofs/checks/R37_logs/klrw_A3_w2_400_params.log -- sage -python proofs/checks/R37_klrw.py A3_w2 400 --params --seed 3791
$W --timeout 3600 --log proofs/checks/R37_logs/klrw_D4_w1_400_params.log -- sage -python proofs/checks/R37_klrw.py D4_w1 400 --params --seed 3791
for c in D5_w1 A5_w2 A5_w3 D5_w5; do
  $W --timeout 7200 --log proofs/checks/R37_logs/klrw_${c}_300.log -- sage -python proofs/checks/R37_klrw.py $c 300 --seed 3791
done
$W --timeout 7200 --log proofs/checks/R37_logs/rule_A4_w2_params.log -- sage -python proofs/checks/R37_rule.py A4_w2 --params
$W --timeout 7200 --log proofs/checks/R37_logs/rule_D5_w1_params_s1000.log -- sage -python proofs/checks/R37_rule.py D5_w1 --params --sample 1000 --seed 3702 --tag D5_w1_params_s1000
$W --timeout 21600 --log proofs/checks/R37_logs/rule_D5_w5_b2.log -- sage -python proofs/checks/R37_rule.py D5_w5 --bmin 2 --tag D5_w5_b2
