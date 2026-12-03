#!/bin/sh
# R37 -- the referee's recomputation of 37's rule at whole pairs (one job at a time).  Run from experiments/cup_brane.
W="caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 4"
$W --timeout 3600 --log proofs/checks/R37_logs/rule_A3_w2_p1.log -- sage -python proofs/checks/R37_rule.py A3_w2
$W --timeout 7200 --log proofs/checks/R37_logs/rule_A3_w2_params.log -- sage -python proofs/checks/R37_rule.py A3_w2 --params
$W --timeout 7200 --log proofs/checks/R37_logs/rule_D4_w1_p1.log -- sage -python proofs/checks/R37_rule.py D4_w1
$W --timeout 7200 --log proofs/checks/R37_logs/rule_A4_w2_p1.log -- sage -python proofs/checks/R37_rule.py A4_w2
$W --timeout 21600 --log proofs/checks/R37_logs/rule_D4_w1_params.log -- sage -python proofs/checks/R37_rule.py D4_w1 --params
$W --timeout 21600 --log proofs/checks/R37_logs/rule_D5_w1_s2000.log -- sage -python proofs/checks/R37_rule.py D5_w1 --sample 2000 --seed 3701 --tag D5_w1_s2000
$W --timeout 21600 --log proofs/checks/R37_logs/rule_A5_w3_s2000.log -- sage -python proofs/checks/R37_rule.py A5_w3 --sample 2000 --seed 3703 --allF --tag A5_w3_s2000
$W --timeout 28800 --log proofs/checks/R37_logs/rule_D5_w5_s2000.log -- sage -python proofs/checks/R37_rule.py D5_w5 --sample 2000 --seed 3705 --allF --tag D5_w5_s2000
