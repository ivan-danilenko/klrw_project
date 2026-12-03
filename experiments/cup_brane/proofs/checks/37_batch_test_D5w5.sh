#!/bin/sh
# 37 -- resume of 37_batch_test.sh after the coordinator's restart at about 13:15: only the D_5 w5 part was cut
# (log kept as 37_logs/rule_D5_w5_cut_by_restart.log).  Run from experiments/cup_brane.
PRED=proofs/checks/37_data/pred_P37_1.txt
c=D5_w5
caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 4 --timeout 21600 --log proofs/checks/37_logs/rule_$c.log -- sage -python proofs/checks/37_rule.py $c --pred $PRED
caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 4 --timeout 10800 --log proofs/checks/37_logs/struct_$c.log -- sage -python proofs/checks/37_struct.py $c --pred $PRED --show 3
