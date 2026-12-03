#!/bin/sh
# 37 -- P37.3: the pairs of sl_6 w3 that involve a complement type.  Run from experiments/cup_brane, after the D_5 w5
# runs (one job at a time).
caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 4 --timeout 14400 --log proofs/checks/37_logs/compl_A5_w3.log -- sage -python proofs/checks/37_compl.py A5_w3 --pred proofs/checks/37_data/pred_P37_3.txt
