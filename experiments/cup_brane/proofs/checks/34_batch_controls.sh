#!/bin/sh
# 34: negative controls (P34.3) on sl_6 w3, one after the other under the watchdog.  From experiments/cup_brane:
#   sh proofs/checks/34_batch_controls.sh
W="python3 proofs/checks/22_watch.py --mem-gb 8 --timeout 7200"
P="sage -python proofs/checks/34_prop.py A5_w3 --bounds --elim-every 100000 --pred P34_3"
$W --log proofs/checks/34_logs/ctl_A5_w3_wrongD.log -- $P --seed-wrong-D 2 --stop-on-inconsistency --tag ctl_wrongD
$W --log proofs/checks/34_logs/ctl_A5_w3_wrongc3.log -- $P --seed-wrong-c3 1003,2 --stop-on-inconsistency --tag ctl_wrongc3
$W --log proofs/checks/34_logs/ctl_A5_w3_norule.log -- $P --no-rule --tag ctl_norule
$W --log proofs/checks/34_logs/flip_A5_w3.log -- python3 proofs/checks/34_flip.py A5_w3 --tag bb --nbits 300 --ntypes 200
