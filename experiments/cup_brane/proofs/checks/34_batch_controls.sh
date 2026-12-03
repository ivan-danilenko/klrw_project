#!/bin/sh
# 34: negative controls on sl_6 w3 (P34.3(ii), P34.6(b)), one after the other, under the watchdog, wrapped in
# caffeinate.  From experiments/cup_brane:   sh proofs/checks/34_batch_controls.sh
caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 8 --timeout 5400 --log proofs/checks/34_logs/ctl_A5_w3_wrongD_7_17.log -- sage -python proofs/checks/34_prop.py A5_w3 --bounds --elim-every 100000 --seed-wrong-D 7,17 --stop-on-inconsistency --tag ctl_wrongD_7_17 --pred P34_6
caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 8 --timeout 5400 --log proofs/checks/34_logs/ctl_A5_w3_wrongc3.log -- sage -python proofs/checks/34_prop.py A5_w3 --bounds --elim-every 100000 --seed-wrong-c3 1003,2 --stop-on-inconsistency --tag ctl_wrongc3 --pred P34_3
