#!/bin/bash
# R08: reruns of a sample of the authors' scripts behind the main computed claims of 08 and 11
cd "$(dirname "$0")/.."
L=R08_logs
F() { echo "### $*"; timeout 2400 sage -python "$@" 2>&1 | grep -v Warn; }
( F 08_hsolve.py A 3 1 12121122 --residual-only; F 08_hsolve.py A 2 1 112212212 --residual-only;
  F 08_hplus2.py A 3 1 12212122 --residual-only; F 08_hplus2.py A 3 1 12121122 --residual-only ) > $L/rerun_08_hsolve.log &
( F 08_verify.py 08_data/A3_W1_12121122_mon_dotted_R3.json 08_data/A2_W1_112212212_mon_dotted_R3.json 08_data/E6_W1_14_piece_7-10-11-14_mon.json 08_data/A3_W2_2132213_mon_dotted_R3.json ) > $L/rerun_08_verify.log &
( F 11_local.py 08_data/A3_W1_12121122_mon_dotted_R3.json plus; F 11_transport.py local 08_data/E6_W1_14_piece_7-10-11-14_mon.json;
  F 11_transport.py compare A 3 1 12121122; F 11_transport.py compare A 2 1 1221222 ) > $L/rerun_11_local.log &
( F 11_transport.py exact A 2 1 121212112; F 11_transport_text.py A 2 1 1221222; F 11_Hcheck.py A 2 1 122122 1 1221222 ) > $L/rerun_11_exact.log &
( F 11_step.py A 3 2 2132213 rmin=3 l1 ) > $L/rerun_11_step.log &
wait
