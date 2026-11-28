#!/bin/bash
cd /Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks
for f in A3_W2_2112211_dotted_R3 A3_W2_2132213_dotted_R3 A3_W2_2211221_dotted_R3 A3_W2_2213221_dotted_R3 D6_W6_6432154326435_piece_6-7-10-11-12-13; do
  timeout 1800 sage -python 11_transport.py local 08_data/$f.json 2>&1 | grep -E "RESULT|NOT DIV|differs|rror" > 11_logs/tmp_tr7.txt
  echo "== $f" >> 11_logs/transport_local.log; cat 11_logs/tmp_tr7.txt >> 11_logs/transport_local.log
done
