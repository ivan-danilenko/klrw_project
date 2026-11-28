#!/bin/bash
cd /Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks
for f in E6_W1_14_piece_7-10-11-14_mon E6_W6_14_piece_8-9-10-14_mon E7_W7_15_piece_9-10-11-15_mon A3_W1_12121122_mon_dotted_R3 A3_W1_12212322_mon_dotted_R3 A3_W1_12321322_mon_dotted_R3 A3_W1_12221322_mon_dotted_R3 A3_W1_12212122_mon_dotted_R3 A3_W1_12221122_mon_dotted_R3 E6_W1_14_piece_6-12-13-14_mon E6_W6_14_piece_7-11-13-14_mon E7_W7_15_piece_8-12-14-15_mon A7_W4_15_piece_6-11-12-15_mon D6_W6_13_piece_7-11-12-13_mon A3_W1_1221122_mon_dotted_R3 A3_W1_1122112_mon_dotted_R3 A3_W1_1221322_mon_dotted_R3 A3_W1_1322132_mon_dotted_R3; do
  timeout 1200 sage -python 11_transport.py local 08_data/$f.json 2>&1 | grep -E "RESULT|NOT DIV|differs|Error|error" > 11_logs/tmp_tr.txt
  echo "== $f" >> 11_logs/transport_local.log; cat 11_logs/tmp_tr.txt >> 11_logs/transport_local.log
done
