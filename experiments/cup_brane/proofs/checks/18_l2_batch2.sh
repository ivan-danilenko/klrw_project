#!/bin/bash
# 18 -- L2 existence tests, second batch: the sl_7 omega_2 RIGHT stack words with their red colour k_R = 5
cd "$(dirname "$0")"
LOG=18_logs/l2_exist.log
echo "# second batch: right stack words of sl_7 omega_2 with red k_R = 5 (the red-2 lines above for 5645, 56435, 564325, 564534, 5643215 used a wrong red colour and are void)" >> $LOG
for w in "A 6 2 5" "A 6 5 5645" "A 6 5 56435" "A 6 5 564325" "A 6 5 564534" "A 6 5 5643215" "A 6 5 5645324"; do
  [ "$w" = "A 6 2 5" ] && continue
  timeout 1200 sage -python 18_l2check.py $w both >> $LOG 2>&1 || echo "  $w: timeout/error" >> $LOG
done
echo "# done2" >> $LOG
