#!/bin/bash
# 18 -- L2 existence tests (complete ansatz), one word at a time, with a timeout.
cd "$(dirname "$0")"
LOG=18_logs/l2_exist.log
echo "# 18_l2check.py: complete-ansatz existence of H_div (Y side on C_L, X side on C_R); negctrl = RF ~ 2Q" > $LOG
for w in "D 4 3 32412" "D 4 3 32142" "D 4 3 324123" "D 4 3 321423" \
         "A 6 2 2132" "A 6 2 5645" "A 6 2 21342" "A 6 2 56435" "A 6 2 564325" "A 6 2 213452" "A 6 2 564534" "A 6 2 213243" \
         "D 6 1 1234654" "D 6 1 1234564" "A 6 2 5643215" "A 6 2 2134562"; do
  timeout 900 sage -python 18_l2check.py $w both >> $LOG 2>&1 || echo "  $w: timeout/error" >> $LOG
done
echo "# done" >> $LOG
