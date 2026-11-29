#!/bin/bash
# 18 -- L3 (dot lemma) existence tests, complete ansatz, one word at a time
cd "$(dirname "$0")"
LOG=18_logs/l3_exist.log
echo "# 18_l3check.py: dot lemma [d',K] = mu c0 on C(w'), complete ansatz; mu = least monomial of the expansion; negctrl mu/v ('prefix pairs' printed = pairs of w' not containing its last slot)" > $LOG
for w in "D 4 3 32412" "D 4 3 32142" "D 4 3 324123" "D 4 3 321423" "A 6 2 2132" "A 6 2 21342" "A 6 2 213452" "A 6 2 213243" \
         "A 6 5 5645" "A 6 5 56435" "A 6 5 564325" "A 6 5 564534" "D 6 1 1234654" "D 6 1 1234564" "A 6 2 2134562" "A 6 5 5643215"; do
  timeout 1200 sage -python 18_l3check.py $w >> $LOG 2>&1 || echo "  $w: timeout/error" >> $LOG
done
echo "# done" >> $LOG
