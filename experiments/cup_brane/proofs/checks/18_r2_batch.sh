#!/bin/bash
# 18 round 2 -- Z = e h (18_zeh.py) and omega / X_m (18_omega.py) on new words, one at a time
cd "$(dirname "$0")"
L1=18_logs/zeh.log; L2=18_logs/omega.log
echo "# 18_zeh.py: Z = F H^Y_div + H^X_div F vs e h (16's Rule D / X' as H_div, 11's h)" > $L1
echo "# 18_omega.py: h A + B h for A, B = Koszul Y_j (both signs) and X_m = x_m + s h chain map" > $L2
for w in "D 4 3 32412" "D 4 3 32142" "D 4 3 324123" "D 4 3 321423" "A 6 2 2132" "A 6 2 213243" "A 6 5 5645" "A 6 5 564534" "A 6 5 5645324" "D 6 1 1234654" "D 6 1 12346543"; do
  timeout 1200 sage -python 18_zeh.py $w >> $L1 2>&1 || echo "  $w: timeout/error" >> $L1
  timeout 1200 sage -python 18_omega.py $w >> $L2 2>&1 || echo "  $w: timeout/error" >> $L2
done
echo "# done" >> $L1; echo "# done" >> $L2
