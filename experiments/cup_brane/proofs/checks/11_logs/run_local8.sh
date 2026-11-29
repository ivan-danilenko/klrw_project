#!/bin/bash
cd /Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks
while read f; do
  timeout 900 sage -python 11_local.py $f plus | grep -E "RESULT|NOT DIV|differs" > 11_logs/tmp_local8_$$.txt
  echo "== $f" >> 11_logs/local8_Hplus.log; cat 11_logs/tmp_local8_$$.txt >> 11_logs/local8_Hplus.log
done < 11_data/list_len8_local.txt
rm -f 11_logs/tmp_local8_$$.txt
