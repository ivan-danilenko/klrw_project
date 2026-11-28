#!/bin/bash
cd /Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks
while read f; do
  b=$(basename $f .json)
  timeout 1200 sage -python 11_transport.py local $f 2>&1 | grep -E "RESULT|NOT DIV|differs|rror" > 11_logs/tmp_tr8.txt
  echo "== $b" >> 11_logs/transport_local8.log; cat 11_logs/tmp_tr8.txt >> 11_logs/transport_local8.log
done < 11_data/list_len8_local.txt
