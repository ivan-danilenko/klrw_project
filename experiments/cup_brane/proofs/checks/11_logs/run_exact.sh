#!/bin/bash
cd /Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks
while read t n r w; do
  timeout 1500 sage -python 11_transport.py exact $t $n $r $w 2>&1 | grep -E "RESULT|rror" | sed "s/^/$t$n red $r $w: /" >> 11_logs/transport_exact_new.log
done < 11_data/list_newcyclic.txt
