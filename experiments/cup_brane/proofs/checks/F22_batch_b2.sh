#!/bin/bash
# F22 Part B, second form of the batch (two independent streams; every job of stream "small" and "big2" stays below
# 1 GB, the sl_6 omega_3 jobs of "w3" run alone).  A run whose log already shows a complete result is skipped.
#   bash F22_batch_b2.sh small | big2 | w3 | rand
cd "$(dirname "$0")"
W="python3 22_watch.py --mem-gb 8"
done_ok() { [ -f "$1" ] && grep -q "== module complex" "$1" && { ! grep -q -- "--negctrl" "$1" || grep -q "== negative control" "$1"; }; }
mc() {  # log timeout args...
  local log=$1 to=$2; shift 2
  done_ok F22_logs/$log && { echo "skip $log"; return; }
  $W --timeout $to --log F22_logs/$log -- sage -python F22_modcx.py "$@"
}
case "$1" in
small)
  for t in A4_w2_dump D4_w1_stored D4_w1_stored_formal_min D4_w1_r2lead D4_w3_stored D4_w1_r2 D4_w3_r2 A4_w2_canon_r2 A4_w2_dump_r2; do
    mc modcx_${t}_one.log 7200 22_data/brane_$t.json.gz --spec one --negctrl
  done ;;
big2)
  mc modcx_D5_w1_one.log 14400 22_data/brane_D5_w1.json.gz --spec one --negctrl
  mc modcx_A5_w2_one.log 21600 22_data/brane_A5_w2.json.gz --spec one --negctrl ;;
w3)
  mc modcx_A5_w3_one_supp.log 14400 22_data/brane_A5_w3.json.gz --spec one --support F22_data/h3_A5_w3_one.json --negctrl
  mc modcx_A5_w3_one_offsupp_sample.log 14400 22_data/brane_A5_w3.json.gz --spec one --classes 60 --seed 3
  mc modcx_A5_w3_rand_supp.log 14400 22_data/brane_A5_w3.json.gz --spec rand --seed 1 --support F22_data/h3_A5_w3_rand.json ;;
rand)
  for t in A3_w2_r2 D4_w1_r2 D4_w3_r2 A4_w2_canon_r2 A4_w2_dump_r2; do
    mc modcx_${t}_rand.log 7200 22_data/brane_$t.json.gz --spec rand --seed 1
  done
  for t in D5_w1 A5_w2; do
    mc modcx_${t}_rand_supp.log 14400 22_data/brane_$t.json.gz --spec rand --seed 1 --support F22_data/h3_${t}_rand.json
  done ;;
esac
echo "F22 BATCH B2 ($1) DONE"
