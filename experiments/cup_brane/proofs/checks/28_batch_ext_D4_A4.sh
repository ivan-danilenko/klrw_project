#!/bin/bash
# 28: Ext^*(L, A e_u) for D_4 omega_1 and sl_5 omega_2 (2N = 12) from the minimal resolution and the brane; one job at a time
cd "$(dirname "$0")"
OUT=28_data/ext_D4_A4.jsonl
run() {  # tag, args...
  local tag=$1; shift
  python3 22_watch.py --mem-gb 4 --timeout 5400 --log 28_logs/ext_$tag.log -- sage -python 28_hom.py "$@" --json $OUT
}
run D4_w1_supp_minres 26_data/kosz26L_D4_w1.json.gz proj "W1 1 2 3 4 2 1 W1" --jmin -16 --jmax -8
run D4_w1_supp_brane 22_data/brane_D4_w1_stored.json.gz --brane proj "W1 1 2 3 4 2 1 W1" --jmin -16 --jmax -8
run D4_w1_in_minres 26_data/kosz26L_D4_w1.json.gz proj "W1 2 1 3 4 2 1 W1" --jmin -16 --jmax -8
run D4_w1_out_minres 26_data/kosz26L_D4_w1.json.gz proj "1 W1 2 3 4 2 1 W1" --jmin -16 --jmax -8
run A4_w2_supp_minres 26_data/kosz26_A4_w2.json proj "W2 2 1 3 2 4 3 W3" --jmin -16 --jmax -8
run A4_w2_supp_brane 22_data/brane_A4_w2_canon.json.gz --brane proj "W2 2 1 3 2 4 3 W3" --jmin -16 --jmax -8
run A4_w2_in_minres 26_data/kosz26_A4_w2.json proj "W2 1 2 3 2 4 3 W3" --jmin -16 --jmax -8
run A4_w2_out_minres 26_data/kosz26_A4_w2.json proj "2 W2 1 3 2 4 3 W3" --jmin -16 --jmax -8
echo BATCH_DONE
