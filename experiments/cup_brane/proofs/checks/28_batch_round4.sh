#!/bin/bash
# 28: wider windows for D_4 omega_1 and sl_5 omega_2: Ext(L, A e_u), j in [-16, 0] (minimal and brane), Tor at the support state
cd "$(dirname "$0")"
until grep -q ROUND3_DONE 28_logs/batch_round3.out; do sleep 10; done
OUT=28_data/ext_D4_A4_wide.jsonl
run() {  # tag, args...
  local tag=$1; shift
  python3 22_watch.py --mem-gb 4 --timeout 7200 --log 28_logs/extw_$tag.log -- sage -python 28_hom.py "$@" --json $OUT
}
run D4_w1_supp_minres 26_data/kosz26L_D4_w1.json.gz proj "W1 1 2 3 4 2 1 W1" --jmin -16 --jmax 0
run D4_w1_supp_brane 22_data/brane_D4_w1_stored.json.gz --brane proj "W1 1 2 3 4 2 1 W1" --jmin -16 --jmax 0
run D4_w1_supp2_minres 26_data/kosz26L_D4_w1.json.gz proj "W1 1 2 4 3 2 1 W1" --jmin -16 --jmax -4
run D4_w1_in_minres 26_data/kosz26L_D4_w1.json.gz proj "W1 2 1 3 4 2 1 W1" --jmin -16 --jmax 0
run D4_w1_out_minres 26_data/kosz26L_D4_w1.json.gz proj "1 W1 2 3 4 2 1 W1" --jmin -16 --jmax 0
run D4_w1_supp_seed 26_data/kosz26L_D4_w1.json.gz proj "W1 1 2 3 4 2 1 W1" --jmin -16 --jmax -4 --seed 7
run A4_w2_supp_minres 26_data/kosz26_A4_w2.json proj "W2 2 1 3 2 4 3 W3" --jmin -16 --jmax 0
run A4_w2_supp_brane 22_data/brane_A4_w2_canon.json.gz --brane proj "W2 2 1 3 2 4 3 W3" --jmin -16 --jmax 0
run A4_w2_in_minres 26_data/kosz26_A4_w2.json proj "W2 1 2 3 2 4 3 W3" --jmin -16 --jmax 0
run A4_w2_out_minres 26_data/kosz26_A4_w2.json proj "2 W2 1 3 2 4 3 W3" --jmin -16 --jmax 0
run D4_w1_tor_minres 26_data/kosz26L_D4_w1.json.gz tor "W1 1 2 3 4 2 1 W1" --jmin -4 --jmax 14
run A4_w2_tor_minres 26_data/kosz26_A4_w2.json tor "W2 2 1 3 2 4 3 W3" --jmin -4 --jmax 14
echo ROUND4_DONE
