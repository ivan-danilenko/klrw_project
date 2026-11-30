#!/bin/bash
# 28: extend the sl_5 omega_2 support-state window by the slices j = -3, -2 (minimal and brane)
cd "$(dirname "$0")"
until grep -q ROUND5_DONE 28_logs/batch_round5.out; do sleep 10; done
OUT=28_data/ext_D4_A4_wide.jsonl
python3 22_watch.py --mem-gb 4 --timeout 7200 --log 28_logs/extw_A4_w2_supp_minres_j-3-2.log -- sage -python 28_hom.py 26_data/kosz26_A4_w2.json proj "W2 2 1 3 2 4 3 W3" --jmin -3 --jmax -2 --json $OUT
python3 22_watch.py --mem-gb 4 --timeout 7200 --log 28_logs/extw_A4_w2_supp_brane_j-3-2.log -- sage -python 28_hom.py 22_data/brane_A4_w2_canon.json.gz --brane proj "W2 2 1 3 2 4 3 W3" --jmin -3 --jmax -2 --json $OUT
echo ROUND6_DONE
