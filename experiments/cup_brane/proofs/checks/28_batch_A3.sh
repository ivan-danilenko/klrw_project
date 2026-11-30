#!/bin/bash
# 28: sl_4 omega_2 -- Ext(L, A e_u) and Tor(e_u A, L) from the minimal resolution (26) and the brane (22), j-window [-12, 6] / [-6, 8]
cd "$(dirname "$0")"
OUT=28_data/ext_A3_w2.jsonl
for u in "W2 2 1 3 2 W2" "W2 2 3 1 2 W2" "W2 2 2 1 3 W2" "W2 1 2 3 2 W2" "2 W2 1 3 2 W2" "W2 2 1 3 W2 2"; do
  sage -python 28_hom.py 26_data/kosz26_A3_w2.json proj "$u" --jmin -12 --jmax 6 --json $OUT
  sage -python 28_hom.py 22_data/brane_A3_w2.json.gz --brane proj "$u" --jmin -12 --jmax 6 --json $OUT
done
for u in "W2 2 1 3 2 W2" "W2 2 2 1 3 W2"; do
  sage -python 28_hom.py 26_data/kosz26_A3_w2.json proj "$u" --jmin -12 --jmax 2 --seed 7 --json $OUT
  sage -python 28_hom.py 23_data/closed_A3_w2.json proj "$u" --jmin -12 --jmax 2 --json $OUT
done
for u in "W2 2 1 3 2 W2" "W2 2 3 1 2 W2" "W2 2 2 1 3 W2" "2 W2 1 3 2 W2"; do
  sage -python 28_hom.py 26_data/kosz26_A3_w2.json tor "$u" --jmin -6 --jmax 8 --json $OUT
done
