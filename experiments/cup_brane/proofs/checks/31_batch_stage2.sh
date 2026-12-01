#!/bin/sh
# 31 -- Stage 2: degree-3 quadraticity test (dim A_3 against [q^3]C') for every case, then numerical Koszulity of D_5 w5
# (all columns of C'(-t)^{-1}; 26_numkoszul.py, read-only).  One job at a time.
cd "$(dirname "$0")"
for c in A3_w2 A4_w2 D4_w1 D5_w1 A5_w2 A5_w3 D5_w5; do
  python3 22_watch.py --mem-gb 8 --timeout 7200 --log 31_logs/cubic_$c.log -- sage -python 31_cubic.py $c > /dev/null
done
python3 22_watch.py --mem-gb 8 --timeout 7200 --log 31_logs/numkoszul_D5_w5.log -- python3 26_numkoszul.py D5_w5 > /dev/null
echo done
