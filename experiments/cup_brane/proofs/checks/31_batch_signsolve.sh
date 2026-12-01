#!/bin/sh
# 31 -- P31.4 test: are the off-diagonal signs determined by the degree-3 numbers?  D_4 w1, then sl_5 w2.
cd "$(dirname "$0")"
for c in D4_w1 A4_w2; do
  python3 22_watch.py --mem-gb 4 --timeout 10800 --log 31_logs/signsolve_$c.log -- sage -python 31_signsolve.py $c --maxbits 10 --capsched 12,12,14,14,16,16,16,16 --rounds 12 > /dev/null
done
echo done
