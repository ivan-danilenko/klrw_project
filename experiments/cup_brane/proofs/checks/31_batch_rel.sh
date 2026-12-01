#!/bin/sh
# 31 -- Stage 1 relation analysis for every case with product data; one job at a time.
cd "$(dirname "$0")"
for c in A3_w2 A4_w2 D4_w1 D5_w1 A5_w2 A5_w3 D5_w5; do
  python3 22_watch.py --mem-gb 8 --timeout 7200 --log 31_logs/rel_$c.log -- sage -python 31_rel.py $c > /dev/null
done
echo done
