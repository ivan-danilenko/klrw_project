#!/bin/sh
# 31 -- differential statistics and visibility of R (P31.2 test cases); one job at a time.
cd "$(dirname "$0")"
for c in D5_w1 A5_w2 A5_w3 D5_w5; do
  python3 22_watch.py --mem-gb 8 --timeout 7200 --log 31_logs/dstats_$c.log -- sage -python 31_dstats.py $c > /dev/null
done
echo done
