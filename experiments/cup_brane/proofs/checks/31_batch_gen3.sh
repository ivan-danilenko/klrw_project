#!/bin/sh
# 31 -- exact degree-3 generation (KLRW products of all 3-paths) for D_5 w1 and sl_6 w2; one job at a time.
cd "$(dirname "$0")"
for c in D5_w1 A5_w2; do
  python3 22_watch.py --mem-gb 8 --timeout 7200 --log 31_logs/gen3_$c.log -- sage -python 31_gen3.py $c > /dev/null
done
echo done
