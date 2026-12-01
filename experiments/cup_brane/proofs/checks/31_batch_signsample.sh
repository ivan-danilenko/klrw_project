#!/bin/sh
# 31 -- P31.5: linearity of the admissible sign sets on 2000 random pairs, sl_6 w3 and D_5 w5; one job at a time.
cd "$(dirname "$0")"
for c in A5_w3 D5_w5; do
  python3 22_watch.py --mem-gb 8 --timeout 7200 --log 31_logs/signsample_$c.log -- sage -python 31_signsolve.py $c --maxbits 10 --sample 2000 > /dev/null
done
echo done
