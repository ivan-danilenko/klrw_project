#!/bin/sh
# 31 -- P31.8: local rigidity of the diagonal relations in the triple-colour cases; one job at a time.
cd "$(dirname "$0")"
for c in A5_w3 D5_w5; do
  python3 22_watch.py --mem-gb 8 --timeout 7200 --log 31_logs/diagflip_$c.log -- sage -python 31_diagflip.py $c > /dev/null
done
echo done
