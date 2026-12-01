#!/bin/sh
# 32: P32.4(a) on the triple-colour cases (stored arrows only; small memory)
cd "$(dirname "$0")"
for c in A5_w3 D5_w5; do
  python3 22_watch.py --mem-gb 3 --timeout 14400 --log 32_logs/phirule_$c.log -- sage -python 32_phirule.py $c --nocycle
done
