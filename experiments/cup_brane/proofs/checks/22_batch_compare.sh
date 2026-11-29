#!/bin/bash
# 22 -- regression of the new whole branes against the stored branes of 15 (same canonical chains and numbering).
cd "$(dirname "$0")"
W="python3 22_watch.py --mem-gb 12"
for c in A5_w2 D5_w1; do
  if [ -f 22_data/brane_$c.json.gz ]; then
    echo "== compare $c $(date)"
    $W --timeout 5400 --log 22_logs/compare_$c.log -- sage -python 22_compare.py 22_data/brane_$c.json.gz 15_data/brane_$c.json
  fi
done
echo "COMPARE DONE $(date)"
