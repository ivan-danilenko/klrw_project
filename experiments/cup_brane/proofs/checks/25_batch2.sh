#!/bin/bash
# 25 Part 1, batch 2 (after batch 1): larger branes at cup states (dual only, then original), envelope chain checks,
# the D_4 lemma check.  One job at a time, watchdog 6 GB.
cd "$(dirname "$0")"
while pgrep -f 25_batch1.sh > /dev/null; do sleep 30; done
run() { tag=$1; shift; L=25_logs/dual_$tag.log; echo "# start $(date '+%Y-%m-%d %H:%M:%S')" > $L;
        python3 22_watch.py --mem-gb 6 --timeout 9000 --log $L -- sage -python 25_dual.py "$@" --tag $tag; }
python3 22_watch.py --mem-gb 4 --timeout 3000 --log 25_logs/envchain_D4_w1_r2.log -- sage -python 25_envchain.py 22_data/brane_D4_w1_r2.json.gz
python3 22_watch.py --mem-gb 4 --timeout 3000 --log 25_logs/envchain_A4_w2_canon_r2.log -- sage -python 25_envchain.py 22_data/brane_A4_w2_canon_r2.json.gz
run D5_w1_cup1_dual 22_data/brane_D5_w1.json.gz --states cup --cupmax 1 --only dual
run A5_w2_cup1_dual 22_data/brane_A5_w2.json.gz --states cup --cupmax 1 --only dual
python3 22_watch.py --mem-gb 4 --timeout 3000 --log 25_logs/indcoind_d4w1_i2.log -- sage -python 25_indcoind.py D 4 "W1 1 2 3 4 2 1 W1" 2 --samples 600 --seed 2
echo "batch2 done $(date)"
