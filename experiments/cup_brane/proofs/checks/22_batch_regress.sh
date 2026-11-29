#!/bin/bash
# 22 -- regression on the five branes of 20: pipeline with the stored chains, then comparison up to gauge.
# One job at a time, each under the watchdog (12 GB, 1 h).
cd "$(dirname "$0")"
W="python3 22_watch.py --mem-gb 12 --timeout 3600"
run() {  # tag type rank node stored
  $W --log 22_logs/regress_$1.log -- sage -python 22_brane.py $2 $3 $4 --chains 15_data/brane_$5.json --tag $1 --negctrl --h0 module
  $W --log 22_logs/regress_$1.log -- sage -python 22_compare.py 22_data/brane_$1.json.gz 15_data/brane_$5.json
  $W --log 22_logs/regress_$1.log -- sage -python 22_load.py 22_data/brane_$1.json.gz --negctrl --klrw
}
run A3_w2_stored A 3 2 A3_w2
run D4_w1_stored D 4 1 D4_w1
run D4_w3_stored D 4 3 D4_w3
run A4_w2_dump A 4 2 A4_w2
run A4_w2_canon A 4 2 A4_w2_canon
echo "BATCH DONE"
