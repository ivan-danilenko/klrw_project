#!/bin/bash
# 22 Round 2 -- regression after the scaling changes (bounded klrw caches; tier L = --lead): sl_4 w2 and D_4 w1 with
# the stored chains, default ansatz and with --lead (--bound 4 for D_4), each compared up to gauge with the stored
# brane and re-verified from its file.  Small jobs (< 1 GB), one at a time, each under the watchdog.
cd "$(dirname "$0")"
W="python3 22_watch.py --mem-gb 12 --timeout 3600"
run() {  # tag type rank node stored extra-options
  $W --log 22_logs/regress2_$1.log -- sage -python 22_brane.py $2 $3 $4 --chains 15_data/brane_$5.json --tag $1 --negctrl --h0 module $6
  $W --log 22_logs/regress2_$1.log -- sage -python 22_compare.py 22_data/brane_$1.json.gz 15_data/brane_$5.json
  $W --log 22_logs/regress2_$1.log -- sage -python 22_load.py 22_data/brane_$1.json.gz --negctrl --klrw
}
run A3_w2_r2 A 3 2 A3_w2 ""
run A3_w2_r2lead A 3 2 A3_w2 "--lead"
run D4_w1_r2 D 4 1 D4_w1 ""
run D4_w1_r2lead D 4 1 D4_w1 "--lead --bound 4"
echo "BATCH DONE"
