#!/bin/bash
# 22 Round 2 -- the other three regression branes of section 2.1 with the final code (default ansatz), compared up to
# gauge with the stored branes and re-verified from the file.  Small jobs, one at a time, under the watchdog.
cd "$(dirname "$0")"
W="python3 22_watch.py --mem-gb 12 --timeout 3600"
run() {  # tag type rank node stored
  $W --log 22_logs/regress2_$1.log -- sage -python 22_brane.py $2 $3 $4 --chains 15_data/brane_$5.json --tag $1 --negctrl --h0 module
  $W --log 22_logs/regress2_$1.log -- sage -python 22_compare.py 22_data/brane_$1.json.gz 15_data/brane_$5.json
  $W --log 22_logs/regress2_$1.log -- sage -python 22_load.py 22_data/brane_$1.json.gz --negctrl --klrw
}
run D4_w3_r2 D 4 3 D4_w3
run A4_w2_dump_r2 A 4 2 A4_w2
run A4_w2_canon_r2 A 4 2 A4_w2_canon
echo "BATCH DONE"
