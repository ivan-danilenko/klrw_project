#!/bin/bash
# 28: Ext^*(L, L) for the large stored minimal resolutions and branes, one job at a time under the watchdog
cd "$(dirname "$0")"
run() {  # tag, args...
  local tag=$1; shift
  python3 22_watch.py --mem-gb 6 --timeout 3600 --log 28_logs/extLL_$tag.log -- sage -python 28_extLL.py "$@"
}
run D5_w1 26_data/kosz26_D5_w1.json.gz
run D5_w1_brane 22_data/brane_D5_w1.json.gz --brane
run A5_w2 26_data/kosz26_A5_w2.json.gz
run A5_w2_brane 22_data/brane_A5_w2.json.gz --brane
run A5_w3 26_data/kosz26L_A5_w3.json.gz
run A5_w3_brane 22_data/brane_A5_w3.json.gz --brane
run D5_w5 26_data/kosz26L_D5_w5.json.gz
echo BATCH_DONE
