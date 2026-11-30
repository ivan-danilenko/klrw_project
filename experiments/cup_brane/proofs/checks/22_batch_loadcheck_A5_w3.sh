#!/bin/bash
# 22 -- independent loader check of the whole sl_6 w3 brane in 8 slices, one process per slice (each under the 8 GB
# watchdog); finished slices are recorded in 22_data/loadcheck_brane_A5_w3.jsonl and skipped by a rerun.
cd "$(dirname "$0")"
for i in 0 1 2 3 4 5 6 7; do
  echo "== slice $i/8 $(date)"
  python3 22_watch.py --mem-gb 8 --timeout 21600 --log 22_logs/A5_w3_whole_load_chunks.log -- \
    sage -python 22_load_chunks.py 22_data/brane_A5_w3.json.gz --slice $i/8
  echo "== exit $? $(date)"
done
