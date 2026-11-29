#!/bin/bash
# F14 (fixer of 14/15, after R14_15) -- rerun of 15_load.py on every stored data set of 15 (top level of 15_data,
# not exploratory/), four files in parallel (worker F14_load_one.sh, timeout 3600 s per file).  Writes
# 15_logs/load_all.log (replaces the stale log of 04:31, kept as 15_logs/superseded/load_all_0431_stale.log).
cd "$(dirname "$0")"
mkdir -p F14_logs/load_all_parts
ls 15_data/brane_*.json 15_data/first_*.json | xargs -P 4 -n 1 ./F14_load_one.sh
{ echo "# 15_load.py on every file of 15_data (rerun $(date '+%Y-%m-%d %H:%M') by F14_load_all.sh; timeout 3600 s per file)"
  for f in $(ls 15_data/brane_*.json 15_data/first_*.json); do cat "F14_logs/load_all_parts/$(basename "$f" .json).summary"; done; } > F14_logs/load_all_rerun.log
cp F14_logs/load_all_rerun.log 15_logs/load_all.log
echo finished
