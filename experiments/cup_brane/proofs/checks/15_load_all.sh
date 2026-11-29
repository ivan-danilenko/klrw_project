#!/bin/bash
# 15 -- independent re-check of every stored data set by the loader (one line per file)
cd "$(dirname "$0")"
for f in 15_data/brane_*.json 15_data/first_*.json; do
  timeout 3600 python3 15_load.py "$f" 2>&1 | grep -E "TOTAL|sources|negative control" | sed "s|^|$f: |"
done
