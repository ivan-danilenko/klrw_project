#!/bin/bash
# 26 round 2: Laurent Koszul complexes with complements, one heavy job at a time under the watchdog.
#   sl_6 w3 (3 parts + assembly), then D_5 w5 (6 parts + assembly).
cd "$(dirname "$0")"
run() {  # case nparts
  case=$1; M=$2
  for k in $(seq 0 $((M - 1))); do
    python3 22_watch.py --mem-gb 6.5 --timeout 5400 --log 26_logs/koszul4_${case}_part${k}.log -- \
      sage -python 26_koszul4.py $case --part $k $M || return 1
  done
  python3 22_watch.py --mem-gb 8 --timeout 5400 --log 26_logs/koszul4_${case}_assemble.log -- \
    sage -python 26_koszul4.py $case --assemble $M
}
run A5_w3 3
run D5_w5 6
