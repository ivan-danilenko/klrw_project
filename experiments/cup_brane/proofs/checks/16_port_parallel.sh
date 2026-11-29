#!/bin/bash
# the larger cases of 16_port_batch.sh, in parallel (one process per case)
cd "$(dirname "$0")"
run() { tag=$1; shift; timeout 7200 sage -python 16_port.py "$@" > 16_logs/port_$tag.log 2>&1; echo "$tag done" >> 16_logs/port_DONE.log; }
run A5_w2 A 5 2 &
run D6_w1 D 6 1 sample=48 &
run A6_w2 A 6 2 sample=32 &
run A5_w3 A 5 3 sample=32 &
run D5_w5 D 5 5 sample=32 &
wait
