#!/bin/bash
# the failing steps of 12 in the larger cases, ONE process at a time (each needs ~10 GB: 12_lib caches the envelopes)
cd "$(dirname "$0")"
while pgrep -f "16_port.py D 5 1" > /dev/null; do sleep 30; done
timeout 5400 sage -python 16_port.py A 5 3 steps=2 sample=64 > 16_logs/port_A5_w3_s2.log 2>&1
timeout 5400 sage -python 16_port.py D 5 5 steps=3 sample=48 > 16_logs/port_D5_w5_s3.log 2>&1
echo DONE > 16_logs/port_queue_DONE.log
