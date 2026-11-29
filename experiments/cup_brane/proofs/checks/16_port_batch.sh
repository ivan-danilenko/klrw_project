#!/bin/bash
# Task C: the solver-free generator (one-stack data ported to the two-stack envelopes) on whole cases
cd "$(dirname "$0")"
run() { tag=$1; shift; timeout 5400 sage -python 16_port.py "$@" > 16_logs/port_$tag.log 2>&1; }
run A3_w2 A 3 2 --negctrl
run D4_w1 D 4 1 --negctrl
run D4_w3 D 4 3 --negctrl
run A4_w2 A 4 2 --negctrl
run D5_w1 D 5 1
run A5_w2 A 5 2
run D6_w1 D 6 1 sample=64
run A6_w2 A 6 2 sample=48
run A5_w3 A 5 3 sample=48
run D5_w5 D 5 5 sample=48
echo DONE > 16_logs/port_DONE.log
