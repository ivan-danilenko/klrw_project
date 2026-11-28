#!/bin/bash
cd /Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks
for w in 12121122 12212322 12321322 12221322 12212122 12221122; do
  F=$(awk '/^== /{f=$2} /NOT DIV/{print f": "$0}' 11_logs/local8_Hplus.log | grep "_${w}_" | sed 's/.*NOT DIVISIBLE  {\([0-9,]*\)} -> {\([0-9,]*\)}/\1>\2/' | paste -sd ';' -)
  timeout 1500 sage -python 11_repair.py A 3 1 $w "$F" piece=08_data/A3_W1_${w}_mon_dotted_R3.json near=0 > 11_logs/repair_${w}_near0.log 2>&1
done
