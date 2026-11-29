#!/bin/bash
# F14: F14_prop11.py on the components of 14 Prop. 1.1's revision (log F14_logs/prop11_all.log)
cd "$(dirname "$0")"
run() { echo "################ $*"; timeout 1800 python3 F14_prop11.py "$@" 2>&1 | grep -v "assembled"; echo "exit $?"; }
{
run brane 15_data/brane_D4_w1.json 2 1
run brane 15_data/brane_D4_w1.json 4 2
run brane 15_data/brane_D4_w1.json 5 4
run brane 15_data/brane_A4_w2.json 4 1
run first 15_data/first_A4_w2_s3.json
run first 15_data/first_A4_w2_s6.json
run first 15_data/first_A4_w2_s9.json
run first 15_data/first_A4_w2_S9S8_data.json
run brane 15_data/brane_D4_w3.json 7 6
run first 15_data/first_A5_w2_s5.json
run first 15_data/first_A5_w2_s11.json
} > F14_logs/prop11_all.log
echo finished
