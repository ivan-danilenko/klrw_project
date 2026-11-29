#!/bin/bash
# Task B: run 16_extract.py on every stored first-order data set (15_data); one log per file.
cd "$(dirname "$0")"
for f in 15_data/brane_A3_w2.json 15_data/brane_D4_w1.json 15_data/brane_D4_w3.json 15_data/brane_A4_w2.json 15_data/brane_A4_w2_canon.json \
         15_data/first_A4_w2_S9S8_data.json 15_data/first_A4_w2_s*.json 15_data/brane_D5_w1.json 15_data/first_D5_w1_s0.json \
         15_data/first_A5_w2_s*.json 15_data/first_A5_w3_s2.json 15_data/first_A5_w3_s1.json 15_data/first_D5_w5_s3.json 15_data/first_D5_w5_s2.json \
         15_data/first_D5_w5_s16.json 15_data/first_D5_w5_s17.json 15_data/first_D5_w5_s1_piece3.json 15_data/first_A5_w3_s0.json \
         15_data/first_A6_w2_s0.json 15_data/first_A6_w2_s24.json 15_data/first_A6_w2_s28.json 15_data/first_A6_w2_s29.json ; do
  b=$(basename $f .json)
  if [ -f 16_data/onestack_$b.json ] && [ "$1" != "--force" ]; then continue; fi
  timeout 3600 sage -python 16_extract.py $f > 16_logs/extract_$b.log 2>&1
  echo "$b exit $?" >> 16_logs/extract_all.log
done
echo DONE >> 16_logs/extract_all.log
