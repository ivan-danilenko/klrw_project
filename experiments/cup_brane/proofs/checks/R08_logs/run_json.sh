#!/bin/bash
# R08: first cyclic step with the own transport implementation, quotient vs stored N_T^mon (08)
cd "$(dirname "$0")/.."
D=08_data
( for f in A3_W2_21112211 A3_W2_21121211 A3_W2_21212211 A3_W1_12232122 D4_W1_12213242 D4_W1_13242132 D4_W2_21324213 A2_W2_12121122 A2_W2_12212122 A2_W2_12221122; do
    [ -f $D/${f}_mon_dotted_R3.json ] && timeout 1500 sage -python R08_transport.py json $D/${f}_mon_dotted_R3.json 2>&1 | grep -v Warn
  done ) > R08_logs/json_len8_new.log 2>&1 &
( for f in E6_W1_14_piece_7-10-11-14_mon E6_W6_14_piece_8-9-10-14_mon E7_W7_15_piece_9-10-11-15_mon A7_W4_15_piece_6-11-12-15_mon D6_W6_13_piece_7-11-12-13_mon; do
    timeout 3000 sage -python R08_transport.py json $D/$f.json 2>&1 | grep -v Warn
  done ) > R08_logs/json_pieces.log 2>&1 &
( for f in A2_W1_112212212 A2_W1_112221212 A3_W1_12121122 A3_W1_12212322; do
    timeout 3000 sage -python R08_transport.py json $D/${f}_mon_dotted_R3.json 2>&1 | grep -v Warn
  done ) > R08_logs/json_len9.log 2>&1 &
wait
