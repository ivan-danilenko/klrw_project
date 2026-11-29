#!/bin/bash
# R08: second batch of the independent transport check
cd "$(dirname "$0")/.."
L=R08_logs
timeout 3000 sage -python R08_transport.py A 2 2 12122212 all > $L/tn2_A2red2.log 2>&1 &
( timeout 3000 sage -python R08_transport.py A 3 1 1222232 all; timeout 3000 sage -python R08_transport.py D 4 2 1222432 all; timeout 3000 sage -python R08_transport.py A 2 2 11111 all ) > $L/tn2_cor52.log 2>&1 &
timeout 6000 sage -python R08_transport.py D 5 3 3214352313 > $L/tn2_D5b.log 2>&1 &
timeout 7200 sage -python R08_transport.py D 6 6 64321543264 > $L/tn2_D6w6_11.log 2>&1 &
timeout 9000 sage -python R08_transport.py A 7 4 432154326543 > $L/tn2_A7w4_12.log 2>&1 &
timeout 9000 sage -python R08_transport.py D 6 6 643215432643 > $L/tn2_D6w6_12.log 2>&1 &
timeout 10800 sage -python R08_transport.py E 6 1 1342543165423 > $L/tn2_E6w1_13.log 2>&1 &
wait
