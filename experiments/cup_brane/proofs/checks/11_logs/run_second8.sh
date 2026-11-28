#!/bin/bash
# local second-step solve for a length-8 word with cyclic length-7 prefix: tops = all sources containing 8 (whole cube)
cd /Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks
w=$2; r=$1
timeout 3000 sage -python 11_second.py A 3 $r $w "1,2,3,4,5,6,7,8" solve near=0 > 11_logs/second8_A3_W${r}_$w.log 2>&1
