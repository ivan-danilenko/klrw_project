#!/bin/bash
# usage: run_joint8.sh RED WORD PREFIXWORD PREFIXFILE
cd /Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks
timeout 3000 sage -python 11_joint.py A 3 $1 $2 prefix=$4 save=A3_W$1_$2 > 11_logs/joint_A3_W$1_$2.log 2>&1
