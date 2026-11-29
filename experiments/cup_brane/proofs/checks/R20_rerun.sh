#!/bin/bash
# R20 -- reruns of a sample of 20's own scripts, from a scratch COPY (their scripts write into 20_data/, which the
# referee must not touch).  Usage: bash R20_rerun.sh SCRATCH_DIR_WITH_COPIES
set -u
R=$1
C=/Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks
export PYTHONPATH=$C:$C/../..
cd $R
for job in "20_counterexample.py" "20_lift.py $C/15_data/brane_A3_w2.json" "20_homcplx.py $C/15_data/brane_A3_w2.json --exact"            "20_stacks.py $C/15_data/brane_D4_w1.json --words 12342,1234 --specs one,formal"            "20_modcomplex.py $C/15_data/brane_D4_w1.json --specs one"; do
  name=$(echo $job | cut -d' ' -f1 | sed 's/.py//')
  python3 $C/R20_guard.py $C/R20_logs/rerun_${name}.log 1800 10 sage -python $job
done
