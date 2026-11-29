#!/bin/bash
# F20 -- fixer of 20: the post-referee computations, one heavy job at a time, each under R20_guard.py (wall-clock
# timeout, killed above 11.5 GB resident memory of the whole process tree).  Logs: F20_logs/.  Nothing is written to
# 20_data/ or R20_logs/.
#   bash F20_batch.sh [lifts|env|confirm|all]
set -u
C=/Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks
export PYTHONPATH=$C:$C/../..
cd $C
what=${1:-all}
G="python3 $C/R20_guard.py"
if [ "$what" = "lifts" ] || [ "$what" = "all" ]; then
  for b in D4_w3 A4_w2_canon; do
    $G F20_logs/lift_formal_$b.log 2400 11.5 sage -python F20_lift.py 15_data/brane_$b.json
  done
fi
if [ "$what" = "env" ] || [ "$what" = "all" ]; then
  for k in 0 1 2 3 4 5 6 7; do
    $G F20_logs/env_D4_w3_S$k.log 2400 11.5 sage -python F20_env.py 15_data/brane_D4_w3.json --envs $k
  done
fi
if [ "$what" = "confirm" ] || [ "$what" = "all" ]; then
  for b in D4_w1 A4_w2; do
    $G F20_logs/lift_formal_$b.log 2400 11.5 sage -python F20_lift.py 15_data/brane_$b.json
  done
fi
echo "F20_batch $what finished"
