#!/bin/bash
# usage: solve_one.sh TYPE RANK RED WORD   (timeout 400 s)
cd /Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks
out=$(timeout 400 sage -python 11_solve.py $1 $2 $3 $4 2>&1 | grep -E "word|ERROR" | tail -1)
if [ -z "$out" ]; then out="$1$2 red $3 word $4: TIMEOUT (400 s)"; fi
echo "$out"
