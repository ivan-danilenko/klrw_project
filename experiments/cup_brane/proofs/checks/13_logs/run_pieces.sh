# usage: bash run_pieces.sh PATTERN LOGNAME  -- runs 13_run.py piece on every 08 piece file matching PATTERN
cd /Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks
for f in 08_data/pieces08/$1*.json; do echo "=== $f"; sage -python 13_run.py piece $f 2>&1 | grep -v "^ *step \|diff "; done
