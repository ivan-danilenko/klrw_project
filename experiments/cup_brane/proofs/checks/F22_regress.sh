#!/bin/bash
# F22 (fixer of R22) -- the regression batch of 22_batch_regress2.sh, rerun with the code AFTER the R22 repairs:
# the same four runs (sl_4 w2 and D_4 w1, stored chains, default and --lead), output redirected to
# F22_data/rerun/22_data/ (F22_rerun.py), each new file compared term by term with the stored r2 file (R22_cmp.py,
# plain JSON) and re-verified by the loader (22_load.py --negctrl --klrw, now with the shape check).  Plus two small
# tests of the new code paths: checkpoint header (refusal on --piece mismatch, reuse when equal) and the
# verify_passed fingerprint (F22_unit.py).  One job at a time, each under the watchdog (8 GB).
cd "$(dirname "$0")"
W="python3 22_watch.py --mem-gb 8 --timeout 3600"
O=F22_data/rerun/22_data
run() {  # tag type rank node stored extra-options
  $W --log F22_logs/regress_$1.log -- sage -python F22_rerun.py $2 $3 $4 --chains 15_data/brane_$5.json --tag $1 --negctrl --h0 module $6
  python3 R22_cmp.py $O/brane_$1.json.gz 22_data/brane_$1.json.gz >> F22_logs/regress_$1.log 2>&1
  $W --log F22_logs/regress_$1.log -- sage -python 22_load.py $O/brane_$1.json.gz --negctrl --klrw
}
run A3_w2_r2 A 3 2 A3_w2 ""
run A3_w2_r2lead A 3 2 A3_w2 "--lead"
run D4_w1_r2 D 4 1 D4_w1 ""
run D4_w1_r2lead D 4 1 D4_w1 "--lead --bound 4"
$W --log F22_logs/regress_unit.log -- sage -python F22_unit.py
echo "F22 REGRESS BATCH DONE"
