#!/bin/sh
# 36 -- D_6 omega_1, second batch (verification beyond the samples), one job at a time, each under the watchdog wrapped in
# caffeinate -i.  Run from experiments/cup_brane:  sh proofs/checks/36_batch_D6b.sh
# Steps whose log ends with "# watchdog: exit 0" are skipped; a cut log is renamed; stops at the first failure.
C=D6_w1
L=proofs/checks/36_logs
run() {  # name memGB timeout cmd...
  name=$1; mem=$2; to=$3; shift 3
  if [ -f $L/$name.log ] && tail -1 $L/$name.log | grep -q "^# watchdog: exit 0"; then
    echo "skip $name (done)"; return 0
  fi
  [ -f $L/$name.log ] && mv $L/$name.log $L/${name}_cut_$(date +%H%M).log
  echo "start $name $(date +%H:%M:%S)"
  caffeinate -i python3 proofs/checks/22_watch.py --mem-gb $mem --timeout $to --log $L/$name.log -- "$@"
  tail -1 $L/$name.log | grep -q "^# watchdog: exit 0" || { echo "STOP: $name did not exit 0"; exit 1; }
}
# 0. cross-check of the off-diagonal relations by front 37's local rule (36's copy; not refereed), all pairs, exact comparison
run rule37_$C 4 7200 sage -python proofs/checks/36_rule37.py $C
# 1. degree-wise exactness (evaluation form) at the two support states and three states outside the support
run exact_${C}_s1 4 7200 sage -python proofs/checks/36_exact.py $C "W1 1 2 3 4 5 6 4 3 2 1 W1" -2 4 --nsets 48
run exact_${C}_s2 4 7200 sage -python proofs/checks/36_exact.py $C "W1 1 2 3 4 6 5 4 3 2 1 W1" -2 4 --nsets 48
run exact_${C}_n1 4 7200 sage -python proofs/checks/36_exact.py $C "1 W1 2 3 4 5 6 4 3 2 1 W1" -2 4 --nsets 48
run exact_${C}_n2 4 7200 sage -python proofs/checks/36_exact.py $C "W1 2 1 3 4 5 6 4 3 2 1 W1" -2 4 --nsets 48
run exact_${C}_n3 4 7200 sage -python proofs/checks/36_exact.py $C "W1 1 2 3 5 4 6 4 3 2 1 W1" -2 4 --nsets 48
# 2. exact verification of every relation of R(Phi) in klrw (=> d^2 = 0 exactly), in 8 parts
for k in 0 1 2 3 4 5 6 7; do
  run klrwfull_${C}_p${k}of8 5 10800 sage -python proofs/checks/36_klrw_full.py $C --part $k 8 --check-koszul
done
# 3. export in the stored format (klrw basis expansion of every arrow, at parameters 1)
run export_$C 5 7200 sage -python proofs/checks/36_export.py $C
echo "batch b done $(date +%H:%M:%S)"
