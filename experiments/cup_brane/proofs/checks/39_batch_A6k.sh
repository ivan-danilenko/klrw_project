#!/bin/sh
# 39 -- sl_7 omega_3 (A6_w3): the EXACT klrw check of the relations (39_klrw_full.py) on a STATED RANDOM SAMPLE of first
# types (all blocks of each sampled type), after 39_batch_A6d.sh.  The full check (2.4 million klrw products) is out of
# reach: a timing on sl_7 omega_3 gave > 70 s per whole type (> 0.25 s per product), i.e. > 170 CPU-hours.
# From experiments/cup_brane:   sh proofs/checks/39_batch_A6k.sh > proofs/checks/39_logs/batch_A6k.out 2>&1
C=A6_w3
L=proofs/checks/39_logs
run() {  # name memGB timeout cmd...
  name=$1; mem=$2; to=$3; shift 3
  if [ -f $L/$name.log ] && tail -1 $L/$name.log | grep -q "^# watchdog: exit 0"; then
    echo "skip $name (done)"; return 0
  fi
  [ -f $L/$name.log ] && mv $L/$name.log $L/${name}_cut_$(date +%H%M).log
  echo "start $name $(date +%H:%M:%S)"
  caffeinate -i python3 proofs/checks/22_watch.py --mem-gb $mem --timeout $to --log $L/$name.log -- "$@"
  tail -1 $L/$name.log | grep -q "^# watchdog: exit 0" && echo "done $name $(date +%H:%M:%S)" || echo "FAILED $name"
}
while ! grep -q "batch A6 (d) done" $L/batch_A6d.out 2>/dev/null; do sleep 20; done
run klrwfullctl_$C 5 7200 sage -python proofs/checks/39_klrw_full.py $C --types 6640:6643 --sample-types 1 --seed 1 --ctl-flip
run klrwsample_${C}_w1 5 14400 sage -python proofs/checks/39_klrw_full.py $C --types 0:6636 --sample-types 30 --seed 11 &
run klrwsample_${C}_w2 5 14400 sage -python proofs/checks/39_klrw_full.py $C --types 0:6636 --sample-types 30 --seed 12 &
run klrwsample_${C}_w3 5 14400 sage -python proofs/checks/39_klrw_full.py $C --types 0:6636 --sample-types 30 --seed 13 &
run klrwsample_${C}_c1 5 14400 sage -python proofs/checks/39_klrw_full.py $C --types 6636:7914 --sample-types 15 --seed 21 &
run klrwsample_${C}_c2 5 14400 sage -python proofs/checks/39_klrw_full.py $C --types 6636:7914 --sample-types 15 --seed 22 &
run klrwsample_${C}_c3 5 14400 sage -python proofs/checks/39_klrw_full.py $C --types 6636:7914 --sample-types 15 --seed 23 &
wait
echo "batch A6 klrw done $(date +%H:%M:%S)"
