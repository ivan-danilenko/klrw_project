#!/bin/sh
# 39 -- sl_7 omega_3 (A6_w3): the exact klrw check of every relation (39_klrw_full.py), after 39_batch_A6d.sh.
# From experiments/cup_brane:   sh proofs/checks/39_batch_A6k.sh > proofs/checks/39_logs/batch_A6k.out 2>&1
# Chunks of 40 types, 6 at a time, each under the watchdog in caffeinate -i; finished chunks are skipped on a rerun.
C=A6_w3
L=proofs/checks/39_logs
while ! grep -q "batch A6 (d) done" $L/batch_A6d.out 2>/dev/null; do sleep 20; done
# negative control first (one chunk, in memory)
if ! ( [ -f $L/klrwfullctl_${C}.log ] && tail -1 $L/klrwfullctl_${C}.log | grep -q "^# watchdog: exit 0" ); then
  [ -f $L/klrwfullctl_${C}.log ] && mv $L/klrwfullctl_${C}.log $L/klrwfullctl_${C}_cut_$(date +%H%M).log
  caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 5 --timeout 7200 --log $L/klrwfullctl_${C}.log -- sage -python proofs/checks/39_klrw_full.py $C --types 6640:6643 --ctl-flip
fi
sh proofs/checks/39_chunks.sh 39_klrw_full.py $C 7914 40 6 5 43200 klrwfull_$C
bad=0; for f in $(ls $L/klrwfull_${C}_*.log | grep -v _cut_); do tail -1 $f | grep -q "^# watchdog: exit 0" || bad=$((bad+1)); done
echo "klrw full chunks not exit 0: $bad"
echo "batch A6 klrw done $(date +%H:%M:%S)"
