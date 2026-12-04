#!/bin/sh
# 39 -- sl_7 omega_3 (A6_w3), second phase of the exact klrw check of the relations (39_klrw_full.py): further RANDOM
# SAMPLES of first types (all their blocks), in rounds of 6 jobs (3 x 25 complement types, 3 x 40 whole types), each job
# under the watchdog in caffeinate -i; no new round starts after 23:45 (the measured rate, 70-220 s per type, puts the
# whole case at > 100 CPU-hours).  After 39_batch_A6k.sh.  From experiments/cup_brane:
#   sh proofs/checks/39_batch_A6k2.sh > proofs/checks/39_logs/batch_A6k2.out 2>&1
C=A6_w3
L=proofs/checks/39_logs
while ! grep -q "batch A6 klrw done" $L/batch_A6k.out 2>/dev/null; do sleep 20; done
job() {  # name args...
  name=$1; shift
  if [ -f $L/$name.log ] && tail -1 $L/$name.log | grep -q "^# watchdog: exit 0"; then echo "skip $name"; return; fi
  [ -f $L/$name.log ] && mv $L/$name.log $L/${name}_cut_$(date +%H%M).log
  echo "start $name $(date +%H:%M:%S)"
  caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 5 --timeout 21600 --log $L/$name.log -- sage -python proofs/checks/39_klrw_full.py $C "$@"
  tail -1 $L/$name.log | grep -q "^# watchdog: exit 0" && echo "done $name $(date +%H:%M:%S)" || echo "FAILED $name"
}
for r in 1 2 3 4; do
  hm=$(date +%H%M)
  if [ $hm -ge 2345 ] || [ $hm -lt 1200 ]; then echo "deadline reached, no round $r"; break; fi
  echo "round $r $(date +%H:%M:%S)"
  for k in 1 2 3; do
    job klrwsample_${C}_r${r}c$k --types 6636:7914 --sample-types 25 --seed $((100 * r + k)) &
    job klrwsample_${C}_r${r}w$k --types 0:6636 --sample-types 40 --seed $((100 * r + 10 + k)) &
  done
  wait
done
echo "batch A6 klrw2 done $(date +%H:%M:%S)"
