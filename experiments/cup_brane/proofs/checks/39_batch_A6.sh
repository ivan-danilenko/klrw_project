#!/bin/sh
# 39 -- sl_7 omega_3 (A6_w3), stages (b)-(d) after 39_cartan.py and 39_idem.py.  Run from experiments/cup_brane:
#   sh proofs/checks/39_batch_A6.sh > proofs/checks/39_logs/batch_A6.out 2>&1
# Every step runs under the watchdog wrapped in caffeinate -i; a step / chunk whose log ends with "# watchdog: exit 0" is
# skipped, so the batch can simply be rerun after an interruption (cut logs are renamed with the suffix _cut_HHMM).
C=A6_w3
L=proofs/checks/39_logs
PAB=proofs/checks/39_data/pred_A6_w3_ab.txt
PCD=proofs/checks/39_data/pred_A6_w3_cd.txt
run() {  # name memGB timeout cmd...
  name=$1; mem=$2; to=$3; shift 3
  if [ -f $L/$name.log ] && tail -1 $L/$name.log | grep -q "^# watchdog: exit 0"; then
    echo "skip $name (done)"; return 0
  fi
  [ -f $L/$name.log ] && mv $L/$name.log $L/${name}_cut_$(date +%H%M).log
  echo "start $name $(date +%H:%M:%S)"
  caffeinate -i python3 proofs/checks/22_watch.py --mem-gb $mem --timeout $to --log $L/$name.log -- "$@"
  tail -1 $L/$name.log | grep -q "^# watchdog: exit 0" || { echo "FAILED: $name"; return 1; }
}
# wait for the validation batch (so that at most 6 of my worker processes run at a time)
while ! grep -q "batch done" $L/batch_valid.out 2>/dev/null; do sleep 15; done
# (b) arrows, 6 parts in parallel
for k in 0 1 2 3 4 5; do
  run arrows_${C}_p${k}of6 4 14400 sage -python proofs/checks/39_arrows.py $C --part $k 6 --pred $PAB &
done
wait
for k in 0 1 2 3 4 5; do tail -1 $L/arrows_${C}_p${k}of6.log | grep -q "^# watchdog: exit 0" || { echo "STOP: arrows part $k"; exit 1; }; done
# (c) relations, chunks of 100 types, 6 at a time
sh proofs/checks/39_chunks.sh 39_rel.py $C 7914 100 6 5 21600 rel_$C --pred $PCD
n=$(ls $L/rel_${C}_*.log | grep -v _cut_ | wc -l)
bad=0; for f in $(ls $L/rel_${C}_*.log | grep -v _cut_); do tail -1 $f | grep -q "^# watchdog: exit 0" || bad=$((bad+1)); done
echo "relation chunks: $n logs, $bad not exit 0"
[ $bad -eq 0 ] || { echo "STOP: relation chunks"; exit 1; }
run merge_$C 6 3600 python3 proofs/checks/39_merge.py $C
run koszul_$C 6 21600 sage -python proofs/checks/39_koszul.py $C --pred $PCD
echo "batch A6 (b)-(c) done $(date +%H:%M:%S)"
