#!/bin/sh
# 39 -- sl_7 omega_3 (A6_w3), stage (d): verification with a new seed (4039), after 39_batch_A6.sh.  From experiments/cup_brane:
#   sh proofs/checks/39_batch_A6d.sh > proofs/checks/39_logs/batch_A6d.out 2>&1
# Skips steps / chunks whose log ends with "# watchdog: exit 0".
C=A6_w3
L=proofs/checks/39_logs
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
while ! grep -q "batch A6 (b)-(c) done" $L/batch_A6.out 2>/dev/null; do sleep 20; done
run idem_${C}_s4039 5 14400 sage -python proofs/checks/39_idem.py $C --seed 4039
# negative controls on one chunk each (in memory; outputs to <case>_verify_ctl)
run verifyctl_flip_$C 5 21600 sage -python proofs/checks/39_verify.py $C --types 6600:6700 --ctl-flip &
run verifyctl_double_$C 5 21600 sage -python proofs/checks/39_verify.py $C --types 6600:6700 --ctl-double &
wait
# 5 at a time: each process holds the complex (4.3 million components), about 3.9 GB
sh proofs/checks/39_chunks.sh 39_verify.py $C 7914 100 5 5 43200 verify_$C --pred $PCD
bad=0; for f in $(ls $L/verify_${C}_*.log | grep -v _cut_); do tail -1 $f | grep -q "^# watchdog: exit 0" || bad=$((bad+1)); done
echo "verify chunks not exit 0: $bad"
echo "batch A6 (d) done $(date +%H:%M:%S)"
