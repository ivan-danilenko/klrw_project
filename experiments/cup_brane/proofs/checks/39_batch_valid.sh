#!/bin/sh
# 39 -- stage 1: validation of the local pipeline on the stored cases, one step at a time, each under the watchdog
# wrapped in caffeinate -i.  Run from experiments/cup_brane:   sh proofs/checks/39_batch_valid.sh
# A step whose log already ends with "# watchdog: exit 0" is skipped (rename a cut log first; the batch does it).
L=proofs/checks/39_logs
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
run selftest_A5_w3 2 3600 sage -python proofs/checks/39_selftest.py A5_w3 40 7
run selftest_D5_w5 2 3600 sage -python proofs/checks/39_selftest.py D5_w5 30 8
for C in A3_w2 D4_w1 A4_w2 A5_w2 D5_w1 A5_w3 D5_w5; do
  case $C in A5_w3|D5_w5) run idem_$C 3 3600 sage -python proofs/checks/39_idem.py $C --compare --controls;; esac
  run arrows_$C 3 3600 sage -python proofs/checks/39_arrows.py $C --compare
  run rel_$C 4 14400 sage -python proofs/checks/39_rel.py $C --types 0:100000 --compare
done
run arrows_D6_w1 3 3600 sage -python proofs/checks/39_arrows.py D6_w1
run rel_D6_w1 4 14400 sage -python proofs/checks/39_rel.py D6_w1 --types 0:100000 --compare
echo "batch done $(date +%H:%M:%S)"
