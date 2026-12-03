#!/bin/sh
# 36 -- the D_6 omega_1 runs after Rule 32.8, one at a time, each under the watchdog wrapped in caffeinate -i.
# Run from experiments/cup_brane:   sh proofs/checks/36_batch_D6.sh
# A step whose log already ends with "# watchdog: exit 0" is skipped (so the batch can be rerun after an interruption;
# rename a cut log first).  The batch stops at the first step that does not exit 0.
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
run prop_$C 6 21600 sage -python proofs/checks/36_prop.py $C --pred $C
run gauge_$C 4 7200 sage -python proofs/checks/36_gauge.py $C
run koszul_$C 6 7200 sage -python proofs/checks/36_koszul.py $C
run verify_$C 6 10800 sage -python proofs/checks/36_verify.py $C --pred $C
# negative control (i): one coefficient of a relation into the cover flipped (block chosen by a fixed rule: the first
# off-diagonal block (T, cover) with >= 2 middle types whose first relation has >= 2 terms; coefficient index 1)
BLK=$(python3 - <<'EOF'
import json, gzip
r = json.load(gzip.open('proofs/checks/36_data/rel_D6_w1.json.gz', 'rt'))
c = json.load(gzip.open('proofs/checks/36_data/types_D6_w1.json.gz', 'rt'))['cover']
for k, v in r['mids'].items():
    T, V = map(int, k.split(','))
    if V == c and T != V and len(v) >= 2 and r['rel'][k] and len(r['rel'][k][0]) >= 2:
        print("%d,%d,1" % (T, V)); break
EOF
)
echo "control block $BLK"
run ctl_koszul_$C 6 7200 sage -python proofs/checks/36_koszul.py $C --flip-rel $BLK --tag ctl
run ctl_verify_$C 6 7200 sage -python proofs/checks/36_verify.py $C --tag ctl --skip-B
# negative control (ii): one component doubled
run ctl_double_$C 6 7200 sage -python proofs/checks/36_verify.py $C --ctl-double --skip-B
run klrw_$C 4 7200 sage -python proofs/checks/36_klrw.py $C 60 60 20
echo "batch done $(date +%H:%M:%S)"
