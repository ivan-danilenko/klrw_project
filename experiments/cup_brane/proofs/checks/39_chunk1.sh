#!/bin/sh
# 39 -- one chunk of 39_chunks.sh (from experiments/cup_brane).  Arguments: LO:HI; environment: SCRIPT CASE MEM TO LP EXTRA
r=$1; lo=${r%%:*}; hi=${r##*:}; name=${LP}_${lo}_${hi}
L=proofs/checks/39_logs
log=$L/$name.log
if [ -f $log ] && tail -1 $log | grep -q "^# watchdog: exit 0"; then echo "skip $name"; exit 0; fi
[ -f $log ] && mv $log $L/${name}_cut_$(date +%H%M).log
echo "start $name $(date +%H:%M:%S)"
caffeinate -i python3 proofs/checks/22_watch.py --mem-gb $MEM --timeout $TO --log $log -- sage -python proofs/checks/$SCRIPT $CASE --types $lo:$hi $EXTRA > /dev/null 2>&1
if tail -1 $log | grep -q "^# watchdog: exit 0"; then echo "done $name $(date +%H:%M:%S)"; else echo "FAILED $name $(date +%H:%M:%S)"; fi
