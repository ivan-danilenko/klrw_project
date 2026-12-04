#!/bin/sh
# 39 -- run a per-type-range script on chunks of the types of a case, NPAR at a time, each chunk under the watchdog
# wrapped in caffeinate -i (from experiments/cup_brane).  A chunk whose log ends with "# watchdog: exit 0" is skipped;
# a cut log is renamed (suffix _cut_HHMM) and the chunk rerun.
#   sh proofs/checks/39_chunks.sh SCRIPT CASE NTYPES CHUNK NPAR MEMGB TIMEOUT LOGPREFIX [extra args...]
SCRIPT=$1; CASE=$2; N=$3; CH=$4; NPAR=$5; MEM=$6; TO=$7; LP=$8; shift 8
EXTRA="$*"
L=proofs/checks/39_logs
lo=0
LIST=""
while [ $lo -lt $N ]; do
  hi=$((lo + CH)); [ $hi -gt $N ] && hi=$N
  LIST="$LIST $lo:$hi"
  lo=$hi
done
echo $LIST | tr ' ' '\n' | xargs -P $NPAR -I{} sh -c '
  r={}; lo=${r%%:*}; hi=${r##*:}; name='"$LP"'_${lo}_${hi}
  log='"$L"'/$name.log
  if [ -f $log ] && tail -1 $log | grep -q "^# watchdog: exit 0"; then echo "skip $name"; exit 0; fi
  [ -f $log ] && mv $log '"$L"'/${name}_cut_$(date +%H%M).log
  echo "start $name $(date +%H:%M:%S)"
  caffeinate -i python3 proofs/checks/22_watch.py --mem-gb '"$MEM"' --timeout '"$TO"' --log $log -- sage -python proofs/checks/'"$SCRIPT"' '"$CASE"' --types $lo:$hi '"$EXTRA"' > /dev/null 2>&1
  tail -1 $log | grep -q "^# watchdog: exit 0" && echo "done $name $(date +%H:%M:%S)" || echo "FAILED $name $(date +%H:%M:%S)"
'
echo "all chunks finished $(date +%H:%M:%S)"
