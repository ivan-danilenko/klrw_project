#!/bin/sh
# 39 -- run a per-type-range script on chunks of the types of a case, NPAR at a time, each chunk under the watchdog
# wrapped in caffeinate -i (39_chunk1.sh; from experiments/cup_brane).  A chunk whose log ends with
# "# watchdog: exit 0" is skipped; a cut log is renamed (suffix _cut_HHMM) and the chunk rerun.
#   sh proofs/checks/39_chunks.sh SCRIPT CASE NTYPES CHUNK NPAR MEMGB TIMEOUT LOGPREFIX [extra args...]
SCRIPT=$1; CASE=$2; N=$3; CH=$4; NPAR=$5; MEM=$6; TO=$7; LP=$8; shift 8
EXTRA="$*"
export SCRIPT CASE MEM TO LP EXTRA
lo=0
LIST=""
while [ $lo -lt $N ]; do
  hi=$((lo + CH)); [ $hi -gt $N ] && hi=$N
  LIST="$LIST $lo:$hi"
  lo=$hi
done
echo $LIST | tr ' ' '\n' | xargs -P $NPAR -n 1 sh proofs/checks/39_chunk1.sh
echo "all chunks finished $(date +%H:%M:%S)"
