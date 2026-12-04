#!/bin/sh
# R36 -- second pass of the exactness checks (28_hom.py tor on 36's export), higher internal degrees j in [JMIN, JMAX] for
# the states listed in the file STATES (one per line).  Logs proofs/checks/R36_logs/tor2_D6_w1_<tag>_j<JMIN>to<JMAX>.log;
# finished logs skipped.  Run from experiments/cup_brane:
#   sh proofs/checks/R36_batch_exact2.sh JMIN JMAX STATES > proofs/checks/R36_logs/batch_exact2.out
JMIN=$1
JMAX=$2
LIST=$3
F=proofs/checks/36_data/kosz36_D6_w1.json.gz
while IFS='|' read -r TAG U; do
  [ -z "$U" ] && continue
  LOG=proofs/checks/R36_logs/tor2_D6_w1_${TAG}_j${JMIN}to${JMAX}.log
  if [ -f "$LOG" ] && tail -1 "$LOG" | grep -q "# watchdog: exit 0"; then echo "skip $TAG ($U)"; continue; fi
  [ -f "$LOG" ] && mv "$LOG" "$LOG.cut.$(date +%H%M%S)"
  echo "state $TAG: $U  $(date +%H:%M:%S)"
  caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 5 --timeout 5400 --log "$LOG" -- \
    sage -python proofs/checks/28_hom.py $F tor "$U" --jmin $JMIN --jmax $JMAX
  tail -1 "$LOG"
done < "$LIST"
echo "batch done $(date +%H:%M:%S)"
