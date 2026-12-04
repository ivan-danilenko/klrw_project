#!/bin/sh
# R36 -- exactness of the deliverable at sampled states, with front 28's klrw tool (28_hom.py tor, exact over Q at
# parameters 1) on 36's export 36_data/kosz36_D6_w1.json.gz (whose every element R36_d2.py "arrows" checked to be
# c * (my Phi_TU) and whose idempotents are my g_T).  One state at a time, each under the watchdog; finished logs skipped.
# Run from experiments/cup_brane:   sh proofs/checks/R36_batch_exact.sh JMAX > proofs/checks/R36_logs/batch_exact.out
JMAX=${1:-6}
F=proofs/checks/36_data/kosz36_D6_w1.json.gz
k=0
while IFS= read -r U; do
  [ -z "$U" ] && continue
  k=$((k+1))
  LOG=proofs/checks/R36_logs/tor_D6_w1_s${k}_j${JMAX}.log
  if [ -f "$LOG" ] && tail -1 "$LOG" | grep -q "# watchdog: exit 0"; then echo "skip $k ($U)"; continue; fi
  [ -f "$LOG" ] && mv "$LOG" "$LOG.cut.$(date +%H%M%S)"
  echo "state $k: $U  $(date +%H:%M:%S)"
  caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 5 --timeout 3600 --log "$LOG" -- \
    sage -python proofs/checks/28_hom.py $F tor "$U" --jmin -4 --jmax $JMAX
  tail -1 "$LOG"
done <<'EOF'
W1 1 2 3 4 5 6 4 3 2 1 W1
W1 1 2 3 4 6 5 4 3 2 1 W1
W1 1 2 3 4 5 4 6 3 2 1 W1
W1 1 2 3 4 5 6 3 4 2 1 W1
W1 1 2 3 4 5 6 4 2 3 1 W1
W1 1 2 3 4 5 6 4 3 1 2 W1
W1 1 2 3 4 5 6 4 3 2 W1 1
W1 1 2 3 5 4 6 4 3 2 1 W1
W1 1 2 4 3 5 6 4 3 2 1 W1
W1 1 3 2 4 5 6 4 3 2 1 W1
W1 2 1 3 4 5 6 4 3 2 1 W1
1 W1 2 3 4 5 6 4 3 2 1 W1
1 W1 W1 1 4 5 6 4 3 3 2 2
2 1 W1 W1 1 3 2 4 3 6 4 5
3 2 2 1 W1 W1 1 5 6 4 4 3
1 W1 3 2 2 1 W1 5 4 4 3 6
2 1 W1 W1 1 6 4 3 3 2 5 4
W1 1 1 W1 5 4 3 2 2 6 4 3
4 W1 2 W1 4 3 2 1 1 6 5 3
3 3 2 4 4 5 2 W1 6 1 1 W1
W1 4 1 5 3 4 W1 6 2 1 2 3
3 6 4 2 5 W1 2 W1 1 4 1 3
EOF
echo "batch done $(date +%H:%M:%S)"
