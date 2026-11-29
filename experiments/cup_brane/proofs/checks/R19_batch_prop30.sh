#!/bin/zsh
# R19: 18 Prop 3.0(b) on new (M2) one-twin words, one at a time.  Log: R19_logs/prop30.log
cd "$(dirname "$0")"
LOG=R19_logs/prop30.log
: > $LOG
for spec in "A 5 2 3125312" "A 5 1 2453423" "D 5 3 4231213" "D 5 4 1325352" "A 5 2 32513421" "E 6 2 54324263" "D 6 2 61463545" "D 6 6 32436426"; do
  echo "=== $spec" >> $LOG
  timeout 2400 sage -python R19_prop30.py ${=spec} >> $LOG 2>&1 || echo "  EXIT $?" >> $LOG
done
echo DONE >> $LOG
