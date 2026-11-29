#!/bin/zsh
# R19: Theorem 19.1 (a)-(e) on new words, one at a time (memory), with timeouts.  Log: R19_logs/assembled_new.log
cd "$(dirname "$0")"
LOG=R19_logs/assembled_new.log
: > $LOG
for spec in "A 6 3 32453" "A 6 4 45634" "A 6 3 324563" "A 6 4 456324" "A 6 3 3214563" "A 6 4 4563214" \
            "A 8 7 786547" "E 7 7 7654234" "A 6 3 63243" "D 5 1 234153" "A 6 3 632453" \
            "E 7 7 76542314" "A 8 2 213456782" "D 8 1 123456786" "D 8 1 123456876"; do
  echo "=== $spec" >> $LOG
  timeout 1800 sage -python R19_assembled.py ${=spec} controls >> $LOG 2>&1 || echo "  EXIT $?" >> $LOG
done
echo DONE >> $LOG
