#!/bin/zsh
# R19: Rule X' vs Rule X (own sigma), one word at a time.  Log: R19_logs/sigma.log
cd "$(dirname "$0")"
LOG=R19_logs/sigma.log
: > $LOG
for spec in "A 3 2 2132" "A 6 3 32453" "A 6 4 45634" "A 6 3 324563" "A 6 4 456324" "A 6 3 3214563" "A 6 4 4563214" \
            "A 8 7 786547" "E 7 7 7654234" "A 6 3 63243" "D 5 1 234153" "A 6 3 632453" "E 7 7 76542314" \
            "A 4 2 42132" "A 4 2 21432" "A 4 2 42312" "D 4 4 12342" "D 4 2 21342" "D 8 1 123456786"; do
  timeout 2400 sage -python R19_sigma.py ${=spec} >> $LOG 2>&1 || echo "  EXIT $? $spec" >> $LOG
done
echo DONE >> $LOG
