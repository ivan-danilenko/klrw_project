#!/bin/bash
# F13 extension, part 2: rule (B) at the five extra sources of the solved E_6 term (F13_blocked_e6.py), with and
# without (B).  One job at a time, 4 GB.  Summary appended to F13_logs/ext_summary.log
cd "$(dirname "$0")"
SUM=F13_logs/ext_summary.log
for r in B none; do
  python3 22_watch.py --mem-gb 4 --timeout 2400 --log F13_logs/ext_e6sources_$r.log -- sage -python F13_blocked_e6.py rule=$r
  grep -E "source \[|^RESULT|watchdog: exit|killed" F13_logs/ext_e6sources_$r.log | sed "s/^/[e6sources_$r] /" >> $SUM
done
echo "DONE2" >> $SUM
# family test (08's N_T^mon test) on the two pieces whose stored kernel vectors are missing
for f in E6w1_15__4-7-11-12-14-15 E7w7_16__5-10-11-12-15-16; do
  python3 22_watch.py --mem-gb 4 --timeout 2400 --log F13_logs/ext_family_$f.log -- sage -python F13_blocked_family.py 08_data/pieces08/$f.json rule=B
  grep -E "^RESULT|watchdog: exit|killed" F13_logs/ext_family_$f.log | sed "s/^/[family_$f] /" >> $SUM
done
echo "DONE3" >> $SUM
