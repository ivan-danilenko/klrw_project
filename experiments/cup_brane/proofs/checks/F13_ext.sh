#!/bin/bash
# F13 extension: conjectural rule (B) for type-(2) failures (F13_blocked.py), one job at a time, 4 GB each.
# Summary: F13_logs/ext_summary.log
cd "$(dirname "$0")"
SUM=F13_logs/ext_summary.log
P=08_data/pieces08
run() {   # name, args...
  local name=$1; shift
  python3 22_watch.py --mem-gb 4 --timeout 2400 --log F13_logs/ext_$name.log -- sage -python F13_blocked.py "$@"
  grep -E "^RESULT|solved term|other than|watchdog: exit|killed" F13_logs/ext_$name.log | sed "s/^/[$name] /" >> $SUM
  grep -E "^   \(B\) terms|stats:" F13_logs/ext_$name.log | sed "s/^/[$name] /" >> $SUM
}
echo "# F13 ext start $(date)" >> $SUM
# 1. the solved E_6 instance: does (B) produce exactly the solved term?
run E6_15_7-11-12-14-15_B piece $P/E6w1_15__7-11-12-14-15.json rule=B solved=e6
# 2. regression on the words that forced the involution exclusion of (5) (13 §3.5, last row) and on 2 more cubes
for w in "1 122132233" "2 213221322" "1 112211222" "1 132213222" "2 221122111" "1 112211212" "1 11221122"; do
  set -- $w
  run cube_$2_B cube A 3 $1 $2 rule=B ref08=08_data/A3_W$1_$2_mon_dotted_R3.json
done
# 3. the other type-(2) failing pieces (E_6, E_7)
for f in E6w1_15__1-7-11-12-14-15 E6w1_15__4-7-11-12-14-15 E7w7_16__10-11-12-15-16 E7w7_16__5-10-11-12-15-16 \
         E6w1_16__7-11-12-14-15-16 E7w7_16__10-11-12-14-15-16; do
  run ${f}_B piece $P/$f.json rule=B
done
# 4. passing pieces (regression)
for f in E6w1_15__7-11-14-15 E6w1_15__7-11-13-14-15 E6w1_15__5-7-11-14-15 E6w1_15__6-12-13-14-15 E7w7_16__10-11-15-16 \
         E7w7_16__10-11-14-15-16 D6w6_14__7-12-13-14 A7w4_16__6-12-15-16; do
  run ${f}_B piece $P/$f.json rule=B
done
# 5. D_6: the step-14 failure, and the first pair-blocked configuration (slot 15, source {11,12,13,14,15})
run D6w6_14__4-7-10-12-13-14_B piece $P/D6w6_14__4-7-10-12-13-14.json rule=B
run D6_15_tops_none tops D 6 6 643215432643546 "11,12,13,14,15" rule=none
run D6_15_tops_B tops D 6 6 643215432643546 "11,12,13,14,15" rule=B
echo "# F13 ext done $(date)" >> $SUM
echo DONE >> $SUM
