#!/bin/bash
# F13: the recursion implemented from the revised text of 13 (F13_rec.py, no 13_lib) on the forcing words of 13 §3.5,
# the words R13 found failing as the text was written (11221122, 13221322, 22112211, 112211212, 132213221), the E_6
# forcing piece, the type-(1) failure 112211221 (control: must fail as in 13), and two negative controls (filter off).
# One job at a time, each under the memory watchdog (4 GB).  Summary: F13_logs/batch_summary.log
cd "$(dirname "$0")"
SUM=F13_logs/batch_summary.log
run() {   # name, args...
  local name=$1; shift
  python3 22_watch.py --mem-gb 4 --timeout 2400 --log F13_logs/$name.log -- sage -python F13_rec.py "$@"
  grep -E "^RESULT|watchdog: exit|killed" F13_logs/$name.log | sed "s/^/[$name] /" >> $SUM
  grep -E "stats:" F13_logs/$name.log | sed "s/^/[$name] /" >> $SUM
}
cube() {  # type rank red word [extra opts]
  local T=$1 N=$2 RED=$3 W=$4; shift 4
  local ref=08_data/${T}${N}_W${RED}_${W}_mon_dotted_R3.json
  local extra=""
  [ -f 13_data/rec_${T}${N}_W${RED}_${W}.json ] && extra="cmp13=13_data/rec_${T}${N}_W${RED}_${W}.json"
  run cube_${W}$( [ $# -gt 0 ] && echo "_$(echo $* | tr ' =' '_-')" ) cube $T $N $RED $W ref08=$ref $extra "$@"
}
echo "# F13 batch start $(date)" >> $SUM
# length 8: the three words that fail as the text was written (R13 C.1), and the two saved second-step cubes
cube A 3 1 11221122
cube A 3 1 13221322
cube A 3 2 22112211
cube A 3 1 12211221
# the forcing words of 13 §3.5 (and the words listed with them)
cube A 3 1 132213221
cube A 3 2 221322123
cube A 3 1 122132213
cube A 3 2 213221332
cube A 3 1 122132231
cube A 3 1 122132233
cube A 3 2 213221322
cube A 3 1 112211222
cube A 3 1 132213222
cube A 3 2 221122111
cube A 3 1 132213212
cube A 3 2 221122121
cube A 3 1 132213232
run piece_E6w1_15__7-11-14-15 piece 08_data/pieces08/E6w1_15__7-11-14-15.json
# controls
cube A 3 1 112211221
cube A 3 1 112211212 filter=none
cube A 3 1 13221322 filter=none
echo "# F13 batch done $(date)" >> $SUM
echo DONE >> $SUM
