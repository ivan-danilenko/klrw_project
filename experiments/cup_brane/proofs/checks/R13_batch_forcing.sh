#!/bin/bash
# R13: own implementation (R13_rec.py, text reading + the author's "s not in K" filter) on the words that forced
# each refinement of 13 §3.5, compared component by component with the author's 13_lib.Rec; one job at a time.
cd "$(dirname "$0")"
while read T N RED W; do
  python3 22_watch.py --mem-gb 4 --timeout 1800 --log R13_logs/forcing_${W}.log -- sage -python R13_rec.py $T $N $RED $W Tnotin=1 author=1
  grep -E "RESULT|vs 13_lib|stats" R13_logs/forcing_${W}.log >> R13_logs/forcing_summary.log
done <<LIST
A 3 1 112211212
A 3 2 221322123
A 3 1 122132213
A 3 2 213221332
A 3 1 132213221
A 3 1 122132231
A 3 1 122132233
A 3 1 112211221
LIST
echo DONE >> R13_logs/forcing_summary.log
