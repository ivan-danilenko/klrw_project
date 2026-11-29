#!/bin/bash
# R13: the recursion exactly as the text states (5) (no filter s not in K), on all 28 words p.c of 13 §3.3.
cd "$(dirname "$0")"
rm -f R13_logs/lit8_summary.log
while read T N RED W; do
  python3 22_watch.py --mem-gb 4 --timeout 900 --log R13_logs/lit8_${W}.log -- sage -python R13_rec.py $T $N $RED $W
  grep -h RESULT R13_logs/lit8_${W}.log >> R13_logs/lit8_summary.log
done < 08_data/list_beyond8.txt
echo DONE >> R13_logs/lit8_summary.log
