#!/bin/bash
# R13: text-literal reading of (5) on 132213221; own negative controls; Def. 2.3 canonical drawing = transport term?
cd "$(dirname "$0")"
W="python3 22_watch.py --mem-gb 4 --timeout 1200"
$W --log R13_logs/lit_132213221.log -- sage -python R13_rec.py A 3 1 132213221
$W --log R13_logs/neg_jplace0_213221332.log -- sage -python R13_rec.py A 3 2 213221332 Tnotin=1 jplace=0
$W --log R13_logs/neg_copies0_12211221.log -- sage -python R13_rec.py A 3 1 12211221 Tnotin=1 copies=0
$W --log R13_logs/neg_kissinsert_12211221.log -- sage -python R13_rec.py A 3 1 12211221 Tnotin=1 kissorder=insert
$W --log R13_logs/neg_kzneg_112211212.log -- sage -python R13_rec.py A 3 1 112211212 Tnotin=1 koszulH=neg
$W --log R13_logs/canon.log -- bash -c "sage -python R13_canon.py A 3 1 12211221; sage -python R13_canon.py A 3 2 22132213; sage -python R13_canon.py A 3 1 112211212"
for f in lit_132213221 neg_jplace0_213221332 neg_copies0_12211221 neg_kissinsert_12211221 neg_kzneg_112211212; do grep -H RESULT R13_logs/$f.log; done > R13_logs/small_summary.log
grep -h "red" R13_logs/canon.log >> R13_logs/small_summary.log
echo DONE >> R13_logs/small_summary.log
