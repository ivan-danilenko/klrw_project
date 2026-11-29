#!/bin/bash
# R13: refined scope scans, own run on the D_6 blocked piece, structured solve with near=1 at 112211221.
cd "$(dirname "$0")"
W="python3 22_watch.py --mem-gb 4"
until [ -f R13_logs/main_done.flag ]; do sleep 5; done
$W --timeout 3600 --log R13_logs/scope_minuscule_v2.log -- sage -python R13_scope.py 6 tlimit=300
$W --timeout 1800 --log R13_logs/scope_testwords_v2.log -- sage -python R13_scope.py 5 words=R13_logs/words_tested.txt last=0 tlimit=60
$W --timeout 2400 --log R13_logs/piece_D6_14_blocked.log -- sage -python R13_piece.py 08_data/pieces08/D6w6_14__4-7-10-12-13-14.json Tnotin=1
$W --timeout 2400 --log R13_logs/solve_112211221_T_near1.log -- sage -python 13_solve.py A 3 1 112211221 ansatz=transport near=1
echo TAILDONE > R13_logs/tail_done.flag
