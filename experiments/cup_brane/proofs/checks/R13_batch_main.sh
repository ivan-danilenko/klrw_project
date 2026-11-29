#!/bin/bash
# R13 main chain, one job at a time under the watchdog (4 GB).
cd "$(dirname "$0")"
W="python3 22_watch.py --mem-gb 4"
./R13_batch_lit8.sh
$W --timeout 3600 --log R13_logs/scope_minuscule.log -- sage -python R13_scope.py 4 tlimit=300
$W --timeout 1800 --log R13_logs/scope_testwords.log -- sage -python R13_scope.py 5 words=R13_logs/words_tested.txt last=0 tlimit=60
$W --timeout 2400 --log R13_logs/piece_E6_15_blocked.log -- sage -python R13_piece.py 08_data/pieces08/E6w1_15__7-11-12-14-15.json Tnotin=1
$W --timeout 2400 --log R13_logs/piece_E6_15_blocked_extra.log -- sage -python R13_piece.py 08_data/pieces08/E6w1_15__7-11-12-14-15.json Tnotin=1 extra=e6
$W --timeout 3600 --log R13_logs/tops_E7_20_tadpole.log -- sage -python R13_piece.py tops E 7 7 76542314354265431765 "10,11,15,16,20" Tnotin=1
echo MAINDONE > R13_logs/main_done.flag
