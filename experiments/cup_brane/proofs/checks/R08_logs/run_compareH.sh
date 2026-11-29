#!/bin/bash
cd "$(dirname "$0")/.."
L=R08_logs
( timeout 3000 sage -python R08_compareH.py A 3 3 32123213 2 2132213 1 1322132 2 21321232 ; timeout 3000 sage -python R08_compareH.py D 4 2 21342132 1 12324212; timeout 3000 sage -python R08_compareH.py D 5 3 32143523 ) > $L/cmpH_small.log 2>&1 &
( timeout 3000 sage -python R08_compareH.py A 2 1 12122212 1 12212212 1 12112111 1 121222122 ) > $L/cmpH_A2.log 2>&1 &
( timeout 5000 sage -python R08_compareH.py A 6 3 3425316423; timeout 5000 sage -python R08_compareH.py A 4 2 213243212; timeout 5000 sage -python R08_compareH.py D 6 6 64321543264 ) > $L/cmpH_big.log 2>&1 &
wait
