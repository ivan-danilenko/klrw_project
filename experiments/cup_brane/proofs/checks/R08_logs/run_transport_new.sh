#!/bin/bash
# R08: independent transport-formula check (R08_transport.py) on new cycle-free words
cd "$(dirname "$0")/.."
L=R08_logs
timeout 3000 sage -python R08_transport.py A 2 1 12122212 1 12212212 1 12112111 all > $L/tn_A2a.log 2>&1 &
timeout 3000 sage -python R08_transport.py A 3 2 21321232 3 32123213 all > $L/tn_A3.log 2>&1 &
timeout 3000 sage -python R08_transport.py D 4 1 12324212 2 21342132 all > $L/tn_D4.log 2>&1 &
timeout 3000 sage -python R08_transport.py D 5 3 32143523 all > $L/tn_D5a.log 2>&1 &
timeout 5000 sage -python R08_transport.py A 4 2 213243212 > $L/tn_A4.log 2>&1 &
timeout 6000 sage -python R08_transport.py A 2 1 121222122 > $L/tn_A2b.log 2>&1 &
timeout 7000 sage -python R08_transport.py A 6 3 3425316423 > $L/tn_A6w3.log 2>&1 &
timeout 7000 sage -python R08_transport.py A 5 3 3214325433 > $L/tn_A5w3.log 2>&1 &
wait
