#!/bin/bash
# 26 round 2: exactness at sampled states (fibre criterion, 26_fibre.py) under the watchdog.  The negative control (one
# component doubled) is evaluated in the same run at every tested state (--neg; products reused).
# D_5 w1 and sl_6 w2 as light jobs (1 GB cap) right away; sl_6 w3 (complement idempotents: larger) waits until the
# Laurent Koszul batch (26_batch_koszul4.sh, the heavy job) has finished.
cd "$(dirname "$0")"
fib() {  # memcap case file log args...
  m=$1; c=$2; f=$3; lg=$4; shift 4
  python3 22_watch.py --mem-gb $m --timeout 14400 --log 26_logs/$lg.log -- sage -python 26_fibre.py $c $f "$@"
}
fib 1 D5_w1 26_data/kosz26_D5_w1.json.gz fibre_D5_w1 --states cup+random:4 --seed 1 --neg
fib 1 A5_w2 26_data/kosz26_A5_w2.json.gz fibre_A5_w2 --states cup+random:4 --ncup 3 --seed 1 --neg
while pgrep -f 26_batch_koszul4.sh > /dev/null; do sleep 30; done
fib 6 A5_w3 26_data/kosz26L_A5_w3.json.gz fibre_A5_w3 --states cup+random:1 --ncup 1 --seed 1 --neg
