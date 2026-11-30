#!/bin/bash
# 26 round 2, main queue: every job that can exceed ~1 GB runs alone, in this order, under the watchdog.
cd "$(dirname "$0")"
while pgrep -f 26_batch_koszul4.sh > /dev/null; do sleep 30; done        # D_5 w5 Laurent complex first
python3 26_typesjson.py D5_w5 > 26_logs/typesjson_D5_w5.log 2>&1
python3 22_watch.py --mem-gb 8 --timeout 14400 --log 26_logs/canonfast_D6_w6.log -- python3 26_canon_fast.py D6_w6 --threads 2
python3 22_watch.py --mem-gb 8 --timeout 7200 --log 26_logs/f4_D6_w6.log -- python3 26_f4.py D6_w6 --types canonfast --threads 2
fib() {  # case file log args...
  c=$1; f=$2; lg=$3; shift 3
  python3 22_watch.py --mem-gb 6 --timeout 21600 --log 26_logs/$lg.log -- sage -python 26_fibre.py $c $f "$@"
}
fib D5_w1 26_data/kosz26_D5_w1.json.gz fibre_D5_w1 --states cup+random:4 --seed 1 --neg
fib A5_w2 26_data/kosz26_A5_w2.json.gz fibre_A5_w2 --states cup+random:4 --ncup 3 --seed 1 --neg
fib A5_w3 26_data/kosz26L_A5_w3.json.gz fibre_A5_w3 --states cup+random:1 --ncup 1 --seed 1 --neg
python3 22_watch.py --mem-gb 8 --timeout 14400 --log 26_logs/canonfast_E6_w1.log -- python3 26_canon_fast.py E6_w1 --threads 2
python3 22_watch.py --mem-gb 8 --timeout 21600 --log 26_logs/canonfast_A7_w4.log -- python3 26_canon_fast.py A7_w4 --threads 2
