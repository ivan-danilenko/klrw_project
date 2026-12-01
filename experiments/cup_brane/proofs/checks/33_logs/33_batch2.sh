#!/bin/sh
# 33 batch 2: the minuscule cases beyond Prop. 33.11, every order (or a sample); light jobs, sequential, under the watchdog
cd "$(dirname "$0")/.."
python3 22_watch.py --mem-gb 3 --timeout 7200 --log 33_logs/min_D7_w7_all.log -- python3 33_minuscule.py D 7 7 all
python3 22_watch.py --mem-gb 3 --timeout 7200 --log 33_logs/min_E7_w7_all.log -- python3 33_minuscule.py E 7 7 all
python3 22_watch.py --mem-gb 3 --timeout 7200 --log 33_logs/min_D8_w8_all.log -- python3 33_minuscule.py D 8 8 all
python3 22_watch.py --mem-gb 3 --timeout 7200 --log 33_logs/min_D9_w9_sample.log -- python3 33_minuscule.py D 9 9 sample 20000
python3 22_watch.py --mem-gb 3 --timeout 7200 --log 33_logs/min_D10_w10_sample.log -- python3 33_minuscule.py D 10 10 sample 5000
echo BATCH2 DONE
