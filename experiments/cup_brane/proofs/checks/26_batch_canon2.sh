#!/bin/bash
# 26 round 2: completions (Algorithm 26.9') for E_6 w1 and sl_8 w4 after D_6 w6's; light jobs (1 GB cap), one at a time.
cd "$(dirname "$0")"
while pgrep -f "26_canon_fast.py D6_w6" > /dev/null; do sleep 20; done
python3 22_watch.py --mem-gb 1 --timeout 14400 --log 26_logs/canonfast_E6_w1.log -- python3 26_canon_fast.py E6_w1 --threads 2
python3 22_watch.py --mem-gb 1 --timeout 21600 --log 26_logs/canonfast_A7_w4.log -- python3 26_canon_fast.py A7_w4 --threads 2
