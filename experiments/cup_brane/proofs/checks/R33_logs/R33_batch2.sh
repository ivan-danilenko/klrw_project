#!/bin/sh
# R33 batch 2: independent recomputation for the computed cases of 33 §7 (roots with 2 gamma <= nu), with comparison.
cd "$(dirname "$0")/.."
python3 22_watch.py --mem-gb 3 --timeout 6000 --log R33_logs/cusp_D7_w7_all.log -- python3 R33_cusp.py D 7 all --omega 7
python3 22_watch.py --mem-gb 4 --timeout 6000 --log R33_logs/cusp_D8_w8_sample.log -- python3 R33_cusp.py D 8 sample:100 --omega 8
python3 22_watch.py --mem-gb 4 --timeout 6000 --log R33_logs/cusp_E7_w7_sample.log -- python3 R33_cusp.py E 7 sample:30 --omega 7 --maxwords 600000
