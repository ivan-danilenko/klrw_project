#!/bin/sh
# R33 batch 1: independent cuspidal characters vs 33's, all orders (D_6 all roots, E_6 all roots).
cd "$(dirname "$0")/.."
python3 22_watch.py --mem-gb 4 --timeout 3000 --log R33_logs/cusp_D6_all.log -- python3 R33_cusp.py D 6 all --mmax 3
python3 22_watch.py --mem-gb 6 --timeout 9000 --log R33_logs/cusp_E6_all.log -- python3 R33_cusp.py E 6 all --mmax 2
