#!/bin/bash
# 28: environment log; klrw export of the D_5 omega_1 minimal resolution (R22: the brane export died at 4 GB) and klrw's
# Hom-to-cap on it; one job at a time
cd "$(dirname "$0")"
until grep -q ROUND2_DONE 28_logs/batch_round2.out; do sleep 10; done
python3 22_watch.py --mem-gb 2 --timeout 600 --log 28_logs/env.log -- sage -python 28_env.py
python3 22_watch.py --mem-gb 8 --timeout 3600 --log 28_logs/klrw_export_D5_w1.log -- sage -python 28_hom.py 26_data/kosz26_D5_w1.json.gz klrw_ebrane
python3 22_watch.py --mem-gb 8 --timeout 3600 --log 28_logs/klrw_export_A5_w2.log -- sage -python 28_hom.py 26_data/kosz26_A5_w2.json.gz klrw_ebrane
echo ROUND3_DONE
