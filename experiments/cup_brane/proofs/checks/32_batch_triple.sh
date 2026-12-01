#!/bin/sh
# 32: tests on the triple-colour cases.  Heavy jobs (all products loaded, > 1 GB) strictly one after the other.
cd "$(dirname "$0")"
python3 22_watch.py --mem-gb 6 --timeout 10800 --log 32_logs/locrule_A5_w3_sample.log -- sage -python 32_locrule.py A5_w3 --sample 150
python3 22_watch.py --mem-gb 6 --timeout 10800 --log 32_logs/locrule_D5_w5_sample.log -- sage -python 32_locrule.py D5_w5 --sample 150
