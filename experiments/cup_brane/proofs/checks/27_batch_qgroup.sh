#!/bin/bash
# 27: quantum-group check (vectorised version), one case at a time under the watchdog (6 GB)
cd "$(dirname "$0")"
python3 22_watch.py --mem-gb 6 --timeout 14400 --log 27_logs/qgroup_D5_w5.log -- sage -python -u 27_qgroup_fast.py D5_w5 --env
python3 22_watch.py --mem-gb 6 --timeout 14400 --log 27_logs/qgroup_A5_w3.log -- sage -python -u 27_qgroup_fast.py A5_w3 --env
python3 22_watch.py --mem-gb 6 --timeout 14400 --log 27_logs/qgroup_D6_w1.log -- sage -python -u 27_qgroup_fast.py D6_w1 --env
