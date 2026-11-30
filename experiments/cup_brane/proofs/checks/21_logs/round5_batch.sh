#!/bin/zsh
cd /Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks
python3 22_watch.py --mem-gb 12 --timeout 5400 --log 21_logs/cert_A5_w2_s23.log -- sage -python 21_probe.py brane22 22_data/brane_A5_w2.json.gz --probes near --near2 --cert --seed 23 --p 134217689 --check 20 --workers 5 --json 21_data/cert_A5_w2_s23.json
python3 22_watch.py --mem-gb 12 --timeout 7200 --log 21_logs/cert_D5_w5_532143253.log -- sage -python 21_probe.py env D 5 5 532143253 --probes near --near2 --cert --check 30 --workers 5 --json 21_data/cert_D5_w5_532143253.json
python3 22_watch.py --mem-gb 12 --timeout 9000 --log 21_logs/cert_A5_w3_321432543_s23.log -- sage -python 21_probe.py env A 5 3 321432543 --probes near --near2 --cert --seed 23 --p 134217689 --check 20 --workers 5 --json 21_data/cert_A5_w3_321432543_s23.json
