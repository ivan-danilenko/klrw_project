cd /Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks
for f in $(cat 13_data/list_threshold_pieces.txt); do sage -python 13_run.py piece 08_data/pieces08/$f.json; done
