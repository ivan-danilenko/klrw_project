#!/bin/bash
# R22 -- referee's reruns, one job at a time, each under the watchdog (4 GB); outputs in R22_data/rerun, logs R22_logs
cd "$(dirname "$0")"
W="python3 22_watch.py --mem-gb 4"
stage() {
  case "$1" in
    D4w3)   $W --timeout 3600 --log R22_logs/rerun_D4_w3_r2_all.log -- sage -python R22_rerun.py D 4 3 --chains 15_data/brane_D4_w3.json --tag D4_w3_r2 --negctrl --h0 module --h0-classes all ;;
    A4c)    $W --timeout 3600 --log R22_logs/rerun_A4_w2_canon_r2_all.log -- sage -python R22_rerun.py A 4 2 --chains 15_data/brane_A4_w2_canon.json --tag A4_w2_canon_r2 --negctrl --h0 module --h0-classes all ;;
    A4d)    $W --timeout 3600 --log R22_logs/rerun_A4_w2_dump_r2_all.log -- sage -python R22_rerun.py A 4 2 --chains 15_data/brane_A4_w2.json --tag A4_w2_dump_r2 --negctrl --h0 module --h0-classes all ;;
    D4lead) $W --timeout 3600 --log R22_logs/rerun_D4_w1_r2lead.log -- sage -python R22_rerun.py D 4 1 --chains 15_data/brane_D4_w1.json --tag D4_w1_r2lead --negctrl --h0 module --lead --bound 4 ;;
    A3whole) $W --timeout 900 --log R22_logs/rerun_A3_w2_r2_whole_all.log -- sage -python R22_rerun.py A 3 2 --chains 15_data/brane_A3_w2.json --tag A3_w2_r2_whole --no-save --h0 whole --h0-classes all ;;
    loadD5w1) $W --timeout 5400 --log R22_logs/load_D5_w1_all.log -- sage -python 22_load.py 22_data/brane_D5_w1.json.gz --check all --negctrl --klrw ;;
    loadA5w2) $W --timeout 7200 --log R22_logs/load_A5_w2_all.log -- sage -python 22_load.py 22_data/brane_A5_w2.json.gz --check all --negctrl ;;
    loadA5w3s0) $W --timeout 5400 --log R22_logs/load_A5_w3_step0_all.log -- sage -python 22_load.py 22_data/brane_A5_w3_edges_1-0.json.gz --check all --negctrl ;;
    loadD4w1) $W --timeout 1800 --log R22_logs/load_D4_w1_r2_all.log -- sage -python 22_load.py 22_data/brane_D4_w1_r2.json.gz --check all --negctrl --klrw ;;
    loadA4c) $W --timeout 1800 --log R22_logs/load_A4_w2_canon_r2_all.log -- sage -python 22_load.py 22_data/brane_A4_w2_canon_r2.json.gz --check all --negctrl --klrw ;;
    *) echo "unknown stage $1" ;;
  esac
}
for s in "$@"; do
  echo "== stage $s $(date)"
  stage "$s"
  echo "== stage $s exit $? $(date)"
done
echo "BATCH DONE $(date)"
