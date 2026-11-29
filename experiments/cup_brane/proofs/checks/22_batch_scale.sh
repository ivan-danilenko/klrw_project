#!/bin/bash
# 22 -- scale runs (Task B), one job at a time, each under the watchdog (12 GB resident for the whole process tree).
# Usage: ./22_batch_scale.sh STAGE...   (stages below; default: all in order)
cd "$(dirname "$0")"
W="python3 22_watch.py --mem-gb 12"
stage() {
  case "$1" in
    braid_A3w2)  $W --timeout 2400 --log 22_logs/klrw_ops_A3_w2.log -- sage -python 22_klrw_ops.py 22_data/brane_A3_w2.json.gz --braid ;;
    braid_A3w2_glue) $W --timeout 2400 --log 22_logs/klrw_ops_A3_w2_glue.log -- sage -python 22_klrw_ops.py 22_data/brane_A3_w2.json.gz --braid --glue=../../glue/data/A3_w2.json ;;
    step0_A5w3)  $W --timeout 5400 --log 22_logs/A5_w3_step0.log -- sage -python 22_brane.py A 5 3 --edges "1->0" --bound 4 --workers 3 --worker-mem-gb 2.2 ;;
    step0_D5w5)  $W --timeout 7200 --log 22_logs/D5_w5_step0.log -- sage -python 22_brane.py D 5 5 --edges "1->0" --bound 4 --workers 3 --worker-mem-gb 2.2 ;;
    D5w1)        $W --timeout 7200 --log 22_logs/D5_w1.log -- sage -python 22_brane.py D 5 1 --workers 3 --worker-mem-gb 2.2 --bound 4 --negctrl --h0 module ;;
    load_A5w2)   $W --timeout 3600 --log 22_logs/load_A5_w2.log -- sage -python 22_load.py 22_data/brane_A5_w2.json.gz --check 48 --negctrl ;;
    load_D5w1)   $W --timeout 3600 --log 22_logs/load_D5_w1.log -- sage -python 22_load.py 22_data/brane_D5_w1.json.gz --check 48 --negctrl ;;
    first_A5w3)  $W --timeout 7200 --log 22_logs/A5_w3_order1.log -- sage -python 22_brane.py A 5 3 --max-order 1 --workers 3 --worker-mem-gb 2.2 --bound 4 ;;
    piece_D6w1)  $W --timeout 5400 --log 22_logs/D6_w1_piece.log -- sage -python 22_brane.py D 6 1 --piece 5 --workers 3 --worker-mem-gb 2.2 --bound 4 ;;
    piece_A6w2)  $W --timeout 5400 --log 22_logs/A6_w2_piece.log -- sage -python 22_brane.py A 6 2 --piece 5 --workers 3 --worker-mem-gb 2.2 --bound 4 ;;
    piece_D5w5)  $W --timeout 5400 --log 22_logs/D5_w5_piece.log -- sage -python 22_brane.py D 5 5 --piece 5 --workers 3 --worker-mem-gb 2.2 --bound 4 ;;
    fstep0_D5w5) $W --timeout 7200 --log 22_logs/D5_w5_step0_formal.log -- sage -python 22_brane.py D 5 5 --edges "1->0" --formal min:22_data/brane_D5_w5_edges_1-0.json.gz --workers 3 --worker-mem-gb 2.2 ;;
    fstep0_A5w3) $W --timeout 5400 --log 22_logs/A5_w3_step0_formal.log -- sage -python 22_brane.py A 5 3 --edges "1->0" --formal min:22_data/brane_A5_w3_edges_1-0.json.gz --workers 3 --worker-mem-gb 2.2 ;;
    formal_D4w1) $W --timeout 3600 --log 22_logs/D4_w1_formal.log -- sage -python 22_brane.py D 4 1 --chains 15_data/brane_D4_w1.json --tag D4_w1_stored --formal min:22_data/brane_D4_w1_stored.json.gz --negctrl --h0 module ;;
    formal_A4w2c) $W --timeout 3600 --log 22_logs/A4_w2_canon_formal.log -- sage -python 22_brane.py A 4 2 --chains 15_data/brane_A4_w2_canon.json --tag A4_w2_canon --formal min:22_data/brane_A4_w2_canon.json.gz --negctrl --h0 module ;;
    formal_D5w1) $W --timeout 7200 --log 22_logs/D5_w1_formal.log -- sage -python 22_brane.py D 5 1 --formal min:22_data/brane_D5_w1.json.gz --workers 3 --worker-mem-gb 2.2 --negctrl --h0 module ;;
    formal_A5w2) $W --timeout 7200 --log 22_logs/A5_w2_formal.log -- sage -python 22_brane.py A 5 2 --formal min:22_data/brane_A5_w2.json.gz --workers 3 --worker-mem-gb 2.2 --negctrl --h0 module ;;
    piece_E6w1)  $W --timeout 3600 --log 22_logs/E6_w1_piece.log -- sage -python 22_brane.py E 6 1 --levels 3:4 --piece 5 --bound 4 ;;
    piece_A7w4)  $W --timeout 3600 --log 22_logs/A7_w4_piece.log -- sage -python 22_brane.py A 7 4 --levels 2:3 --piece 4 --bound 4 ;;
    *) echo "unknown stage $1" ;;
  esac
}
if [ $# -eq 0 ]; then
  set -- braid_A3w2 step0_D5w5 fstep0_D5w5 step0_A5w3 fstep0_A5w3 D5w1 load_A5w2 piece_D6w1 piece_A6w2 piece_D5w5 piece_E6w1 piece_A7w4 braid_A3w2_glue formal_D5w1 load_D5w1 formal_A5w2 first_A5w3
fi
for s in "$@"; do
  echo "== stage $s $(date)"
  stage "$s"
  echo "== stage $s exit $? $(date)"
done
echo "BATCH DONE $(date)"
