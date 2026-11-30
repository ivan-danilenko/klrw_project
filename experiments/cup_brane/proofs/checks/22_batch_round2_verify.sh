#!/bin/bash
# 22 Round 2 -- the whole sl_6 w3 brane, final stages only: all 155 components are read from 22_data/ckpt_A5_w3; the
# D^2 check runs with 2 workers (3 workers plus the parent reached the 12 GB limit), records the source blocks that
# passed in the checkpoint directory and skips them on a rerun.  One job under the 12 GB watchdog.
cd "$(dirname "$0")"
echo "== A5_w3 whole brane, verification (round 2) $(date)"
python3 22_watch.py --mem-gb 12 --timeout ${TIMEOUT:-28800} --log 22_logs/A5_w3_whole_r2.log -- \
  sage -python 22_brane.py A 5 3 --bound 4 --lead --workers 3 --verify-workers 2 --worker-mem-gb 2.5 --cache-entries 200000 \
  --negctrl --h0 module --checkpoint 22_data/ckpt_A5_w3 --vertex-log 22_logs/A5_w3_whole_r2_vertices.jsonl
echo "== exit $? $(date)"
