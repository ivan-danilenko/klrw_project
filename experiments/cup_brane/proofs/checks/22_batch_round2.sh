#!/bin/bash
# 22 Round 2 -- the whole sl_6 w3 brane, resumable: every finished component is checkpointed in 22_data/ckpt_A5_w3 and
# reused by a rerun of this script (same command).  One job under the 12 GB watchdog; TIMEOUT (s) from the environment.
cd "$(dirname "$0")"
echo "== A5_w3 whole brane (round 2) $(date)"
python3 22_watch.py --mem-gb 12 --timeout ${TIMEOUT:-14400} --log 22_logs/A5_w3_whole_r2.log -- \
  sage -python 22_brane.py A 5 3 --bound 4 --lead --workers 3 --worker-mem-gb 2.5 --cache-entries 200000 \
  --negctrl --h0 module --checkpoint 22_data/ckpt_A5_w3 --vertex-log 22_logs/A5_w3_whole_r2_vertices.jsonl
echo "== exit $? $(date)"
