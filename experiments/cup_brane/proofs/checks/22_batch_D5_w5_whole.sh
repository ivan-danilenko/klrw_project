#!/bin/bash
# 22 -- the whole D_5 w5 brane (16 envelopes x 1024 vertices; colour three times in a stack), resumable: every finished
# component is checkpointed in 22_data/ckpt_D5_w5 and the D^2 check records the source blocks that passed; a rerun of
# this script continues.  First attempt (2 workers) was killed at 12 GB after 2692 s with no component finished: one
# worker alone reaches 6 GB on a first-order pair.  Hence 1 worker (WORKERS from the environment).  12 GB watchdog.
cd "$(dirname "$0")"
echo "== D5_w5 whole brane $(date)"
python3 22_watch.py --mem-gb 12 --timeout ${TIMEOUT:-72000} --log 22_logs/D5_w5_whole.log -- \
  sage -python 22_brane.py D 5 5 --bound 4 --lead --workers ${WORKERS:-1} --verify-workers 2 --worker-mem-gb 2.5 --cache-entries 200000 \
  --negctrl --h0 module --checkpoint 22_data/ckpt_D5_w5 --vertex-log 22_logs/D5_w5_whole_vertices.jsonl
echo "== exit $? $(date)"
