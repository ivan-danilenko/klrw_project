#!/bin/bash
# 26 round 3: D_6 w6 terms, levels h <= N + 1 = 16, checkpointed after every level and resumed automatically
# (replaces 26_batch_d6terms.sh, stopped 06:45 while waiting; identical except that the main queue is 26_batch_round3.sh).
# While the main queue is alive this runs as a light job (1 GB cap); if it is killed for memory it waits for the main
# queue to end and resumes alone with an 8 GB cap.
#   manual resume:  python3 22_watch.py --mem-gb 8 --timeout 172800 --log 26_logs/thresh_D6_w6.log -- \
#                   python3 26_thresh.py D6_w6 --hmax 16 --types canonfast --threads 3 --out 26_data/terms_D6_w6.json.gz --resume
cd "$(dirname "$0")"
until [ -f 26_data/canonfast_D6_w6.json.gz ] && ! pgrep -f "26_f4.py D6_w6|26_canon_fast.py D6_w6" > /dev/null; do sleep 30; done
until [ -f 26_data/terms_D6_w6.json.gz ]; do
  if pgrep -f 26_batch_round3.sh > /dev/null; then cap=1; else cap=8; fi
  python3 22_watch.py --mem-gb $cap --timeout 172800 --log 26_logs/thresh_D6_w6.log -- \
    python3 26_thresh.py D6_w6 --hmax 16 --types canonfast --threads 3 --out 26_data/terms_D6_w6.json.gz --resume
  rc=$?
  [ $rc -eq 0 ] && break
  [ $rc -ne 137 ] && break
  while pgrep -f 26_batch_round3.sh > /dev/null; do sleep 60; done
done
