#!/bin/bash
# 26 round 2: D_6 w6 after the completion (26_canon_fast.py): (F1)/(F4) to degree 1, then the terms level by level
# (checkpointed after every level in 26_data/terms_D6_w6.json.gz.partial.gz).  Light jobs (1 GB cap).
cd "$(dirname "$0")"
while pgrep -f "26_canon_fast.py D6_w6" > /dev/null; do sleep 20; done
[ -f 26_data/canonfast_D6_w6.json.gz ] || exit 1
python3 22_watch.py --mem-gb 1 --timeout 3600 --log 26_logs/f4_D6_w6.log -- python3 26_f4.py D6_w6 --types canonfast --threads 2
python3 22_watch.py --mem-gb 1 --timeout 36000 --log 26_logs/thresh_D6_w6.log -- python3 26_thresh.py D6_w6 --hmax 16 --types canonfast --threads 3 --out 26_data/terms_D6_w6.json.gz
