#!/bin/sh
cd "$(dirname "$0")"
until grep -q "BATCH2 DONE" R29_logs/batch2.out 2>/dev/null; do sleep 5; done
python3 22_watch.py --mem-gb 4 --timeout 7200 --log R29_logs/distinct_D6_w6.log -- python3 R29_distinct.py D6_w6 29_data/types_D6_w6.json.gz 12 8
echo BATCH3 DONE
