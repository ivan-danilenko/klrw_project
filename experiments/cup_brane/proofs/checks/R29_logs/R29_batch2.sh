#!/bin/sh
# R29: second sequential batch; waits for batch 1 (one heavy job of mine at a time, each under the watchdog)
cd "$(dirname "$0")"
until grep -q "BATCH1 DONE" R29_logs/batch1.out 2>/dev/null; do sleep 5; done
python3 22_watch.py --mem-gb 4 --timeout 7200 --log R29_logs/h2_D6_w6.log -- python3 R29_h2.py
python3 22_watch.py --mem-gb 4 --timeout 7200 --log R29_logs/distinct_D6_w6.log -- python3 R29_distinct.py D6_w6 29_data/types_D6_w6.json.gz 12 8
python3 22_watch.py --mem-gb 6 --timeout 7200 --log R29_logs/qimage_D6_w6_15656.log -- python3 R29_qimage.py D6_w6 29_data/types_D6_w6.json.gz 1+5+6+5+6 --terms 29_data/terms_D6_w6.json.gz.partial.gz
echo BATCH2 DONE
