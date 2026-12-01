#!/bin/sh
# R29: sequential batch (one job at a time, each under the watchdog)
cd "$(dirname "$0")"
python3 22_watch.py --mem-gb 3 --timeout 3600 --log R29_logs/lead_A5_w3_reversed.log -- python3 R29_lead.py A5_w3 26_data/canonfast_A5_w3.json.gz reversed --nogood
python3 22_watch.py --mem-gb 3 --timeout 3600 --log R29_logs/lead_A5_w3_31524.log -- python3 R29_lead.py A5_w3 26_data/canonfast_A5_w3.json.gz 3,1,5,2,4
python3 22_watch.py --mem-gb 3 --timeout 3600 --log R29_logs/coverrow_A5_w3.log -- python3 R29_coverrow.py A5_w3 26_data/canonfast_A5_w3.json.gz 832
python3 22_watch.py --mem-gb 3 --timeout 3600 --log R29_logs/coverrow_D5_w5.log -- python3 R29_coverrow.py D5_w5 26_data/canonfast_D5_w5.json.gz 1312
python3 22_watch.py --mem-gb 4 --timeout 7200 --log R29_logs/coverrow_D6_w6.log -- python3 R29_coverrow.py D6_w6 29_data/types_D6_w6.json.gz 32805 17033
echo BATCH1 DONE
