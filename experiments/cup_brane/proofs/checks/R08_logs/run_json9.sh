#!/bin/bash
# R08: transport division (own implementation) vs the stored N_T^mon (+G) for every length-9 word of 08 list_division9 with a stored file
cd "$(dirname "$0")/.."
awk 'NR%3==0' R08_logs/list_div9_files.txt > R08_logs/d9_0.txt
awk 'NR%3==1' R08_logs/list_div9_files.txt > R08_logs/d9_1.txt
awk 'NR%3==2' R08_logs/list_div9_files.txt > R08_logs/d9_2.txt
for i in 0 1 2; do
  ( while read f; do timeout 1500 sage -python R08_transport.py json $f < /dev/null 2>&1 | grep -E "RESULT|rror|    \("; done < R08_logs/d9_$i.txt ) > R08_logs/d9_$i.log &
done
wait
cat R08_logs/d9_?.log > R08_logs/json_div9.log
