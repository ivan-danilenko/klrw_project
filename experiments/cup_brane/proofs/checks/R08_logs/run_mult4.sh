#!/bin/bash
# R08: (1) own transport implementation on all 93 classes of 11_data/list_A2_len7_mult4.txt, every step;
#      (2) the authors' 11_transport.py check on the 33 classes missing from their log.
cd "$(dirname "$0")/.."
awk 'NR%3==0' 11_data/list_A2_len7_mult4.txt > R08_logs/m4part_0.txt
awk 'NR%3==1' 11_data/list_A2_len7_mult4.txt > R08_logs/m4part_1.txt
awk 'NR%3==2' 11_data/list_A2_len7_mult4.txt > R08_logs/m4part_2.txt
awk 'NR%2==0' R08_logs/list_A2_len7_mult4_missing.txt > R08_logs/m4miss_0.txt
awk 'NR%2==1' R08_logs/list_A2_len7_mult4_missing.txt > R08_logs/m4miss_1.txt
for i in 0 1 2; do
  ( while read t r red w; do timeout 900 sage -python R08_transport.py $t $r $red $w all < /dev/null 2>&1 | grep -E "RESULT|Error|error"; done < R08_logs/m4part_$i.txt ) > R08_logs/m4part_$i.log &
done
for i in 0 1; do
  ( while read t r red w; do timeout 1200 sage -python 11_transport.py check $t $r $red $w < /dev/null 2>&1 | grep -v Warn; done < R08_logs/m4miss_$i.txt ) > R08_logs/m4miss_$i.log &
done
wait
cat R08_logs/m4part_?.log > R08_logs/transport_own_A2_len7_mult4.log
cat R08_logs/m4miss_?.log > R08_logs/transport_check_A2_len7_mult4_rest.log
