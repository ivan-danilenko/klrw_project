#!/bin/sh
# 34: C' mod q^4 from the states (products-free input), all seven cases, one after the other, under the watchdog.
# Run from experiments/cup_brane:   sh proofs/checks/34_batch_cartan.sh
for c in A3_w2 A4_w2 D4_w1 D5_w1 A5_w2 A5_w3 D5_w5; do
  if [ -f proofs/checks/34_data/cartan_$c.json.gz ]; then echo "skip $c"; continue; fi
  python3 proofs/checks/22_watch.py --mem-gb 3 --timeout 7200 --log proofs/checks/34_logs/cartan_$c.log -- python3 proofs/checks/34_cartan.py $c
done
