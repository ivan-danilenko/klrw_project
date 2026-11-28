#!/bin/bash
# H+ division (06) vs N_T^mon for every word of 08_data/list_division.txt (cycle-free prefix)
cd "$(dirname "$0")/.."
while read t r red w; do
  f=08_data/${t}${r}_W${red}_${w}_mon_dotted_R3.json
  until [ -f "$f" ]; do sleep 20; done
  sage -python 08_division.py $t $r $red $w plus 2>&1 | grep -v "^        "
done < 08_data/list_division.txt
