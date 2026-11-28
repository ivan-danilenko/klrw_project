#!/bin/bash
# generator (rule H) vs the stored monotone N_T, for every 08_data/*_mon_dotted_R3.json
cd "$(dirname "$0")/.."
for f in 08_data/*_mon_dotted_R3.json; do
  sage -python 08_gen.py compare "$f" 2>&1 | grep -v "^    "
done
