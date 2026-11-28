#!/bin/bash
# residual of 06 (*) with h = H+' (08_hplus2.py) and F = N_T^mon, all words of 08_data/list_division.txt and list_division9.txt
cd "$(dirname "$0")/.."
cat 08_data/list_division.txt 08_data/list_division9.txt | while read t r red w; do
  f=08_data/${t}${r}_W${red}_${w}_mon_dotted_R3.json
  [ -f "$f" ] || continue
  sage -python 08_hplus2.py $t $r $red $w --residual-only 2>&1 | grep -E "residual of|member of"
done
