#!/bin/bash
# residual of 06 (*) with h = H+ and F = N_T^mon, for every word of 08_data/list_division9.txt (cycle-free prefix)
cd "$(dirname "$0")/.."
while read t r red w; do
  f=08_data/${t}${r}_W${red}_${w}_mon_dotted_R3.json
  until [ -f "$f" ] && grep -q "\"terms\"" "$f"; do sleep 20; done
  sleep 2
  sage -python 08_hsolve.py $t $r $red $w --residual-only 2>&1 | grep -v Warning
done < 08_data/list_division9.txt
