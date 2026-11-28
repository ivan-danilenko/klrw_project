#!/bin/bash
cd "$(dirname "$0")/.."
while read name t r red w n; do
  sage -python 08_pieces.py $name $t $r $red $w $n 3 2>&1 | grep -v Warning
done <<LIST
D6w6_15 D 6 6 643215432643546 2
E7w7_17 E 7 7 76542314354265431 1
LIST
