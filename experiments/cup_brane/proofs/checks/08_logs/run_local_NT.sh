#!/bin/bash
cd "$(dirname "$0")/.."
while read t r red w top name; do
  [ -z "$t" ] && continue
  sage -python 08_local.py $t $r $red $w "$top" --save $name 2>&1 | grep -v "^        (gen"
done <<LIST
A 7 4 432154326543765 6,11,12,15 A7_W4_15_piece_6-11-12-15
D 6 6 6432154326435 7,11,12,13 D6_W6_13_piece_7-11-12-13
E 6 1 13425431654234 6,12,13,14 E6_W1_14_piece_6-12-13-14
E 6 1 13425431654234 7,10,11,14 E6_W1_14_piece_7-10-11-14
E 7 7 765423143542654 8,12,14,15 E7_W7_15_piece_8-12-14-15
E 7 7 765423143542654 9,10,11,15 E7_W7_15_piece_9-10-11-15
LIST
