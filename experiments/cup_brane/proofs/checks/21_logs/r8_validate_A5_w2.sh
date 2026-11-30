#!/bin/bash
# round 8 validation of 21_r8cup.py on the sl_6 omega_2 cup (known: 561 types, 11325 -> 4273, 21 section 11.5)
cd "$(dirname "$0")/.."
B=22_data/brane_A5_w2.json.gz
D=21_data/r8/A5_w2
sage -python 21_r8cup.py check $B --n 300 --klrw 30 &&
sage -python 21_r8cup.py decompose $B --dir $D --workers 6 &&
sage -python 21_r8cup.py types $B --dir $D --workers 6 &&
sage -python 21_r8cup.py report $B --dir $D
