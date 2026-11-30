#!/bin/bash
# round 8: the whole sl_6 omega_3 pipeline again at a second prime and other random parameters (21 section 13.4)
cd "$(dirname "$0")/.."
B=22_data/brane_A5_w3.json.gz
D=21_data/r8/A5_w3_p268435399_s11
sage -python 21_r8cup.py check $B --p 268435399 --seed 11 --n 10240 --klrw 40 --vbn 30 &&
sage -python 21_r8cup.py decompose $B --dir $D --p 268435399 --seed 11 --workers 6 &&
sage -python 21_r8cup.py types $B --dir $D --p 268435399 --seed 11 --workers 8 --per-shape 12 &&
sage -python 21_r8cup.py report $B --dir $D --p 268435399 --seed 11
