#!/bin/bash
cd "$(dirname "$0")/.."
for S in 12 13 14 23 24 34; do sage -python R23f_cells.py 2 4 $S --json R23f_data/cells_2_4_$S.json | grep RESULT -A1; done
for S in 12 13 14 15 23 24 25 34 35 45; do sage -python R23f_cells.py 2 5 $S --json R23f_data/cells_2_5_$S.json | grep RESULT -A1; done
