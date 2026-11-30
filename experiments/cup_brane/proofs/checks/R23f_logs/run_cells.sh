#!/bin/bash
# one cell after the other (one job), own code, GF(31991)
cd "$(dirname "$0")/.."
for S in "$@"; do sage -python R23f_cells.py 3 6 $S --json R23f_data/cells_3_6_$S.json | grep -E "RESULT|smooth at the cell|support size"; done
