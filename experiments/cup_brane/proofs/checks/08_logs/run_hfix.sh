#!/bin/bash
# the missing homotopy terms (dh, restricted to components near the residual) for the H+ failures
cd "$(dirname "$0")/.."
for spec in "1 12212322" "1 12221322" "1 12232122" "1 12321322" "2 21212211" "1 12212122" "1 12221122" "2 21112211" "2 21121211"; do
  set -- $spec
  sage -python 08_hsolve.py A 3 $1 $2 --auto 2>&1 | grep -v Warning
done
