#!/bin/sh
# 32: blind tests of P32.4 (canonical arrows = push-pull elements), one case at a time under the watchdog
cd "$(dirname "$0")"
for c in "$@"; do
  python3 22_watch.py --mem-gb 3 --timeout 14400 --log 32_logs/phirule_$c.log -- sage -python 32_phirule.py $c
done
