#!/bin/sh
# 32: blind tests of P32.1-P32.3 (localization rule), one case at a time under the watchdog
cd "$(dirname "$0")"
for c in "$@"; do
  python3 22_watch.py --mem-gb 6 --timeout 10800 --log 32_logs/locrule_$c.log -- sage -python 32_locrule.py $c
done
