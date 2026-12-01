#!/bin/sh
# 31 -- P31.6: sign determination by the degree-3 numbers, D_5 w1 (gauge-quotient enumeration for the large pairs).
cd "$(dirname "$0")"
python3 22_watch.py --mem-gb 8 --timeout 14400 --log 31_logs/signsolve_D5_w1.log -- sage -python 31_signsolve.py D5_w1 --maxbits 10 --cap 16 --gaugequot 0 --rounds 12 > /dev/null
echo done
