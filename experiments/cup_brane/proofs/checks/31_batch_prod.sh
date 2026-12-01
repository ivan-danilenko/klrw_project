#!/bin/sh
# 31 -- products of 2-paths (Laurent) for the whole-type cases without stored product files; one job at a time.
cd "$(dirname "$0")"
python3 22_watch.py --mem-gb 4 --timeout 1800 --log 31_logs/prod_A4_w2.log -- sage -python 31_prod.py A4_w2 --part 0 1
for k in 0 1; do
  python3 22_watch.py --mem-gb 6 --timeout 3600 --log 31_logs/prod_D5_w1_p$k.log -- sage -python 31_prod.py D5_w1 --part $k 2
done
for k in 0 1; do
  python3 22_watch.py --mem-gb 6 --timeout 3600 --log 31_logs/prod_A5_w2_p$k.log -- sage -python 31_prod.py A5_w2 --part $k 2
done
echo done
