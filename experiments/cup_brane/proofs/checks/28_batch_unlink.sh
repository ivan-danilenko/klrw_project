#!/bin/bash
# 28: klrw's own Hom-to-E-brane on the brane and on the exported minimal resolution: unknot and 2-component unlink (sl_4 omega_2)
cd "$(dirname "$0")"
python3 22_watch.py --mem-gb 8 --timeout 3600 --log 28_logs/klrw_unlink_A3_w2_brane.log -- sage -python 28_klrw_unknot.py 26_data/kosz26_A3_w2.json 22_data/brane_A3_w2.json.gz --unlink --only brane
python3 22_watch.py --mem-gb 8 --timeout 3600 --log 28_logs/klrw_unlink_A3_w2_minres.log -- sage -python 28_klrw_unknot.py 26_data/kosz26_A3_w2.json 22_data/brane_A3_w2.json.gz --unlink --only minres
for c in "26_data/kosz26L_D4_w1.json.gz 22_data/brane_D4_w1_stored.json.gz D4_w1" "26_data/kosz26_A4_w2.json 22_data/brane_A4_w2_canon.json.gz A4_w2"; do
  set -- $c
  python3 22_watch.py --mem-gb 6 --timeout 1800 --log 28_logs/klrw_unknot_$3.log -- sage -python 28_klrw_unknot.py $1 $2
done
echo BATCH_DONE
