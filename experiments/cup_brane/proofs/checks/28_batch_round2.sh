#!/bin/bash
# 28: (1) sl_4 omega_2 unlink through klrw, brane then minimal resolution; (2) braided-complex sizes; (3) D_4 / sl_5 Ext(L, A e_u)
cd "$(dirname "$0")"
python3 22_watch.py --mem-gb 8 --timeout 3600 --log 28_logs/klrw_unlink_A3_w2_brane.log -- sage -python 28_klrw_unknot.py 26_data/kosz26_A3_w2.json 22_data/brane_A3_w2.json.gz --unlink --only brane
python3 22_watch.py --mem-gb 8 --timeout 3600 --log 28_logs/klrw_unlink_A3_w2_minres.log -- sage -python 28_klrw_unknot.py 26_data/kosz26_A3_w2.json 22_data/brane_A3_w2.json.gz --unlink --only minres
python3 22_watch.py --mem-gb 4 --timeout 1800 --log 28_logs/braidsize.log -- sage -python 28_braidsize.py 26_data/kosz26_A3_w2.json 22_data/brane_A3_w2.json.gz 26_data/kosz26L_D4_w1.json.gz 22_data/brane_D4_w1_stored.json.gz 26_data/kosz26_A4_w2.json 22_data/brane_A4_w2_canon.json.gz 26_data/kosz26_D5_w1.json 22_data/brane_D5_w1.json.gz 26_data/kosz26_A5_w2.json 22_data/brane_A5_w2.json.gz 26_data/kosz26L_A5_w3.json.gz 22_data/brane_A5_w3.json.gz 26_data/kosz26L_D5_w5.json.gz
./28_batch_ext_D4_A4.sh
echo ROUND2_DONE
