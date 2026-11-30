#!/bin/bash
# F22 (fixer of R22), Part B -- exactness of the whole branes at every state class (22_pipeline.md, Round 3).
# One job at a time, each under the watchdog (8 GB).  Logs F22_logs/, data F22_data/.
#   bash F22_batch_b.sh [h3|small|big|rand|all]
cd "$(dirname "$0")"
W="python3 22_watch.py --mem-gb 8"
what=${1:-all}
WHOLE="A2_w1 A3_w2 A3_w2_r2 A3_w2_r2lead A3_w2_stored A3_w2_formal_min A4_w2_canon A4_w2_canon_r2 A4_w2_canon_formal_min A4_w2_dump A4_w2_dump_r2 D4_w1_r2 D4_w1_r2lead D4_w1_stored D4_w1_stored_formal_min D4_w3_r2 D4_w3_stored D5_w1 A5_w2 A5_w3"
if [ "$what" = "h3" ] || [ "$what" = "all" ]; then
  for t in $WHOLE; do
    for s in one rand; do
      [ -f F22_logs/h3_${t}_$s.log ] && grep -q "H3 ESTABLISHED" F22_logs/h3_${t}_$s.log && continue
      $W --timeout 3600 --log F22_logs/h3_${t}_$s.log -- sage -python F22_h3.py 22_data/brane_$t.json.gz --spec $s --seed 1
    done
  done
  for t in D4_w1_r2 D4_w3_r2 A4_w2_canon_r2 A4_w2_dump_r2; do      # negative controls on real data (Q[r,t,u])
    $W --timeout 3600 --log F22_logs/h3_${t}_formal.log -- sage -python F22_h3.py 22_data/brane_$t.json.gz --spec formal --skip-separation
  done
fi
if [ "$what" = "small" ] || [ "$what" = "all" ]; then
  for t in A2_w1 A3_w2 A3_w2_stored A3_w2_formal_min A4_w2_canon A4_w2_canon_formal_min A4_w2_dump D4_w1_stored D4_w1_stored_formal_min D4_w1_r2lead D4_w3_stored D4_w1_r2 D4_w3_r2 A4_w2_canon_r2 A4_w2_dump_r2; do
    $W --timeout 7200 --log F22_logs/modcx_${t}_one.log -- sage -python F22_modcx.py 22_data/brane_$t.json.gz --spec one --negctrl
  done
fi
if [ "$what" = "big" ] || [ "$what" = "all" ]; then
  $W --timeout 14400 --log F22_logs/modcx_A5_w3_one_supp.log -- sage -python F22_modcx.py 22_data/brane_A5_w3.json.gz --spec one --support F22_data/h3_A5_w3_one.json --negctrl
  $W --timeout 14400 --log F22_logs/modcx_D5_w1_one.log -- sage -python F22_modcx.py 22_data/brane_D5_w1.json.gz --spec one --negctrl
  $W --timeout 21600 --log F22_logs/modcx_A5_w2_one.log -- sage -python F22_modcx.py 22_data/brane_A5_w2.json.gz --spec one --negctrl
  $W --timeout 14400 --log F22_logs/modcx_A5_w3_one_offsupp_sample.log -- sage -python F22_modcx.py 22_data/brane_A5_w3.json.gz --spec one --classes 60 --seed 3
fi
if [ "$what" = "rand" ] || [ "$what" = "all" ]; then
  for t in A3_w2_r2 D4_w1_r2 D4_w3_r2 A4_w2_canon_r2 A4_w2_dump_r2; do
    $W --timeout 7200 --log F22_logs/modcx_${t}_rand.log -- sage -python F22_modcx.py 22_data/brane_$t.json.gz --spec rand --seed 1
  done
  for t in D5_w1 A5_w2 A5_w3; do
    $W --timeout 14400 --log F22_logs/modcx_${t}_rand_supp.log -- sage -python F22_modcx.py 22_data/brane_$t.json.gz --spec rand --seed 1 --support F22_data/h3_${t}_rand.json
  done
fi
echo "F22 BATCH B ($what) DONE"
