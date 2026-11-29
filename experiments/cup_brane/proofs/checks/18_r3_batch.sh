#!/bin/bash
# 18 round 3 -- Z = e h (and the existence of Rule D / X' data) on every family-F1 stack word (class B) of the small cases
cd "$(dirname "$0")"
LOG=18_logs/zeh_F1.log
echo "# 18_zeh.py on every class-B (family F1) stack word of sl_4..sl_7 w2, D_4 w1/w3, D_5 w1 (coverage.log)" > $LOG
for c in "A 3 2" "A 4 2" "A 5 2" "D 4 1" "D 4 3" "D 5 1" "A 6 2"; do
  set -- $c
  sage -python -c "
import sys; sys.path.insert(0,'.')
import importlib
WD=importlib.import_module('14_words'); CV=importlib.import_module('18_coverage')
P,steps=WD.step_words('$1',$2,$3)
seen=set()
for r in steps:
    for wd,red in ((r['lword'],r['kL']),(r['rword'],r['kR'])):
        if CV.classify(wd)=='B' and (wd,red) not in seen:
            seen.add((wd,red)); print(wd, red)
" 2>/dev/null | while read wd red; do
    timeout 900 sage -python 18_zeh.py $1 $2 $red $wd >> $LOG 2>&1 || echo "  $wd red $red: timeout/error" >> $LOG
  done
done
echo "# done" >> $LOG
