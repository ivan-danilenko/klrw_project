#!/bin/bash
# 18 round 3 -- (Div)_Y (Rule D) and (Div)_X (Rule X') on every class-B word (family F1) of the small cases
cd "$(dirname "$0")"
LOG=18_logs/div_F1.log
echo "# 18_zeh.py div: (Div)_Y with 16's Rule D, (Div)_X with Rule X', every class-B word" > $LOG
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
    timeout 900 sage -python 18_zeh.py $1 $2 $red $wd div 2>&1 | grep DIV >> $LOG || echo "  $wd red $red: timeout/error" >> $LOG
  done
done
echo "# done" >> $LOG
