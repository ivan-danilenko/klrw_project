#!/bin/zsh
# 14: division edge vs 12's G_BC at every step whose right stack has exactly one twin of p (and a free linker)
for c in "A 3 2" "A 4 2" "D 4 1" "D 4 3" "A 5 2" "D 5 1" "A 5 3" "D 5 5"; do
  steps=$(python3 -c "
import sys, importlib
sys.path.insert(0,'.')
WD=importlib.import_module('14_words')
P, st = WD.step_words(*'$c'.split()[:1], *[int(x) for x in '$c'.split()[1:]])
out=[]
for r in st:
    w=[int(ch) for ch in r['rword']]
    if sum(1 for x in w[:-1] if x==w[-1])==1: out.append(str(r['step']))
print(' '.join(out))
")
  for s in ${=steps}; do
    timeout 1800 python3 14_cmp_edge.py ${=c} $s 2>&1 | grep -E "terms:|Error|Assertion" | head -2
  done
done
