"""
37 -- scope counts (no relation and no coordinate is computed or read): for a case, the pairs T != V joined by 2-paths,
the whole pairs (T, V and every middle whole), and among those: b = 0, the fast pairs (every delta=2 coset and both
moves of every 2-path inversion-free), and the rest; also the number of 2-paths.

    sage -python 37_scope.py CASE
"""
import os, sys, time, importlib
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("37_lib")
T0 = time.time()
case = sys.argv[1]
C = L.Case(case, need_rel=False)
P = C.pairs()
st = Counter()
npaths = Counter()
for (T, V), Us in P.items():
    st["pairs T != V"] += 1
    npaths["2-paths T != V"] += len(Us)
    if not (C.whole[T] and C.whole[V] and all(C.whole[U] for U in Us)):
        st["pairs with a complement type"] += 1
        npaths["2-paths of pairs with a complement type"] += len(Us)
        continue
    st["whole pairs"] += 1
    npaths["2-paths of whole pairs"] += len(Us)
    D2 = L.Cosets(C.adj, C.st[T], C.st[V]).delta2()
    if not D2:
        st["whole pairs with b = 0"] += 1
        continue
    inv = any(L.make_move(C.R, C.st[T], C.st[V], c["d"]).ncc for c in D2)
    invm = any(C.move(T, U).ncc or C.move(U, V).ncc for U in Us)
    st["whole pairs, b > 0, fast (no inversion anywhere)" if not (inv or invm) else
       "whole pairs, b > 0, slow (inversion in a delta2 coset or a move)"] += 1
print("%s (%.0f s):" % (case, time.time() - T0))
for k, v in sorted(st.items()):
    print("   %s: %d" % (k, v))
for k, v in sorted(npaths.items()):
    print("   %s: %d" % (k, v))
