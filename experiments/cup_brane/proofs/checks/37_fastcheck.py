"""
37 -- validation of the fast pure-Python evaluation (37_lib.FastMove / fast_path_components) against the Sage operators
of R32_lib (validated against klrw in R32 §2.0): for every whole pair with inversion-free delta=2 cosets and inversion-free
moves, the components c_D(U) and c_D(Psi_D) at one common integer point, fast vs Sage; and the formula idempotent g
(37_lib.gdiv) vs the stored g_json at every type (operators on V_s).

    sage -python 37_fastcheck.py CASE [--max N]
"""
import os, sys, time, random, importlib
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("37_lib")
RL = L.RL
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


case = sys.argv[1]
mx = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else 10 ** 9
C = L.Case(case, need_rel=False)
R = C.R
st = Counter()
for X in range(C.n):
    if C.whole[X]:
        st["g formula == stored g" if R.equal(C.G(X), C.G(X, stored=True)) else "g formula != stored g"] += 1
rnd = random.Random(7)
# Rep2.sub (exponent permutation) against R32_lib's Rep.sub (evaluation), on coefficients of arrow operators
nsub = 0
for (T, U) in C.arrows[:400]:
    if not (C.whole[T] and C.whole[U]):
        continue
    for k, c in list(C.phi(T, U, how="word").items())[:3]:
        pi = list(range(R.L))
        rnd.shuffle(pi)
        pi = tuple(pi)
        st["Rep2.sub == R32_lib Rep.sub" if R.sub(c, pi) == RL.Rep.sub(R, c, pi) else "Rep2.sub MISMATCH"] += 1
# phi by the closed formula == phi by words (inversion-free arrows) -- a re-check of 32 Prop. 32.4(a) with this code
for (T, U) in C.arrows[:400]:
    if C.whole[T] and C.whole[U] and C.move(T, U).ncc == 0:
        st["phi formula == phi words" if R.equal(C.phi(T, U, "formula"), C.phi(T, U, "word")) else "phi formula != words"] += 1
P = C.pairs()
done = 0
for (T, V), Us in sorted(P.items()):
    if done >= mx:
        break
    if not (C.whole[T] and C.whole[V] and all(C.whole[U] for U in Us)):
        continue
    s, v = C.st[T], C.st[V]
    D2 = L.Cosets(C.adj, s, v).delta2()
    if not D2:
        continue
    fD = [L.FastMove(C.adj, s, v, c["d"]) for c in D2]
    if any(f.ncc for f in fD) or any(C.move(T, U).ncc or C.move(U, V).ncc for U in Us):
        continue
    done += 1
    keys = [tuple(c["d"]) for c in D2]
    p = rnd.sample(range(1, 10 ** 6), len(s))
    for f, c in zip(fD, D2):
        sage_v = L.ev(C.psi(c, T, V)[0][tuple(c["d"])], p)
        st["c_D(Psi_D): fast == sage" if sage_v == L.term_value(f.id_term[1], f.id_term[2], p) else "c_D(Psi_D) MISMATCH"] += 1
    for U in Us:
        m1 = L.FastMove(C.adj, s, C.st[U], C.move(T, U).d)
        m2 = L.FastMove(C.adj, C.st[U], v, C.move(U, V).d)
        fc = L.fast_path_components(m1, m2, keys, [p])
        op = C.path(T, U, V)
        pa = C.path_at(T, U, V, keys)
        for kk in keys:
            st["path_at == path (component)" if pa.get(kk, R.zero) == op.get(kk, R.zero) else "path_at MISMATCH"] += 1
            st["c_D(U): fast == sage" if fc[kk][0] == L.ev(op.get(kk, R.zero), p) else "c_D(U) MISMATCH"] += 1
log("RESULT %s (%d pairs):" % (case, done))
for k, v in sorted(st.items()):
    log("   %s: %d" % (k, v))
