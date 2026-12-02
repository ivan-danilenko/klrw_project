"""
R32 -- is there a basis of B_2(T,T) "indexed by the runs and the delta = 2 double cosets" (the brief's / STATUS's reading of
32 Lemma 32.0, whose proof gives only the dimension)?  Explicit candidates, own code: for every whole type T
  * e_1(R) g_T for every run R of s_T (multiplication operators on M_s);
  * Psi_D := g_T psi_d psi_w g_T for every self double coset D with delta(D) = 2 (d run-minimal, w = block reversal in the
    target runs, bubble-sort words -- the push-pull element of D, as Phi_TU for arrows);
check: balanced degree 2 (element degree deg psi_d + deg psi_w = 2), and rank of the identity components of all candidates
(exact evaluation at points) = dim B_2(T,T) = #runs + #{delta = 2} (Lemma 32.0).  If the identity-component rank is
smaller, the rank of the full operators is used.

    sage -python R32_basis.py CASE [--max N]
"""
import os
import sys
import time
import random
from fractions import Fraction
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R32_lib as L  # noqa: E402
from R32_rule import rank_and_kernel  # noqa: E402

T0 = time.time()


def main():
    case = sys.argv[1]
    mx = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else None
    P0, whole = L.load_case(case)
    st = [L.parse_state(x) for x in P0["states"]]
    R = L.Rep(case, len(st[0]), keep=False)
    rnd = random.Random(7)
    c = Counter()
    Ts = [T for T in range(len(st)) if whole[T]]
    if mx:
        Ts = sorted(rnd.sample(Ts, min(mx, len(Ts))))
    for T in Ts:
        s = st[T]
        g = R.from_json(s, P0["g_json"][T])
        cands = []
        for (col, p0, ln) in L.runs(s):
            cands.append({R.ident: sum((R.y[p] for p in range(p0, p0 + ln)), R.zero)})
        cos = L.double_cosets(R.adj, s, s)
        D2 = [x for x in cos if x["delta"] == 2]
        for x in D2:
            d = x["d"]
            w = L.block_reversal(s, d, s)
            dg = L.deg_perm(R.adj, s, d) + L.deg_perm(R.adj, s, w)
            c["delta=2 coset element of element degree 2" if dg == 2 else "delta=2 coset element of degree %d" % dg] += 1
            opd, _ = R.word(s, L.bubble(d))
            opw, _ = R.word(s, L.bubble(w))
            cands.append(R.sym(R.comp(R.comp(g, opd), R.comp(opw, g)), s))
        dim = len(L.runs(s)) + len(D2)
        ids = [op.get(R.ident, R.zero) for op in cands]
        pts = []
        while len(pts) < dim + 6:
            p = [rnd.randint(-10 ** 6, 10 ** 6) for _ in range(len(s))]
            if all(f.denominator()(p) != 0 for f in ids if f):
                pts.append(p)
        cols = [[Fraction(int(f.numerator()(p))) / Fraction(int(f.denominator()(p))) if f else Fraction(0) for p in pts] for f in ids]
        r, _ = rank_and_kernel(cols)
        if r == dim:
            c["basis certified by identity components"] += 1
        else:
            keys = sorted(set(k for op in cands for k in op))
            cols = []
            for op in cands:
                v = []
                for k in keys:
                    f = op.get(k, R.zero)
                    v += [Fraction(int(f.numerator()(p))) / Fraction(int(f.denominator()(p))) if f else Fraction(0) for p in pts]
                cols.append(v)
            r2, _ = rank_and_kernel(cols)
            c["basis by full operators" if r2 == dim else "NOT independent (rank %d of %d)" % (r2, dim)] += 1
    print("[%6.1fs] %s: %d whole types" % (time.time() - T0, case, len(Ts)))
    for k, v in sorted(c.items()):
        print("   %s: %d" % (k, v))


if __name__ == "__main__":
    main()
