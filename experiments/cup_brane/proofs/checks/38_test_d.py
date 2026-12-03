"""
38 -- test of Proposition 38.9 (statement (d)): which delta = 1 cosets give a zero sandwich at a complement type, and
the ratios of the non-zero ones, from the states alone (polynomial representation; no KLRW product).

Setting (35 Thm 35.2, Prop. 35.4): an arrow T1 -> T2 from a whole type T1 (state y) to a complement T2 cut from the
source state x, m_x = b_{T2} + sum_{W in S} b_W (35_data/decomp_CASE.json, 'source_summands'; only rows where every W is
whole, multiplicity 1 in degree 0).  For the delta = 1 cosets D_1..D_m: y -> x (as listed with their kappa in
35_data/arrows_CASE_p1.json, 35's own computation with the formula idempotents) and the summands W adjacent to T1
(arrow T1 -> W stored), P is the n x m matrix of coordinates of the products Phi_{y -> t_W} Phi_{t_W -> x}
(delta = 1 then delta = 0 push-pulls; t_W the stored whole state of W) in the push-pull basis {Phi_{D_i}} (38 Cor. 38.7'),
computed by the triangular system of class coefficients at the classes [d_i] (38 Lemma 38.1), at a random integer point,
and checked at a second point.  Prop. 38.9 predicts: (kappa_{D_i})_i spans ker P.
Reported: whether ker P is one-dimensional and proportional to 35's kappa; whether P is monomial (every product a
multiple of a single Phi_D); controls: (n1) kappa with one non-zero entry negated is NOT in ker P where >= 2 non-zero.

    sage -python 38_test_d.py CASE [--max N] [--seed S]
"""
import os
import sys
import time
import json
import random
import importlib
from collections import Counter
from fractions import Fraction
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R32_lib as L  # noqa: E402
P35 = importlib.import_module("35_lib")
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def main():
    from sage.all import matrix, QQ
    case = sys.argv[1]
    mx = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else None
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 38
    P0, whole = L.load_case(case)
    st = [L.parse_state(x) for x in P0["states"]]
    aset = set(tuple(a) for a in P0["arrows"])
    arr = json.load(open(os.path.join(HERE, "35_data", "arrows_%s_p1.json" % case)))["rows"]
    dec = {r["U"]: r for r in json.load(open(os.path.join(HERE, "35_data", "decomp_%s.json" % case)))["rows"]}
    rows = [r for r in arr if r["kind"] == "W->C" and len(r["cosets"]) >= 2]
    rows = [r for r in rows if all(sm["whole"] and sm["mult"] == {"0": 1} for sm in dec[r["T2"]]["source_summands"])]
    if mx and mx < len(rows):
        rows = random.Random(seed).sample(rows, mx)
    log("%s: %d W->C arrows with >= 2 delta=1 cosets and whole multiplicity-free source summands" % (case, len(rows)))
    O = P35.Ops(case, len(st[0]))
    R = O.rep
    rnd = random.Random(seed)
    c = Counter()

    def full(s, t, d):
        return O.push_pull(s, t, list(d))

    for r in rows:
        T1, T2 = r["T1"], r["T2"]
        y = L.parse_state(r["x1"])
        x = L.parse_state(r["x2"])
        assert y == st[T1]
        cos = [tuple(cc["d"]) for cc in r["cosets"]]
        kap = [Fraction(cc["kappa"]) for cc in r["cosets"]]
        m = len(cos)
        Ws = [sm["V"] for sm in dec[T2]["source_summands"] if (T1, sm["V"]) in aset]
        n = len(Ws)
        c["arrows"] += 1
        c["m - n = %d (Prop. 35.4(a) predicts 1)" % (m - n)] += 1
        basis = [R.sym(full(y, x, d), y) for d in cos]
        prods = []
        for W in Ws:
            tW = st[W]
            one = [cc for cc in L.double_cosets(R.adj, y, tW) if cc["delta"] == 1]
            zero = [cc for cc in L.double_cosets(R.adj, tW, x) if cc["delta"] == 0]
            assert len(one) == 1 and len(zero) == 1, (len(one), len(zero))
            prods.append(R.sym(R.comp(full(y, tW, one[0]["d"]), full(tW, x, zero[0]["d"])), y))
        coords = []
        for trial in range(2):
            while True:
                p = [rnd.randint(-10 ** 5, 10 ** 5) for _ in range(len(y))]
                try:
                    N = matrix(QQ, [[QQ(L.qev(basis[j].get(cos[i], R.zero), p)) for j in range(m)] for i in range(m)])
                    C = [[QQ(L.qev(pr.get(cos[i], R.zero), p)) for i in range(m)] for pr in prods]
                except ZeroDivisionError:
                    continue
                if N.det() != 0:
                    break
            X = [list(N.solve_right(matrix(QQ, m, 1, Cw)).column(0)) for Cw in C]
            coords.append(X)
        if coords[0] != coords[1]:
            c["coordinates NOT constant (two points differ)"] += 1
            continue
        Pm = matrix(QQ, coords[0]) if n else matrix(QQ, 0, m)
        K = Pm.right_kernel()
        kv = matrix(QQ, [[QQ(v) for v in kap]])
        ok = K.dimension() == 1 and (Pm * kv.transpose()).is_zero()
        c["ker P one-dimensional and spanned by 35's kappa: %s" % ("yes" if ok else "NO")] += 1
        mono = all(sum(1 for v in row if v != 0) == 1 for row in coords[0])
        c["P monomial (each product = multiple of one Phi_D): %s" % ("yes" if mono else "no")] += 1
        nz = [i for i in range(m) if kap[i] != 0]
        if len(nz) >= 2:
            kap2 = list(kap)
            kap2[nz[0]] = -kap2[nz[0]]
            bad = (Pm * matrix(QQ, [[QQ(v) for v in kap2]]).transpose()).is_zero()
            c["control (n1) one non-zero kappa negated: %s" % ("NOT detected" if bad else "detected")] += 1
        vals = sorted(set(str(v) for row in coords[0] for v in row))
        c["entries of P: %s" % ",".join(vals)] += 1
    log("RESULT %s" % case)
    for k, v in sorted(c.items()):
        log("   %s: %d" % (k, v))


if __name__ == "__main__":
    main()
