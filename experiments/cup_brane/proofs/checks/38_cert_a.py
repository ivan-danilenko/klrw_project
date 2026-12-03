"""
38 -- direct certificate of P32.2 (identity components injective on B_2(T,T)) at given whole states, including states of
the threshold cases where 38's first hypotheses (HR), (HC) fail (Theorem 38.4 needs only (HI)).

For a whole state s: the basis of Theorem 38.2, {e_1(R)} u {Psi_D : delta(D) = 2} (Psi_D = g_s psi_d psi_{w_D} g_s,
bubble-sort words, g_s the divided-power idempotent of 35_lib.Ops.gdiv), the identity components of their operators on
M_s (R32_lib, parameters 1), exact evaluation at random integer points; certificate: rank = #runs + #{delta = 2}
(32 Lemma 32.0); rank <= dim always (the identity components of dim elements), so equality certifies injectivity.
R32_lib.CT is extended at run time for the cases it does not list (type and rank only; no file is changed).

    sage -python 38_cert_a.py CASE "STATE" ["STATE" ...]
"""
import os
import sys
import time
import random
import importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R32_lib as L  # noqa: E402
L.CT.setdefault("D6_w6", ("D", 6))
L.CT.setdefault("A6_w3", ("A", 6))
L.CT.setdefault("A7_w4", ("A", 7))
P35 = importlib.import_module("35_lib")
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def main():
    from sage.all import matrix, QQ
    case = sys.argv[1]
    rnd = random.Random(38)
    for text in sys.argv[2:]:
        s = L.parse_state(text)
        O = P35.Ops(case, len(s))
        R = O.rep
        g = O.gdiv(s)
        cands = [{R.ident: sum((R.y[p] for p in range(p0, p0 + ln)), R.zero)} for (c, p0, ln) in L.runs(s)]
        cos = [x for x in L.double_cosets(R.adj, s, s) if x["delta"] == 2]
        ninv = 0
        for x in cos:
            d = x["d"]
            if any(d[d[p]] != p for p in range(len(s))):
                ninv += 1
            w = L.block_reversal(s, d, s)
            opd, _ = R.word(s, L.bubble(d))
            opw, _ = R.word(s, L.bubble(w))
            cands.append(R.sym(R.comp(R.comp(g, opd), R.comp(opw, g)), s))
        dim = len(L.runs(s)) + len(cos)
        ids = [op.get(R.ident, R.zero) for op in cands]
        pts = []
        while len(pts) < dim + 6:
            p = [rnd.randint(-10 ** 6, 10 ** 6) for _ in range(len(s))]
            if all(f.denominator()(p) != 0 for f in ids if f):
                pts.append(p)
        M = matrix(QQ, [[QQ(L.qev(f, p)) for p in pts] for f in ids])
        rk = M.rank()
        log("%s  %s: #runs %d, delta=2 cosets %d (non-involutions %d), dim B_2 = %d; rank(Id) = %d -> certificate %s"
            % (case, text, len(L.runs(s)), len(cos), ninv, dim, rk, "HOLDS" if rk == dim else "FAILS"))


if __name__ == "__main__":
    main()
