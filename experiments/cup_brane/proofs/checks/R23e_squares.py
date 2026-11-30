"""
R23e (referee of 23, round 5) -- the KLRW signs sigma of the commuting squares and the D_4 sign obstruction (23 section
18.5, "in D_4 no +- sign convention on the arrows makes all squares pure Koszul signs"), recomputed with my own code.

    sage -python R23e_squares.py CASE        CASE in A3_w2, D4_w1, A4_w2

Input: the representative states (field "types") and the canonical braids w (field "arrows", "basis_braid") of
23_data/closedD_CASE_ihcanon.json, and its list of squares (T1, {A, B}, T3) -- the sigma stored there is only compared.
(1) arrows alpha_{T T'} = n_T psi_w n_T' rebuilt (n_T as in R23e_proj.py; at parameters 1 n_T = g_T);
(2) ALL pairs (T1, T3) joined by exactly two length-2 paths: products at parameters 1; "square" = the two products are
    proportional (one relation); sigma = the ratio; compare with 23's list and 23's sigma;
(3) GF(2) system (Sage matrices over GF(2), not 23's solver): x_alpha in GF(2) with sum over the 4 arrows = [sigma = -1];
    consistent?  If not, a certificate: a set of squares whose arrow-incidence vectors sum to 0 while the number of
    sigma = -1 among them is odd (its size is reported).
"""
import os
import sys
import json
import time
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from alg import Alg  # noqa: E402
from sage.all import QQ, GF, matrix, vector  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


CT = {"A3_w2": ["A", 3], "D4_w1": ["D", 4], "A4_w2": ["A", 4]}


def runs(s):
    t = s.split()
    out, i = [], 0
    while i < len(t) - 1:
        if t[i][0] != "W" and t[i] == t[i + 1]:
            out.append(i + 1)
            i += 2
        else:
            i += 1
    return out


def main():
    case = sys.argv[1]
    d = json.load(open(os.path.join(HERE, "23_data", "closedD_%s_ihcanon.json" % case)))
    types = d["types"]
    names = sorted(types)
    s_of = {n: types[n]["state"] for n in names}
    A = Alg(CT[case], s_of[names[0]], base=QQ)
    K, D = A.K, A.D
    GN = [str(x) for x in D.gens()]
    DIDX = [i for i, n in enumerate(GN) if n.startswith("x_")]

    def at1(el):
        out = defaultdict(lambda: QQ(0))
        for b, poly in el:
            for e, c in poly.dict().items():
                out[(b, tuple(e[i] for i in DIDX))] += c
        return {k: v for k, v in out.items() if v}
    nT = {}
    for n in names:
        x = A.e(s_of[n])
        for i in runs(s_of[n]):
            x = x * (A.dot(s_of[n], i) * A.x(s_of[n], i))
        nT[n] = x
    al = {}
    for k, v in d["arrows"].items():
        T, U = v["klrw_from"], v["klrw_to"]
        al[(T, U)] = nT[T] * A.word(s_of[T], tuple(v["basis_braid"])) * nT[U]
    outs = defaultdict(list)
    for (T, U) in al:
        outs[T].append(U)
    log("%s: %d types, %d arrows rebuilt" % (case, len(names), len(al)))
    paths = defaultdict(list)
    for (T1, A_) in al:
        for T3 in outs[A_]:
            paths[(T1, T3)].append(A_)
    two = {k: v for k, v in paths.items() if len(v) == 2}
    mine = {}
    zero = Counter()
    for (T1, T3), (A_, B_) in two.items():
        p1 = at1(al[(T1, A_)] * al[(A_, T3)])
        p2 = at1(al[(T1, B_)] * al[(B_, T3)])
        if not p1 or not p2:
            zero["a product is zero"] += 1
            continue
        ks = set(p1) | set(p2)
        ratios = set(p1.get(k, 0) / p2[k] if p2.get(k) else None for k in ks)
        if len(ratios) == 1 and None not in ratios:
            mine[(T1, T3, frozenset((A_, B_)))] = list(ratios)[0]
        else:
            zero["not proportional"] += 1
    log("pairs with exactly two paths: %d; proportional (squares): %d; others %s; sigma values %s" % (
        len(two), len(mine), dict(zero), dict(Counter(mine.values()))))
    theirs = {(q["T1"], q["T3"], frozenset(q["via"])): QQ(q["sigma"]) for q in d["squares"]}
    common = set(mine) & set(theirs)
    agree = sum(1 for k in common if mine[k] == theirs[k])
    log("23's squares %d; mine %d; common %d; sigma equal on %d of the common ones" % (
        len(theirs), len(mine), len(common), agree))
    # divided-power corners
    c_of = {n: len(runs(s_of[n])) for n in names}
    cnt = Counter()
    for (T1, T3, AB), s in mine.items():
        corners = [T1, T3] + list(AB)
        cnt[(s, sum(1 for c in corners if c_of[c] > 0) >= 2)] += 1
    log("sigma vs (>= 2 divided-power corners): %s" % dict(cnt))
    # GF(2)
    keys = sorted(al, key=str)
    aid = {k: i for i, k in enumerate(keys)}
    sqs = sorted(mine, key=str)
    F = GF(2)
    M = matrix(F, len(sqs), len(keys), sparse=True)
    b = vector(F, len(sqs))
    for r, (T1, T3, AB) in enumerate(sqs):
        A_, B_ = sorted(AB)
        for e in [(T1, A_), (A_, T3), (T1, B_), (B_, T3)]:
            M[r, aid[e]] += 1
        b[r] = 1 if mine[(T1, T3, AB)] == -1 else 0
    rk = M.rank()
    Mb = M.augment(matrix(F, len(sqs), 1, list(b)))
    rkb = Mb.rank()
    log("GF(2): %d squares x %d arrows; rank %d; rank with the sigma column %d; consistent: %s" % (
        len(sqs), len(keys), rk, rkb, rk == rkb))
    if rk != rkb:
        # certificate: y with y M = 0, y b = 1
        ker = M.transpose().right_kernel()
        cert = None
        for v in ker.basis():
            if v * b == 1:
                cert = v
                break
        S = [sqs[i] for i in range(len(sqs)) if cert[i]]
        log("   certificate: %d squares whose arrow-incidence vectors sum to 0 mod 2, with %d of sigma = -1 (odd); "
            "first ones: %s" % (len(S), sum(1 for k in S if mine[k] == -1),
                                [(k[0], sorted(k[2]), k[1], str(mine[k])) for k in S[:4]]))
    log("done")


if __name__ == "__main__":
    main()
