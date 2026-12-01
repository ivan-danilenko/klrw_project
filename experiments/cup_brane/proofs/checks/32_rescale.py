"""
32 -- side question (i) of the brief (31 left it open): can the arrows be rescaled so that every circuit of every diagonal
relation space D(T) has all coefficients +-1?

Rescaling alpha_TU -> l_TU alpha_TU multiplies c_TU and c_UT by the same mu_{TU} = l_TU l_UT.  A circuit C of D(T) (minimal
linear dependency among the 2-cycles at T, coefficients a_U unique up to a common factor) becomes sum (a_U/mu_TU)(mu_TU c_TU),
so the condition is |a_U| / |mu_{TU}| = k_C for all U in C.  Taking p-adic valuations (p = 2, 3, 5, 7) this is a linear system
over Q in the unknowns v_p(mu_e) (one per unordered arrow pair e) and v_p(k_C) (one per circuit); it is solved exactly.
D(T) is computed from the STORED 2-cycles (operators of the stored products, 32_loc.py; identity components evaluated at
random integer points, exact kernel), at every whole type all of whose neighbours are whole; all circuits are enumerated.

    sage -python 32_rescale.py CASE
"""
import os
import sys
import json
import time
import random
import importlib
from itertools import combinations
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sage.all import QQ, matrix, vector  # noqa: E402

R31 = importlib.import_module("31_rel")
W = importlib.import_module("26_whole")
LOC = importlib.import_module("32_loc")
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def main():
    case = sys.argv[1]
    C = W.Case(case)
    terms = json.load(open(os.path.join(HERE, "26_data", "terms_%s.json" % case)))
    nW = sum(1 for t in terms["types"] if t["member"])
    P0, prods = R31.load_parts(case)
    st = P0["states"]
    PN = P0["PN"]
    L23 = importlib.import_module("23_laur")
    L23.init([C.t, C.n], st[terms["cover_type"]].replace("V", ""))
    DN = list(L23.DN)
    S = lambda X: C.parse(st[X].replace("V", ""))
    Lc = LOC.Loc(C, len(S(0)), PN, keep_params=False)
    nbrs = {}
    for (a, b) in sorted(tuple(x) for x in P0["arrows"]):
        nbrs.setdefault(a, []).append(b)
    circuits = []          # (T, [(U, a_U)])
    stat = Counter()
    for T in range(nW):
        if any(U >= nW for U in nbrs.get(T, [])):
            stat["T with a complement neighbour (skipped)"] += 1
            continue
        Us = nbrs[T]
        random.seed(T)
        pts = [[QQ(random.randint(-10 ** 6, 10 ** 6)) for _ in range(Lc.L)] for _ in range(3 * len(Us) + 8)]
        rows = []
        for U in Us:
            op = Lc.on_symmetric(Lc.elem_from_prod(S(T), prods[(T, U, T)], DN, PN), S(T))
            # full operator (all coset components) evaluated: no injectivity assumption needed
            keys = sorted(op)
            row = {}
            for k in keys:
                c = op[k]
                for i, pt in enumerate(pts):
                    den = c.denominator()(pt)
                    assert den != 0
                    row[(k, i)] = c.numerator()(pt) / den
            rows.append(row)
        allk = sorted(set(k for r in rows for k in r))
        M = matrix(QQ, [[r.get(k, 0) for k in allk] for r in rows])
        rk = M.rank()
        stat["dim D(T) = %d" % (len(Us) - rk)] += 1
        if rk == len(Us):
            continue
        found = []
        for m in range(1, rk + 2):
            for Sset in combinations(range(len(Us)), m):
                if any(set(c) <= set(Sset) for c in found):
                    continue
                sub = M.matrix_from_rows(list(Sset))
                if sub.rank() == m - 1:
                    ker = sub.left_kernel().basis()
                    assert len(ker) == 1
                    v = ker[0]
                    if all(x != 0 for x in v):
                        found.append(Sset)
                        circuits.append((T, [(Us[i], v[j]) for j, i in enumerate(Sset)]))
    log("%s: %s; circuits %d" % (case, sorted(stat.items()), len(circuits)))
    co = Counter()
    for T, cs in circuits:
        a0 = abs(cs[0][1])
        for U, a in cs:
            co[str(abs(a) / a0)] += 1
    log("ratios |a_U / a_first| over all circuits: %s" % sorted(co.items(), key=lambda x: -x[1])[:12])
    edges = sorted(set(frozenset((T, U)) for T, cs in circuits for U, _ in cs), key=lambda e: sorted(e))
    eidx = {e: i for i, e in enumerate(edges)}
    ne, nc = len(edges), len(circuits)
    res = {}
    for p in (2, 3, 5, 7):
        rows, rhs = [], []
        for ci, (T, cs) in enumerate(circuits):
            for U, a in cs:
                r = [0] * (ne + nc)
                r[eidx[frozenset((T, U))]] = 1
                r[ne + ci] = 1
                rows.append(r)
                rhs.append(QQ(abs(a)).valuation(p))
        if not any(rhs):
            res[p] = "trivially solvable (all valuations 0)"
            continue
        A = matrix(QQ, rows)
        b = vector(QQ, rhs)
        try:
            A.solve_right(b)
            res[p] = "solvable"
        except ValueError:
            # size of the obstruction: rank of [A|b] - rank A
            res[p] = "NOT solvable"
    log("rescaling to +-1 circuits, per prime: %s" % res)
    # joint question: individual arrow scalars l_TU (directed); diagonal circuits as above (mu_TU = l_TU l_UT); off-diagonal
    # relations of 31 (all coefficients +-1 for the canonical arrows) must stay +-1: every path in one off-diagonal block
    # (binomial pair or circuit) gets the same valuation shift v(l_{T1 U}) + v(l_{U T3}).
    rel = json.load(open(os.path.join(HERE, "31_data", "rel_%s.json" % case)))
    darcs = sorted(set(tuple(x) for x in P0["arrows"]))
    aidx = {a: i for i, a in enumerate(darcs)}
    na = len(darcs)
    joint = {}
    for p in (2, 3, 5, 7):
        rows, rhs = [], []
        for ci, (T, cs) in enumerate(circuits):
            for U, a in cs:
                r = [0] * (na + nc)
                r[aidx[(T, U)]] += 1
                r[aidx[(U, T)]] += 1
                r[na + ci] = 1
                rows.append(r)
                rhs.append(QQ(abs(a)).valuation(p))
        nb = 0
        for (T1, T3, Ua, Ub, sig, _) in rel["binomials"]:
            r = [0] * (na + nc)
            r[aidx[(T1, Ua)]] += 1
            r[aidx[(Ua, T3)]] += 1
            r[aidx[(T1, Ub)]] -= 1
            r[aidx[(Ub, T3)]] -= 1
            rows.append(r)
            rhs.append(0)
            nb += 1
        for x in rel["longer"]:
            if x["T1"] == x["T3"]:
                continue
            for cc in (x["circuits"] or []):
                for Ub in cc[1:]:
                    Ua = cc[0]
                    r = [0] * (na + nc)
                    r[aidx[(x["T1"], Ua)]] += 1
                    r[aidx[(Ua, x["T3"])]] += 1
                    r[aidx[(x["T1"], Ub)]] -= 1
                    r[aidx[(Ub, x["T3"])]] -= 1
                    rows.append(r)
                    rhs.append(0)
        if not any(rhs):
            joint[p] = "trivially solvable"
            continue
        A = matrix(QQ, rows, sparse=True)
        b = vector(QQ, rhs)
        try:
            A.solve_right(b)
            joint[p] = "solvable"
        except ValueError:
            joint[p] = "NOT solvable"
    log("joint (diagonal circuits +-1 AND off-diagonal relations of 31 stay +-1), per prime: %s" % joint)
    res = {"diag_only_%s" % k: v for k, v in res.items()}
    res.update({"joint_%s" % k: v for k, v in joint.items()})
    json.dump(dict(case=case, stat=dict(stat), ncircuits=len(circuits), ratios=dict(co), solvable={str(k): v for k, v in res.items()}),
              open(os.path.join(HERE, "32_data", "rescale_%s.json" % case), "w"))


if __name__ == "__main__":
    main()
