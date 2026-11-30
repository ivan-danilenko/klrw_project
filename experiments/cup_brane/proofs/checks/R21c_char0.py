#!/usr/bin/env python3
"""
R21c -- characteristic 0 versus characteristic p for the decomposition of the vertex projectives (plain python3).

    python3 R21c_char0.py BRANE.json.gz AUTHOR_ROWS.json PRIME [--states N]

At parameters r = t = u = 1 every operator of the polynomial representation and the Groebner reduction to coinvariants
have integer coefficients, so the Gram matrix G(s) of the trace form of Vbar_s on the (full) basis of E_0(s) is an
INTEGER matrix.  We compute it exactly (big integers; arithmetic modulo the Mersenne prime 2^521 - 1, far above every
entry, then lifted to signed integers), and
  * rank_Q G(s)  (exact, fraction-free Bareiss) = dim E_0(s)/rad over Q (Lemma 11.1 in characteristic 0);
  * rank_{F_p} G(s) for the author's prime p     = dim E_0(s)/rad over F_p at parameters 1, which by the rescaling
    isomorphism (R21 B.1, 20 Lemma 1.1) is the value at the author's random parameters;
  * the author's sum over found types of m^2 at every vertex (= his rank tau, by his certificate).
If rank_Q = rank_{F_p} at every vertex state, the decomposition matrix from characteristic p to characteristic 0 is a
permutation matrix (lifting of idempotents over Z_p; see R21c_referee.md §B.4), so the types, multiplicities and (by
semicontinuity + the Euler characteristic) the linear minimal model computed mod p are those of characteristic 0.
"""
import sys
import json
import gzip
import time
import importlib
import os
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RC = importlib.import_module("R21c_cert")

P_BIG = (1 << 521) - 1


def signed(x, P):
    x %= P
    return x - P if x > P // 2 else x


def bareiss_rank(M):
    """exact rank over Q of an integer matrix (list of lists): Gaussian elimination with Fractions"""
    from fractions import Fraction
    A = [[Fraction(x) for x in r] for r in M if any(r)]
    n = len(A)
    if n == 0:
        return 0
    m = len(A[0])
    row = 0
    for c in range(m):
        piv = next((i for i in range(row, n) if A[i][c] != 0), None)
        if piv is None:
            continue
        A[row], A[piv] = A[piv], A[row]
        pv = A[row][c]
        for i in range(row + 1, n):
            if A[i][c] != 0:
                f = A[i][c] / pv
                A[i] = [x - f * y for x, y in zip(A[i], A[row])]
        row += 1
        if row == n:
            break
    return row


def rank_mod(M, p):
    return RC.rank_mod([[x % p for x in r] for r in M], p)


def gram_integer(A, CV, s):
    """integer Gram matrix tr(M_i M_j) of the full basis of E_0(s) on Vbar_s, at parameters 1"""
    P = A.p
    art = CV.artin(s)
    idx = {e: i for i, e in enumerate(art)}
    X = A.basis(s, s, 0)
    A._bij.pop((s, s), None)
    mats = []
    for x in X:
        M = [[0] * len(art) for _ in art]
        for i, b in enumerate(art):
            for e, c in CV.reduce(s, A.act(s, x, {b: 1})).items():
                M[i][idx[e]] = signed(c, P)
        mats.append(M)
    # independent rows first (exact), to keep the Gram matrix small
    from fractions import Fraction
    flat = [[x for r in M for x in r] for M in mats]
    keep = []
    ech = {}                       # pivot column -> reduced row (Fractions), exact incremental echelon form over Q
    for k, v in enumerate(flat):
        w = [Fraction(x) for x in v]
        for c, row in ech.items():
            if w[c] != 0:
                f = w[c]
                w = [x - f * y for x, y in zip(w, row)]
        lead = next((j for j in range(len(w)) if w[j] != 0), None)
        if lead is None:
            continue
        pv = w[lead]
        w = [x / pv for x in w]
        for c in list(ech):
            if ech[c][lead] != 0:
                f = ech[c][lead]
                ech[c] = [x - f * y for x, y in zip(ech[c], w)]
        ech[lead] = w
        keep.append(k)
        if len(keep) == len(art) ** 2:
            break
    Ms = [mats[k] for k in keep]
    n = len(art)
    G = [[sum(Mi[a][b] * Mj[b][a] for a in range(n) for b in range(n)) for Mj in Ms] for Mi in Ms]
    return G, len(X), len(keep)


def main():
    a = sys.argv[1:]
    path, rows_path, p_author = a[0], a[1], int(a[2])
    raw = json.load(gzip.open(path, "rt") if path.endswith(".gz") else open(path))
    A = RC.Algebra(raw["cartan"], P_BIG, 1)
    for c in A.r:
        A.r[c] = 1
        A.u[c] = 1
    for k in A.t:
        A.t[k] = 1
    t0 = time.time()
    B = RC.Brane(path, A)
    CV = RC.Coinv(A)
    # the author's sum m^2 per vertex from his stored rows (one row per footprint)
    d = json.load(open(rows_path))
    reps = {}
    for r in d["rows"]:
        reps.setdefault(r["footprint"], r)
    sq = defaultdict(int)
    for r in reps.values():
        for (vi, m, rk, S) in r["spans"]:
            sq[vi] += rk * rk
    states = sorted(set(B.st))
    if "--states" in a:
        states = states[:int(a[a.index("--states") + 1])]
    rq, rp = {}, {}
    worst = 0
    for k, s in enumerate(states):
        G, nX, nE = gram_integer(A, CV, s)
        rq[s] = bareiss_rank(G)
        rp[s] = rank_mod(G, p_author)
        worst = max(worst, max((abs(x) for r in G for x in r), default=0))
        if k % 200 == 0:
            print("  state %d/%d: dim E_0 %d, dim Ebar %d, rank_Q %d, rank_Fp %d  [%.0fs]" % (
                k + 1, len(states), nX, nE, rq[s], rp[s], time.time() - t0), flush=True)
    diff = [s for s in states if rq[s] != rp[s]]
    verts = [v for v in range(B.nv) if B.st[v] in rq]
    agree_author = sum(1 for v in verts if sq[v] == rp[B.st[v]])
    print("CHAR0 %s: %d vertex states; rank over Q (parameters 1, exact) = rank over F_%d at %d of %d states "
          "(differ at %d); author's sum_found m^2 = rank_Fp at %d of %d vertices; ranks by value %s; max |Gram entry| "
          "%d  [%.0fs]" % (path.split("/")[-1], len(states), p_author, len(states) - len(diff), len(states), len(diff),
                           agree_author, len(verts), dict(sorted(Counter(rq.values()).items())), worst,
                           time.time() - t0), flush=True)
    if diff:
        print("  states where char 0 and char p differ: %s" % diff[:10])


if __name__ == "__main__":
    main()
