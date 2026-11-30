#!/usr/bin/env python3
"""
F21c -- characteristic 0 versus characteristic p for the vertex projectives of a block (R21c_referee.md section B.4, repair
H.2; 21 section 12.2), fast enough for dim Vbar = 24 (the triple-colour stacks).  Plain python3 + numpy; uses the referee's
representation V' and coinvariant reduction (R21c_cert.Algebra, R21c_cert.Coinv) at parameters r = t = u = 1, where every
operator and the reduction to the Artin basis are integral.

    python3 F21c_char0stack.py STATES.json[.gz] AUTHOR_ROWS.json PRIME [--states N] [--every K] [--json OUT]

For every distinct vertex state s:
  * candidates: basis braids psi_w of (e_s A e_s) times ARTIN dot monomials of the right degree (they span the image
    Ebar(s) of E_0(s) in End(Vbar_s) over Z, hence over Q and over every F_p: Lemma 11.0 + Artin's basis theorem over Z);
    their matrices on Vbar_s are exact integer matrices, computed as products of cached integer generator matrices
    (one per (state, crossing) and per (state, dot monomial)) -- legitimate because Vbar is an A-module (Lemma 11.0);
  * dim_Q Ebar_Q: rows independent mod a prime l_0 give a lower bound and a candidate basis B; the upper bound
    rank_Q(X) <= |B| is CERTIFIED multi-modularly: if rank_{F_l}(X) <= r for primes l_1..l_k with prod l_i > Hadamard
    bound of the (r+1)-minors of X, every (r+1)-minor is divisible by prod l_i and smaller in absolute value, hence 0;
  * rank_Q tau = rank_Q G_B, G_B = [tr(M_i M_j)] on the Q-basis B (exact integers), certified in the same way;
  * rank_{F_p} tau at parameters 1 (p = the author's prime): rank mod p of the Gram matrix on a basis mod p of the span
    of the candidates mod p (they span Ebar over F_p);
  * the author's sum over his types of m^2 at every vertex with this state (his rank tau at his random parameters, by his
    trace certificate).
Lemma 11.1 over Q and over F_p (p > prod n_c!): rank tau = dim E_0(s)/rad.  If rank_Q = rank_{F_p} = author's value at every
vertex state, the decomposition matrix from F_p to Q is a permutation matrix (R21c section B.4): the types, multiplicities
and the one-offset minimal model of 21 section 11.5 are those of characteristic 0 at generic parameters.
"""
import sys
import os
import json
import gzip
import math
import time
import random
import importlib
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RC = importlib.import_module("R21c_cert")
P_BIG = (1 << 521) - 1


def log(*a):
    print(*a, flush=True)


def is_prime(n):
    if n < 2:
        return False
    for q in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % q == 0:
            return n == q
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def primes_below(top, k, avoid=()):
    out = []
    n = top - 1
    while len(out) < k:
        if n not in avoid and is_prime(n):
            out.append(n)
        n -= 1
    return out


PRIMES = primes_below(2 ** 31, 400)          # deterministic list of 31-bit primes


def signed(x, P=P_BIG):
    x %= P
    return x - P if x > P // 2 else x


def rank_mod(X, l):
    return RC.np_rank(np.mod(X, l), l)


def log2_hadamard(rows_sq_norms, r):
    """log2 of the product of the r largest row norms (an upper bound for |every r x r minor|)"""
    top = sorted(rows_sq_norms, reverse=True)[:r]
    return sum(0.5 * math.log2(v) for v in top if v > 0)


def certified_rank(X, sqn, lo_rank, avoid=()):
    """exact rank over Q of the integer matrix X (int64 or object), given a lower bound lo_rank (e.g. a rank mod some
    prime): multi-modular certificate.  Returns (rank, number of primes used)."""
    r = lo_rank
    used = 0
    while True:
        need = log2_hadamard(sqn, r + 1) + 2.0
        if r + 1 > min(X.shape):
            return r, used
        acc = 0.0
        ok = True
        for l in PRIMES:
            if l in avoid:
                continue
            used += 1
            rk = rank_mod(X, l)
            if rk > r:
                r = rk
                ok = False
                break
            acc += math.log2(l)
            if acc > need:
                break
        else:
            raise RuntimeError("ran out of primes")
        if ok:
            return r, used


def sq_norms(X):
    if X.dtype == object:
        return [int(sum(int(v) * int(v) for v in row)) for row in X]
    return [int(v) for v in (X.astype(object) ** 2).sum(axis=1)]


class VbarOps:
    """integer matrices of generators on Vbar' (referee's representation V', parameters 1), cached"""

    def __init__(self, ct):
        A = RC.Algebra(ct, P_BIG, 1)
        for c in A.r:
            A.r[c] = 1
            A.u[c] = 1
        for k in A.t:
            A.t[k] = 1
        self.A = A
        self.CV = RC.Coinv(A)
        self._art = {}
        self._gen = {}
        self._dot = {}
        self.overflow = 0

    def artin(self, s):
        if s not in self._art:
            art = self.CV.artin(s)
            self._art[s] = (art, {e: i for i, e in enumerate(art)})
        return self._art[s]

    def gen(self, s, i):
        kk = (s, i)
        if kk not in self._gen:
            art, _ = self.artin(s)
            t = list(s)
            t[i], t[i + 1] = t[i + 1], t[i]
            t = tuple(t)
            _, idx_t = self.artin(t)
            M = np.zeros((len(art), len(art)), dtype=np.int64)
            for a, b in enumerate(art):
                t2, g = self.A.cross(s, i, {b: 1})
                assert t2 == t
                for e, c in self.CV.reduce(t, g).items():
                    M[a, idx_t[e]] = signed(c)
            self._gen[kk] = (t, M)
        return self._gen[kk]

    def dot(self, s, e):
        kk = (s, e)
        if kk not in self._dot:
            art, idx = self.artin(s)
            M = np.zeros((len(art), len(art)), dtype=np.int64)
            for a, b in enumerate(art):
                f = {tuple(x + y for x, y in zip(b, e)): 1}
                for e2, c in self.CV.reduce(s, f).items():
                    M[a, idx[e2]] = signed(c)
            self._dot[kk] = M
        return self._dot[kk]

    def element(self, s, e, word):
        """matrix of f -> (f y^e) . psi_word on Vbar_s (row convention), exact integers"""
        M = self.dot(s, e)
        st = s
        big = False
        for i in word:
            st, G = self.gen(st, i)
            if not big and np.abs(M).max() >= (1 << 40):
                big = True
                M = M.astype(object)
            M = M @ (G.astype(object) if big else G)
        assert st == s
        if big:
            self.overflow += 1
            if max(abs(int(v)) for v in M.reshape(-1)) < (1 << 62):
                M = M.astype(np.int64)
        return M


def candidates(ops, s):
    art, _ = ops.artin(s)
    by_deg = defaultdict(list)
    for e in art:
        by_deg[sum(e)].append(e)
    out = []
    for d0, word in ops.A.bijections(s, s):
        if d0 > 0 or d0 % 2:
            continue
        k = -d0 // 2
        for e in by_deg.get(k, []):
            out.append((e, word))
    ops.A._bij.pop((s, s), None)
    return out


def gram(XB, n):
    """G_ij = tr(M_i M_j) = sum_kl M_i[k, l] M_j[l, k]"""
    Y = XB.reshape(-1, n, n).transpose(0, 2, 1).reshape(XB.shape[0], n * n)
    if XB.dtype == object or np.abs(XB).max() >= (1 << 26):
        return (XB.astype(object) @ Y.astype(object).T)
    return XB @ Y.T


def state_ranks(ops, s, p_author):
    art, _ = ops.artin(s)
    n = len(art)
    cands = candidates(ops, s)
    mats = [ops.element(s, e, w) for (e, w) in cands]
    X = np.stack([M.reshape(-1) for M in mats])
    if any(M.dtype == object for M in mats):
        X = X.astype(object)
    l0 = PRIMES[0]
    piv = RC.pivots(np.mod(X, l0).T.copy(), l0)          # independent rows of X mod l0
    sqX = sq_norms(X)
    dimE, nX = certified_rank(X, sqX, len(piv))
    if dimE != len(piv):
        # l0 was a bad prime: choose the basis at a prime that attains the Q-rank
        for l in PRIMES[1:]:
            piv = RC.pivots(np.mod(X, l).T.copy(), l)
            if len(piv) == dimE:
                break
        assert len(piv) == dimE
    XB = X[piv]
    G = gram(XB, n)
    r0 = rank_mod(G, PRIMES[1])
    sqG = sq_norms(G)
    rq, nG = certified_rank(G, sqG, r0)
    # characteristic p (author's prime), parameters 1: Gram on a basis mod p of the span of the candidates mod p
    Xp = np.mod(X, p_author).astype(np.int64)
    pivp = RC.pivots(Xp.T.copy(), p_author)
    Gp = RC.np_mm(Xp[pivp], Xp[pivp].reshape(-1, n, n).transpose(0, 2, 1).reshape(len(pivp), n * n).T, p_author)
    rp = RC.np_rank(Gp, p_author)
    maxG = max(abs(int(v)) for v in np.asarray(G, dtype=object).reshape(-1)) if G.size else 0
    return dict(ncand=len(cands), dimE=dimE, dimE_p=len(pivp), rank_Q=rq, rank_p=rp, primes_X=nX, primes_G=nG,
                maxG=maxG, maxX=max(abs(int(v)) for v in np.asarray(X, dtype=object).reshape(-1)))


def main():
    a = sys.argv[1:]
    path, rows_path, p_author = a[0], a[1], int(a[2])
    raw = json.load(gzip.open(path, "rt") if path.endswith(".gz") else open(path))
    tokf = lambda x: ("r", int(x[1:])) if x[0] == "W" else ("b", int(x[1:]))
    st = [tuple(tokf(x) for x in pr["state"]) for pr in raw["projectives"]]
    ct = raw["cartan"]
    ops = VbarOps(ct)
    d = json.load(open(rows_path))
    rows = list(d["rows"])
    seen = set(r["footprint"] for r in rows)
    rows += [r for r in d.get("new_rows", []) if r["footprint"] not in seen]
    reps = {}
    for r in rows:
        reps.setdefault(r["footprint"], r)
    sq = defaultdict(int)
    for r in reps.values():
        for (vi, m, rk, *_) in r["spans"]:
            sq[vi] += rk * rk
    states = sorted(set(st))
    if "--every" in a:
        k = int(a[a.index("--every") + 1])
        states = states[::k]
    if "--states" in a:
        states = states[:int(a[a.index("--states") + 1])]
    log("F21c char0: %s, %d vertices, %d distinct states tested; author's prime %d; %d author types; dim Vbar %d" % (
        os.path.basename(path), len(st), len(states), p_author, len(reps), len(ops.artin(st[0])[0])))
    t0 = time.time()
    res = {}
    out = a[a.index("--json") + 1] if "--json" in a else None
    for k, s in enumerate(states):
        r = state_ranks(ops, s, p_author)
        res[s] = r
        vs = [v for v in range(len(st)) if st[v] == s]
        r["author"] = sorted(set(sq[v] for v in vs))
        if k % 20 == 0 or r["rank_Q"] != r["rank_p"] or r["author"] != [r["rank_p"]]:
            log("  state %d/%d %s: candidates %d, dim Ebar_Q %d (F_p %d), rank_Q %d, rank_Fp %d, author %s; primes %d+%d; "
                "max|X| %d, max|G| %d; cached generators %d  [%.0fs]" % (
                    k + 1, len(states), " ".join(("W%d" % c) if t == "r" else str(c) for t, c in s), r["ncand"],
                    r["dimE"], r["dimE_p"], r["rank_Q"], r["rank_p"], r["author"], r["primes_X"], r["primes_G"],
                    r["maxX"], r["maxG"], len(ops._gen), time.time() - t0))
        if out and (k % 50 == 49 or k == len(states) - 1):
            json.dump(dict(path=path, rows=rows_path, p=p_author, done=len(res),
                           states=[[" ".join(("W%d" % c) if t == "r" else str(c) for t, c in s), v] for s, v in res.items()]),
                      open(out, "w"))
    diff = [s for s, r in res.items() if r["rank_Q"] != r["rank_p"]]
    vt = [v for v in range(len(st)) if st[v] in res]
    agree = sum(1 for v in vt if sq[v] == res[st[v]]["rank_p"])
    agreeQ = sum(1 for v in vt if sq[v] == res[st[v]]["rank_Q"])
    log("CHAR0 %s: %d vertex states; certified rank over Q (parameters 1) = rank over F_%d at %d of %d states (differ at "
        "%d); author's sum_found m^2 = rank_Fp at %d of %d vertices, = rank_Q at %d of %d; dim Ebar_Q = dim Ebar_Fp at %d "
        "states; rank values %s; generator products in object arithmetic %d  [%.0fs]" % (
            os.path.basename(path), len(res), p_author, len(res) - len(diff), len(res), len(diff), agree, len(vt), agreeQ,
            len(vt), sum(1 for r in res.values() if r["dimE"] == r["dimE_p"]),
            dict(sorted(Counter(r["rank_Q"] for r in res.values()).items())), ops.overflow, time.time() - t0))
    if diff:
        log("  states where char 0 and char p differ: %s" % diff[:10])


if __name__ == "__main__":
    main()
