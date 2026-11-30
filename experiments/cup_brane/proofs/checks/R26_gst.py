#!/usr/bin/env python3
"""
R26 -- referee's independent re-implementation of the combinatorics of front 26 (pure python3 + numpy).
Written from the definitions (basis theorem F1), NOT from 26_*.py; no import of any 26_* module.

Conventions (README_FOR_PROVERS / 26 section 1): a state is a tuple of tokens, black colour c = int c >= 1, red W_k = -k;
the left red is W_k, the right red W_{k*}.  Crossing degree d(a, b): black/black -(alpha_a, alpha_b) (= -2 equal colours,
+1 adjacent, 0 otherwise); black c / red W_k: (alpha_c, omega_k) = delta_{ck}; red/red never cross.
For a colour-preserving bijection w: s -> t (reds in order), deg psi_w = sum over inverted pairs of d.
Runs: maximal blocks of equal adjacent black letters; N_s = sum k(k-1)/2; R_s(u) = prod_runs [k]!_u (unbalanced, u = q^2).
    G_st(q) = q^{N_s+N_t} sum_w q^{deg psi_w} / ((1-u)^n R_s(u) R_t(u)),   u = q^2.

Implementation (independent formula): label the strands (colour c, i-th occurrence) and the two reds; O_s[l, l'] = 1 iff
label l is left of l' in s.  For a label permutation pi preserving colours (identity on reds),
    deg(s -> t via pi) = C0 - sum_{l != l'} cd[l, l'] O_s[l, l'] O_t[pi l, pi l'],   C0 = sum_{l < l'} cd[l, l'].
"""
import sys
import os
import json
import gzip
import time
import itertools
import random
from collections import defaultdict, Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


# ------------------------------------------------------------------------------------------------ root data
def cartan_matrix(typ, n):
    C = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        C[i, i] = 2
    if typ == "A":
        edges = [(i, i + 1) for i in range(1, n)]
    elif typ == "D":
        edges = [(i, i + 1) for i in range(1, n - 1)] + [(n - 2, n)]
    elif typ == "E":   # Bourbaki: 1-3-4-5-6(-7-8), 2 attached to 4
        edges = [(1, 3), (3, 4), (4, 5), (5, 6), (2, 4)] + [(j, j + 1) for j in range(6, n)]
    else:
        raise ValueError(typ)
    for a, b in edges:
        C[a - 1, b - 1] = C[b - 1, a - 1] = -1
    return C


def positive_roots(C):
    """positive roots in simple-root coordinates (simply laced), by reflection closure"""
    n = len(C)
    roots = set()
    frontier = [tuple(int(i == j) for j in range(n)) for i in range(n)]
    roots.update(frontier)
    while frontier:
        new = []
        for r in frontier:
            for i in range(n):
                # <r, alpha_i^vee> = sum_j r_j C[j, i]
                p = sum(r[j] * C[j][i] for j in range(n))
                if p < 0:   # r + alpha_i is a root (simply laced: r + alpha_i root iff (r, alpha_i) = -1)
                    nr = tuple(r[j] + (1 if j == i else 0) for j in range(n))
                    if nr not in roots:
                        roots.add(nr)
                        new.append(nr)
        frontier = new
    return sorted(roots)


CASES = {
    "A3_w2": ("A", 3, 2, 2), "A4_w2": ("A", 4, 2, 3), "A5_w2": ("A", 5, 2, 4), "D4_w1": ("D", 4, 1, 1),
    "D5_w1": ("D", 5, 1, 1), "A5_w3": ("A", 5, 3, 3), "D5_w5": ("D", 5, 5, 4), "D6_w1": ("D", 6, 1, 1),
    "A6_w3": ("A", 6, 3, 4), "D6_w6": ("D", 6, 6, 6), "E6_w1": ("E", 6, 1, 6), "A7_w4": ("A", 7, 4, 4),
}


class Case:
    def __init__(self, name):
        self.name = name
        typ, n, k, ks = CASES[name]
        self.typ, self.n, self.k, self.ks = typ, n, k, ks
        C = cartan_matrix(typ, n)
        self.C = C
        Ci = np.linalg.inv(C.astype(float))
        cont = Ci[:, k - 1] + Ci[:, ks - 1]          # omega_k + omega_ks in simple-root coordinates
        content = np.rint(cont).astype(int)
        assert np.allclose(cont, content), "content not integral: k* wrong"
        e = np.zeros(n, dtype=int)
        e[k - 1] += 1
        e[ks - 1] += 1
        assert (C @ content == e).all()
        self.content = tuple(int(x) for x in content)
        self.mult = {c + 1: m for c, m in enumerate(self.content) if m}
        self.nblack = sum(self.content)
        self.reds = (-k, -ks)
        # labels: blacks sorted by colour, then the two reds
        self.labels = [(c, i) for c in sorted(self.mult) for i in range(self.mult[c])] + [(-1, 0), (-1, 1)]
        self.lid = {l: j for j, l in enumerate(self.labels)}
        self.L = len(self.labels)
        tok = [l[0] if l[0] > 0 else self.reds[l[1]] for l in self.labels]
        self.tok = tok
        cd = np.zeros((self.L, self.L), dtype=np.int64)
        for a in range(self.L):
            for b in range(self.L):
                if a != b:
                    cd[a, b] = self.d(tok[a], tok[b])
        self.cd = cd
        self.C0 = int(np.triu(cd, 1).sum())
        # colour-preserving label permutations (identity first)
        blocks = [[self.lid[(c, i)] for i in range(self.mult[c])] for c in sorted(self.mult)]
        perms = []
        for combo in itertools.product(*[itertools.permutations(b) for b in blocks]):
            p = list(range(self.L))
            for b, im in zip(blocks, combo):
                for x, y in zip(b, im):
                    p[x] = y
            perms.append(np.array(p))
        self.perms = perms
        assert (perms[0] == np.arange(self.L)).all()

    def d(self, a, b):
        if a < 0 and b < 0:
            return 0
        if a < 0 or b < 0:
            r, c = (a, b) if a < 0 else (b, a)
            return 1 if c == -r else 0
        return -int(self.C[a - 1, b - 1])

    def commute(self, a, b):
        """adjacent letters a, b may be swapped by a degree-0 crossing with psi^2 = 1"""
        if a < 0 and b < 0:
            return False
        if a == b:
            return False
        return self.d(a, b) == 0

    def fmt(self, s):
        return " ".join(("W%d" % -x) if x < 0 else str(x) for x in s)

    def parse(self, text):
        return tuple(-int(x[1:]) if x[0] == "W" else int(x.lstrip("V")) for x in text.split())

    def num_simples(self):
        """dim of the weight-0 space of U(n^-) (x) V(omega_k) (x) V(omega_ks): sum over weight pairs of the Kostant
        partition function (minuscule: weights of multiplicity one, the W-orbit of omega)"""
        C = self.C
        n = self.n

        def orbit(k):
            # weights in fundamental-weight coordinates, as omega_k - beta; store beta in root coordinates
            start = tuple(int(i == k - 1) for i in range(n))
            seen = {start: tuple([0] * n)}
            fr = [start]
            while fr:
                new = []
                for lam in fr:
                    for i in range(n):
                        if lam[i] == 1:
                            nl = tuple(lam[j] - int(C[i, j]) for j in range(n))
                            if nl not in seen:
                                b = list(seen[lam])
                                b[i] += 1
                                seen[nl] = tuple(b)
                                new.append(nl)
                fr = new
            return list(seen.values())        # beta's (root coordinates): weight = omega_k - beta
        B1, B2 = orbit(self.k), orbit(self.ks)
        # weight 0 of U(n^-)_{-gamma} (x) V(omega_k) (x) V(omega_ks): gamma = omega_k + omega_ks - b1 - b2 = content - b1 - b2
        roots = positive_roots(C)
        cont = self.content
        # Kostant partition function by DP over roots, for all gamma <= content
        shape = tuple(c + 1 for c in cont)
        P = np.zeros(shape, dtype=object)
        P[tuple([0] * n)] = 1
        for r in roots:
            # unbounded knapsack in the direction r
            for idx in itertools.product(*[range(c + 1) for c in cont]):
                prev = tuple(idx[j] - r[j] for j in range(n))
                if all(x >= 0 for x in prev):
                    P[idx] += P[prev]
        tot = 0
        for b1 in B1:
            for b2 in B2:
                g = tuple(cont[j] - b1[j] - b2[j] for j in range(n))
                if all(x >= 0 for x in g):
                    tot += P[g]
        return int(tot)


# ------------------------------------------------------------------------------------------------ runs, series
def runs_of(s):
    out = []
    i = 0
    while i < len(s):
        j = i
        while s[i] > 0 and j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        out.append(j - i + 1)
        i = j + 1
    return out


def N_of(s):
    return sum(k * (k - 1) // 2 for k in runs_of(s))


def runpat(s):
    return tuple(sorted(k for k in runs_of(s) if k > 1))


def poly_mul_trunc(a, b, M):
    out = [0] * (M + 1)
    for i, x in enumerate(a):
        if i > M or not x:
            continue
        for j, y in enumerate(b):
            if i + j > M:
                break
            out[i + j] += x * y
    return out


def series_inv(a, M):
    assert a[0] == 1
    out = [0] * (M + 1)
    out[0] = 1
    for m in range(1, M + 1):
        acc = 0
        for j in range(1, min(m, len(a) - 1) + 1):
            acc += a[j] * out[m - j]
        out[m] = -acc
    return out


_SC = {}


def S_series(n, p1, p2, M):
    """coefficients (in u = q^2) of 1/((1-u)^n R_1(u) R_2(u)) up to u^M; p = run pattern"""
    key = (n, p1, p2, M)
    if key not in _SC:
        den = [1]
        for _ in range(n):
            den = poly_mul_trunc(den, [1, -1], M)
        for k in p1 + p2:
            for j in range(1, k + 1):     # [k]!_u = prod_{j<=k} (1 + u + ... + u^{j-1})
                den = poly_mul_trunc(den, [1] * j, M)
        den = den + [0] * (M + 1 - len(den))
        _SC[key] = series_inv(den, M)
    return _SC[key]


# ------------------------------------------------------------------------------------------------ positions / degrees
def label_pos(case, states):
    """(S, L) positions of the labels"""
    P = np.zeros((len(states), case.L), dtype=np.int64)
    for si, s in enumerate(states):
        cnt = Counter()
        rj = 0
        for p, x in enumerate(s):
            if x > 0:
                P[si, case.lid[(x, cnt[x])]] = p
                cnt[x] += 1
            else:
                P[si, case.lid[(-1, rj)]] = p
                rj += 1
    return P


def order_mats(P):
    """O[s, l, l'] = 1 iff pos l < pos l'"""
    return (P[:, :, None] < P[:, None, :]).astype(np.int8)


class Deg:
    """degrees deg(s_i -> t_j via pi) for lists of states, vectorised"""

    def __init__(self, case):
        self.case = case

    def pair_degrees(self, A, B):
        """array (|A|, |B|, #perms) of deg psi_w"""
        c = self.case
        L = c.L
        OA = order_mats(label_pos(c, A)).astype(np.float64)
        OB = order_mats(label_pos(c, B))
        FA = (c.cd[None] * OA).reshape(len(A), L * L)
        out = np.zeros((len(A), len(B), len(c.perms)), dtype=np.int64)
        for k, p in enumerate(c.perms):
            OBp = OB[:, p][:, :, p].reshape(len(B), L * L).astype(np.float64)
            out[:, :, k] = c.C0 - np.rint(FA @ OBp.T).astype(np.int64)
        return out

    def self_degrees(self, A):
        """array (|A|, #perms) of deg of the self-bijections"""
        c = self.case
        L = c.L
        OA = order_mats(label_pos(c, A))
        FA = (c.cd[None] * OA).astype(np.int64)
        out = np.zeros((len(A), len(c.perms)), dtype=np.int64)
        for k, p in enumerate(c.perms):
            OAp = OA[:, p][:, :, p]
            out[:, k] = c.C0 - np.einsum("sxy,sxy->s", FA, OAp.astype(np.int64))
        return out


def G_series_from_degs(case, s, t, degs, M):
    """dict exponent -> coeff of G_st up to q^M, from the list of deg psi_w"""
    n = case.nblack
    shift = N_of(s) + N_of(t)
    lo = min(degs) + shift
    U = max(0, (M - lo) // 2)
    S = S_series(n, runpat(s), runpat(t), U)
    out = Counter()
    for dg in degs:
        e0 = dg + shift
        for j, sj in enumerate(S):
            e = e0 + 2 * j
            if e > M:
                break
            if sj:
                out[e] += sj
    return {e: v for e, v in sorted(out.items()) if v}


def q0_from_degs(case, s, t, degs):
    shift = N_of(s) + N_of(t)
    es = [dg + shift for dg in degs]
    lo = min(es)
    if lo > 0:
        return 0, lo
    U = -lo // 2
    S = S_series(case.nblack, runpat(s), runpat(t), U)
    return int(sum(S[-e // 2] for e in es if e <= 0 and e % 2 == 0)), lo


def brute_degs(case, s, t):
    """explicit bijections s -> t (position maps), degrees -- an independent check of the vectorised code"""
    pos_t = defaultdict(list)
    for p, x in enumerate(t):
        if x > 0:
            pos_t[x].append(p)
    src = defaultdict(list)
    for p, x in enumerate(s):
        if x > 0:
            src[x].append(p)
    rs = [p for p, x in enumerate(s) if x < 0]
    rt = [p for p, x in enumerate(t) if x < 0]
    cols = sorted(src)
    out = []
    for combo in itertools.product(*[itertools.permutations(pos_t[c]) for c in cols]):
        w = {}
        for c, im in zip(cols, combo):
            for a, b in zip(src[c], im):
                w[a] = b
        for a, b in zip(rs, rt):
            w[a] = b
        dg = 0
        for a in range(len(s)):
            for b in range(a + 1, len(s)):
                if w[a] > w[b]:
                    dg += case.d(s[a], s[b])
        out.append(dg)
    return out


# ------------------------------------------------------------------------------------------------ block, normal forms
def block_states(case):
    blacks = sorted(c for c, m in case.mult.items() for _ in range(m))
    words = sorted(set(itertools.permutations(blacks)))
    L = case.nblack + 2
    out = []
    for r1 in range(L):
        for r2 in range(r1 + 1, L):
            for w in words:
                s = list(w)
                s.insert(r1, case.reds[0])
                s.insert(r2, case.reds[1])
                out.append(tuple(s))
    return out


def foata(case, s):
    """Cartier-Foata normal form of the commutation class (independent of 26's lexicographic normal form)"""
    lev = []
    for i, x in enumerate(s):
        l = 0
        for j in range(i):
            if not case.commute(s[j], x):
                l = max(l, lev[j] + 1)
        lev.append(l)
    out = []
    for l in range(max(lev) + 1):
        out.extend(sorted(x for x, m in zip(s, lev) if m == l))
    return tuple(out)


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)
