#!/usr/bin/env python3
"""
R21c -- referee's independent re-implementation of the probe method (21 §9.1, Lemma 9.1) and of the trace certificate
(21 §11.2, Lemma 11.1 / Corollary 11.2).  Plain python3 (+ numpy); NO Sage, NO klrw, NO project code: the only input
is the JSON brane file of 22_brane.py (states, homological degrees, entries [word, monomial, coefficient]).

    python3 R21c_cert.py BRANE.json.gz [--p P] [--seed S] [--probes vertex|near|near2] [--regcheck]
                         [--blocks] [--json OUT] [--negdouble]

What is independent of 21_probe.py / 21_rankcert.py:
  * the polynomial representation: own operators, with the OPPOSITE total order of the colours (red strands smallest,
    black colours in decreasing order) -- a different representation V' (01 Prop. A.3 holds for every total order);
    it is validated here by d^2 = 0 of the brane, by the relations of README_FOR_PROVERS on small states, and by
    the q-grading;
  * bases of (e_a A e_b)_m: own bijection enumeration, own reduced words (bubble sort), own q-degrees, ALL dot monomials
    (no Artin-dot shortcut), every distinct state (no commutation classes), every m in the window (no parity step);
  * the coinvariant quotient: own Groebner rewriting with h_k(y_{p_k},...,y_{p_r}) (not the author's linear-algebra
    tables);
  * dim E_0(s)/rad computed a second time WITHOUT Vbar and without Lemma 11.1: E_0(s) is realised faithfully on the
    polynomials of degree <= D (D increased until the image has dimension = number of basis elements), structure
    constants by linear algebra, rank of the trace form of the REGULAR representation (= dim E/rad since p > dim E);
  * --blocks: missing types found from primitive idempotents of E_0(s) itself (regular representation), with the
    residue functional phi(z) = tr_reg(g z g)/tr_reg(g) (not from blocks of Ebar(s)).
All arithmetic mod p (default p = 1000000007, a prime different from the author's), parameters random non-zero.
"""
import sys
import json
import gzip
import time
import random
import itertools
from collections import defaultdict, Counter
from fractions import Fraction

import numpy as np


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------------------------------------------------ input
def tok(x):
    return ("r", int(x[1:])) if x[0] == "W" else ("b", int(x[1:]))


def dynkin(ct):
    t, n = ct[0], int(ct[1])
    if t == "A":
        E = [(i, i + 1) for i in range(1, n)]
    elif t == "D":
        E = [(i, i + 1) for i in range(1, n - 1)] + [(n - 2, n)]
    else:
        raise SystemExit("type %s not implemented" % t)
    return set(frozenset(e) for e in E)


# ------------------------------------------------------------------------------------------------------------ modular helpers
def inv(a, p):
    return pow(a % p, p - 2, p)


def rank_mod(rows, p):
    """rank of a list of rows (lists of ints) mod p; pure Python"""
    R = [list(r) for r in rows if any(x % p for x in r)]
    if not R:
        return 0
    rk = 0
    ncol = len(R[0])
    for c in range(ncol):
        piv = None
        for i in range(rk, len(R)):
            if R[i][c] % p:
                piv = i
                break
        if piv is None:
            continue
        R[rk], R[piv] = R[piv], R[rk]
        iv = inv(R[rk][c], p)
        R[rk] = [(x * iv) % p for x in R[rk]]
        for i in range(len(R)):
            if i != rk and R[i][c] % p:
                f = R[i][c]
                R[i] = [(x - f * y) % p for x, y in zip(R[i], R[rk])]
        rk += 1
        if rk == len(R):
            break
    return rk


def np_rank(M, p):
    """rank mod p of an int64 numpy matrix with entries in [0, p), p < 2^31 (row ops with exact int64: a*b < 2^62)"""
    A = np.array(M, dtype=np.int64) % p
    if A.size == 0:
        return 0
    nr, nc = A.shape
    r = 0
    for c in range(nc):
        if r == nr:
            break
        nz = np.nonzero(A[r:, c])[0]
        if len(nz) == 0:
            continue
        k = r + int(nz[0])
        if k != r:
            A[[r, k]] = A[[k, r]]
        A[r] = (A[r] * inv(int(A[r, c]), p)) % p
        col = A[:, c].copy()
        col[r] = 0
        idx = np.nonzero(col)[0]
        if len(idx):
            # (col_i * A[r]) mod p row by row (exact: < 2^62)
            A[idx] = (A[idx] - (col[idx, None] * A[r][None, :]) % p) % p
        r += 1
    return r


def np_mm(X, Y, p):
    """matrix product mod p, exact: split X into 15-bit halves (entries < 2^31, inner dim < 2^16)"""
    X = np.asarray(X, dtype=np.int64) % p
    Y = np.asarray(Y, dtype=np.int64) % p
    X1, X0 = X >> 15, X & ((1 << 15) - 1)
    return (((X1 @ Y) % p) * (1 << 15) + (X0 @ Y)) % p


# ------------------------------------------------------------------------------------------------------------ algebra data
class Algebra:
    """crossing degrees, bases (bijections x dot monomials), polynomial representation with MY colour order"""

    def __init__(self, ct, p, seed):
        self.ct = ct
        self.adj = dynkin(ct)
        self.p = p
        rnd = random.Random(seed)
        n = int(ct[1])
        self.r = {c: rnd.randint(1, p - 1) for c in range(1, n + 1)}
        self.t = {}
        for e in self.adj:
            a, b = sorted(e)
            self.t[(a, b)] = rnd.randint(1, p - 1)
            self.t[(b, a)] = rnd.randint(1, p - 1)
        self.u = {c: rnd.randint(1, p - 1) for c in range(1, n + 1)}
        self._bij = {}
        self._mbd = {}

    # q-degree of the crossing of two strands (README conventions)
    def cd(self, a, b):
        if a[0] == "r" and b[0] == "r":
            raise ValueError("two red strands cross")
        if a[0] == "r" or b[0] == "r":
            rr, bb = (a, b) if a[0] == "r" else (b, a)
            return 1 if rr[1] == bb[1] else 0
        if a[1] == b[1]:
            return -2
        return 1 if frozenset((a[1], b[1])) in self.adj else 0

    # MY total order (opposite to 21_probe.PR): red smallest, black colours decreasing
    @staticmethod
    def key(a):
        return -1 if a[0] == "r" else 1000 - a[1]

    def delta(self, s):
        """q-degree of the constant 1_s in MY V': pairs i < j with crossing degree 1 in the order that carries Q"""
        d = 0
        for i in range(len(s)):
            for j in range(i + 1, len(s)):
                if s[i][0] == "r" and s[j][0] == "r":
                    continue
                if self.cd(s[i], s[j]) == 1 and self.key(s[i]) > self.key(s[j]):
                    d += 1
        return d

    def degree_check(self, states, rnd, N=60):
        """x in (e_a A e_b)_m maps a monomial of y-degree k in V_a to q-degree 2k + delta(a) + m in V_b"""
        bad = n = 0
        while n < N:
            a, b = rnd.choice(states), rnd.choice(states)
            bj = self.bijections(a, b)
            if not bj:
                continue
            m = min(d for d, _ in bj) + 2 * rnd.randint(0, 2)
            X = self.basis(a, b, m)
            if not X:
                continue
            x = rnd.choice(X)
            black = [i for i in range(len(a)) if a[i][0] == "b"]
            e = [0] * len(a)
            for _ in range(rnd.randint(0, 3)):
                e[rnd.choice(black)] += 1
            g = self.act(a, x, {tuple(e): 1})
            n += 1
            if any(2 * sum(e2) + self.delta(b) != 2 * sum(e) + self.delta(a) + m for e2 in g):
                bad += 1
        log("  grading of V' (q-degree of y^e in V_s = 2|e| + delta(s)): %d elements, %d violations" % (n, bad))
        return bad

    # ---------------- polynomials: dict {exponent tuple (one slot per position, red slots 0): coefficient}
    def add(self, acc, f, c=1):
        p = self.p
        for e, v in f.items():
            w = (acc.get(e, 0) + c * v) % p
            if w:
                acc[e] = w
            else:
                acc.pop(e, None)
        return acc

    def mulmono(self, f, mono, c=1):
        p = self.p
        return {tuple(x + y for x, y in zip(e, mono)): (v * c) % p for e, v in f.items()} if c % p else {}

    def mullin(self, f, terms):
        """f * sum_k c_k y_{i_k}"""
        out = {}
        p = self.p
        for e, v in f.items():
            for i, c in terms:
                l = list(e)
                l[i] += 1
                t = tuple(l)
                w = (out.get(t, 0) + v * c) % p
                if w:
                    out[t] = w
                else:
                    out.pop(t, None)
        return out

    def dem(self, f, i, c):
        """c * (f - s_i f) / (y_i - y_{i+1})  (0-based i)"""
        out = {}
        p = self.p
        for e, v in f.items():
            a, b = e[i], e[i + 1]
            if a == b:
                continue
            sg = 1
            if a < b:
                a, b, sg = b, a, -1
            # (y_i^a y_j^b - y_i^b y_j^a)/(y_i - y_j) = (y_i y_j)^b sum_{k=0}^{a-b-1} y_i^{a-b-1-k} y_j^k
            l = list(e)
            for k in range(a - b):
                l[i] = b + (a - b - 1 - k)
                l[i + 1] = b + k
                t = tuple(l)
                w = (out.get(t, 0) + sg * v * c) % p
                if w:
                    out[t] = w
                else:
                    out.pop(t, None)
        return out

    def cross(self, s, i, f):
        """f in V_s  ->  f . psi_i  (0-based crossing of positions i, i+1); returns (target state, polynomial)"""
        a, b = s[i], s[i + 1]
        t = list(s)
        t[i], t[i + 1] = b, a
        t = tuple(t)
        if a[0] == "b" and b[0] == "b" and a[1] == b[1]:
            return t, self.dem(f, i, self.r[a[1]])
        g = {}
        for e, v in f.items():
            l = list(e)
            l[i], l[i + 1] = l[i + 1], l[i]
            g[tuple(l)] = v
        if self.key(a) < self.key(b):
            return t, g
        # multiply by Q of the target state at positions i, i+1 (strand b now at i, strand a at i+1)
        x, y = t[i], t[i + 1]
        if x[0] == "b" and y[0] == "b":
            if frozenset((x[1], y[1])) in self.adj:
                return t, self.mullin(g, [(i, self.t[(x[1], y[1])]), (i + 1, self.t[(y[1], x[1])])])
            return t, g
        if x[0] == "r":
            return t, (self.mullin(g, [(i + 1, self.u[y[1]])]) if y[1] == x[1] else g)
        return t, (self.mullin(g, [(i, self.u[x[1]])]) if x[1] == y[1] else g)

    def act(self, s, el, f):
        """el = list of (coefficient polynomial in the dots of s, word (0-based letters)); f in V_s"""
        tot = {}
        for mult, word in el:
            g = {}
            for e, c in mult.items():
                self.add(g, self.mulmono(f, e, c))
            st = s
            for i in word:
                if not g:
                    break
                st, g = self.cross(st, i, g)
            if g:
                self.add(tot, g)
        return tot

    # ---------------- bases of (e_a A e_b)_m  (Theorem A.5: x^alpha psi_w, alpha monomials in the dots of the SOURCE a)
    def bijections(self, a, b):
        kk = (a, b)
        if kk in self._bij:
            return self._bij[kk]
        n = len(a)
        reds_a = [i for i in range(n) if a[i][0] == "r"]
        reds_b = [i for i in range(n) if b[i][0] == "r"]
        out = []
        if [a[i] for i in reds_a] == [b[i] for i in reds_b] and sorted(a) == sorted(b):
            cols = sorted(set(x[1] for x in a if x[0] == "b"))
            pa = {c: [i for i in range(n) if a[i] == ("b", c)] for c in cols}
            pb = {c: [i for i in range(n) if b[i] == ("b", c)] for c in cols}
            for perms in itertools.product(*[itertools.permutations(pb[c]) for c in cols]):
                pi = [None] * n
                for i, j in zip(reds_a, reds_b):
                    pi[i] = j
                for c, pr in zip(cols, perms):
                    for i, j in zip(pa[c], pr):
                        pi[i] = j
                # degree = sum over crossing pairs; reduced word by bubble sort from the source
                d0 = 0
                for x in range(n):
                    for y in range(x + 1, n):
                        if pi[x] > pi[y]:
                            d0 += self.cd(a[x], a[y])
                arr = list(pi)
                word = []
                changed = True
                while changed:
                    changed = False
                    for i in range(n - 1):
                        if arr[i] > arr[i + 1]:
                            arr[i], arr[i + 1] = arr[i + 1], arr[i]
                            word.append(i)
                            changed = True
                out.append((d0, tuple(word)))
        self._bij[kk] = out
        return out

    def mbd(self, a, b):
        kk = (a, b)
        if kk not in self._mbd:
            bj = self.bijections(a, b)
            self._mbd[kk] = min(d for d, _ in bj) if bj else None
        return self._mbd[kk]

    def basis(self, a, b, m, dots=None):
        """list of elements [(monomial {exp: 1}, word)] spanning (e_a A e_b)_m (a basis if dots is None);
        dots: optional dict k -> list of exponent tuples to use instead of all monomials of degree k"""
        n = len(a)
        black = [i for i in range(n) if a[i][0] == "b"]
        out = []
        for d0, word in self.bijections(a, b):
            if d0 > m or (m - d0) % 2:
                continue
            k = (m - d0) // 2
            if dots is not None:
                mons = dots.get(k, [])
            else:
                mons = []
                for combo in itertools.combinations_with_replacement(black, k):
                    e = [0] * n
                    for i in combo:
                        e[i] += 1
                    mons.append(tuple(e))
            for e in mons:
                out.append([({e: 1}, word)])
        return out


# ------------------------------------------------------------------------------------------------------------ coinvariants
class Coinv:
    """V_s / Lambda_+ V_s by Groebner rewriting: for the positions p_1 < ... < p_r of one colour, lex order
    y_{p_1} > ... > y_{p_r}, Groebner basis h_k(y_{p_k}, ..., y_{p_r}) (k = 1..r), leading term y_{p_k}^k."""

    def __init__(self, alg):
        self.A = alg
        self.p = alg.p
        self._g = {}
        self._nf = {}

    def groups(self, s):
        if s not in self._g:
            g = defaultdict(list)
            for i, a in enumerate(s):
                if a[0] == "b":
                    g[a[1]].append(i)
            self._g[s] = [tuple(v) for _, v in sorted(g.items())]
        return self._g[s]

    def nf_group(self, ex):
        """normal form of the monomial prod_k z_k^{ex[k]} in k[z_1..z_r]/(sym_+) as dict {exp: coeff}"""
        if ex in self._nf:
            return self._nf[ex]
        r = len(ex)
        p = self.p
        k = next((k for k in range(r) if ex[k] >= k + 1), None)
        if k is None:
            res = {ex: 1}
        else:
            # z_k^{k+1} (0-based k: leading term of h_{k+1}(z_k..z_{r-1})) = - (h_{k+1} - z_k^{k+1})
            res = {}
            base = list(ex)
            base[k] -= k + 1
            deg = k + 1
            for combo in itertools.combinations_with_replacement(range(k, r), deg):
                if all(c == k for c in combo):
                    continue
                e = list(base)
                for c in combo:
                    e[c] += 1
                for e2, v in self.nf_group(tuple(e)).items():
                    w = (res.get(e2, 0) - v) % p
                    if w:
                        res[e2] = w
                    else:
                        res.pop(e2, None)
        self._nf[ex] = res
        return res

    def reduce(self, s, f):
        p = self.p
        out = {}
        G = self.groups(s)
        for e, v in f.items():
            terms = [(list(e), v)]
            for pos in G:
                nf = self.nf_group(tuple(e[q] for q in pos))
                new = []
                for (ee, vv) in terms:
                    for se, c in nf.items():
                        l2 = list(ee)
                        for q, a in zip(pos, se):
                            l2[q] = a
                        new.append((l2, vv * c % p))
                terms = new
                if not terms:
                    break
            for ee, vv in terms:
                t = tuple(ee)
                w = (out.get(t, 0) + vv) % p
                if w:
                    out[t] = w
                else:
                    out.pop(t, None)
        return out

    def artin(self, s):
        n = len(s)
        G = self.groups(s)
        per = [[(pos, a) for a in itertools.product(*[range(k + 1) for k in range(len(pos))])] for pos in G]
        out = []
        for combo in itertools.product(*per):
            e = [0] * n
            for pos, a in combo:
                for q, x in zip(pos, a):
                    e[q] = x
            out.append(tuple(e))
        return sorted(out, key=lambda e: (sum(e), e))

    def selftest(self, rnd, N=50):
        """the Groebner basis: e_j * monomial reduces to 0; the normal forms are Artin monomials; dim = r!"""
        bad = 0
        from math import factorial
        for r in (1, 2, 3, 4):
            arts = set()
            for e in itertools.product(*[range(k + 1) for k in range(r)]):
                arts.add(e)
            assert len(arts) == factorial(r)
            for _ in range(N):
                j = rnd.randint(1, r)
                mono = tuple(rnd.randint(0, 3) for _ in range(r))
                acc = {}
                for S in itertools.combinations(range(r), j):
                    e = list(mono)
                    for q in S:
                        e[q] += 1
                    for e2, v in self.nf_group(tuple(e)).items():
                        acc[e2] = (acc.get(e2, 0) + v) % self.p
                if any(acc.values()):
                    bad += 1
                for e2 in self.nf_group(mono):
                    if e2 not in arts:
                        bad += 1
        return bad


# ------------------------------------------------------------------------------------------------------------ the brane
class Brane:
    def __init__(self, path, alg):
        raw = json.load(gzip.open(path, "rt") if path.endswith(".gz") else open(path))
        self.raw = raw
        A = self.A = alg
        p = A.p
        self.st = [tuple(tok(x) for x in pr["state"]) for pr in raw["projectives"]]
        self.h = [int(pr["h"]) for pr in raw["projectives"]]
        self.nv = len(self.st)
        self.out = defaultdict(list)
        self.comp_deg = {}
        bad_hom = 0
        for s, t, terms in raw["differential"]:
            S = self.st[s]
            el = []
            degs = set()
            for word, mono, cf in terms:
                fr = Fraction(cf)
                c = fr.numerator * inv(fr.denominator, p) % p
                e = [0] * len(S)
                dd = 0
                for var, ex in mono.items():
                    ex = int(ex)
                    parts = var.split("_")
                    if parts[0] == "x":
                        col, idx = int(parts[1]), int(parts[2])
                        q = [j for j in range(len(S)) if S[j] == ("b", col)][idx - 1]
                        e[q] += ex
                        dd += 2 * ex
                    elif parts[0] == "r":
                        c = c * pow(A.r[int(parts[1])], ex, p) % p
                    elif parts[0] == "t":
                        c = c * pow(A.t[(int(parts[1]), int(parts[2]))], ex, p) % p
                    elif parts[0] == "u":
                        c = c * pow(A.u[int(parts[1])], ex, p) % p
                    else:
                        raise ValueError(var)
                # q-degree of the word (my crossing table) and its end state
                st = S
                for i in word:
                    i0 = i - 1
                    dd += A.cd(st[i0], st[i0 + 1])
                    l = list(st)
                    l[i0], l[i0 + 1] = l[i0 + 1], l[i0]
                    st = tuple(l)
                assert st == self.st[t], "word does not end at the target state"
                degs.add(dd)
                el.append(({tuple(e): c}, tuple(i - 1 for i in word)))
            if len(degs) != 1:
                bad_hom += 1
            self.comp_deg[(s, t)] = min(degs)
            self.out[s].append((t, el))
        # Delta: deg d_vw = Delta(v) - Delta(w); normalise Delta(0) = h(0)
        D = {0: self.h[0]}
        nb = defaultdict(list)
        for (s, t), d in self.comp_deg.items():
            nb[s].append((t, -d))
            nb[t].append((s, d))
        todo = [0]
        incons = 0
        while todo:
            a = todo.pop()
            for b, dd in nb[a]:
                if b not in D:
                    D[b] = D[a] + dd
                    todo.append(b)
                elif D[b] != D[a] + dd:
                    incons += 1
        assert len(D) == self.nv, "brane not connected"
        self.Delta = [D[v] for v in range(self.nv)]
        log("brane %s: %d vertices, %d entries, %d distinct states; inhomogeneous entries %d, degree inconsistencies %d; "
            "Delta_q - h values %s" % (path.split("/")[-1], self.nv, len(raw["differential"]), len(set(self.st)), bad_hom,
                                       incons, dict(Counter(self.Delta[v] - self.h[v] for v in range(self.nv)))))

    def d2_check(self, rnd, nsrc=None, negdouble=False):
        """d^2 = 0 in MY representation, on random test polynomials at every (or nsrc random) sources"""
        A = self.A
        srcs = list(range(self.nv)) if nsrc is None else rnd.sample(range(self.nv), min(nsrc, self.nv))
        bad = tested = 0
        out = self.out
        if negdouble:
            # negative control: double the coefficient of the first entry that occurs in some d^2
            for s in range(self.nv):
                for (t, el) in out[s]:
                    if out[t]:
                        mult, w = el[0]
                        el[0] = ({e: (2 * c) % A.p for e, c in mult.items()}, w)
                        break
                else:
                    continue
                break
        for s in srcs:
            S = self.st[s]
            black = [i for i in range(len(S)) if S[i][0] == "b"]
            f = {}
            for _ in range(3):
                e = [0] * len(S)
                for _ in range(rnd.randint(0, 2)):
                    e[rnd.choice(black)] += 1
                A.add(f, {tuple(e): rnd.randint(1, A.p - 1)})
            tot = defaultdict(dict)
            for (t, el) in out[s]:
                g = A.act(S, el, f)
                for (u, el2) in out[t]:
                    A.add(tot[u], A.act(self.st[t], el2, g))
            tested += 1
            if any(tot[u] for u in tot):
                bad += 1
        log("  d^2 = 0 in the referee's representation V' (opposite colour order): %d sources tested, %d failures%s" % (
            tested, bad, " [NEGATIVE CONTROL: one coefficient doubled]" if negdouble else ""))
        return bad


# ------------------------------------------------------------------------------------------------------------ probes
def const(f, n):
    if not f:
        return 0
    z = (0,) * n
    assert len(f) == 1 and z in f, "not a constant: %s" % (list(f.items())[:3],)
    return f[z]


class Prober:
    def __init__(self, B):
        self.B = B
        self.A = B.A
        self.p = B.A.p
        self.cache = {}

    def _vbar_pairing(self, t, sv, X, Y, U, CV, pair):
        """Vbar' mode: (1) a basis of span{(U_i . x)_i reduced in Vbar'_sv : x in X} (the pairing depends on x only through
        it); (2) stream the y's, keep independent columns of the pairing, stop at full rank; (3) a row basis.
        Returns (rank, kept row tuples, pivot ys) or None."""
        A, p = self.A, self.p
        ech = {}
        basisF = []
        for x in X:
            fs = [CV.reduce(sv, A.act(t, x, u)) for u in U]
            vec = {(i, e): c for i, f in enumerate(fs) for e, c in f.items()}
            comb = [dict(f) for f in fs]
            while vec:
                lead = max(vec)
                if lead not in ech:
                    break
                rv, rf = ech[lead]
                c = vec[lead]
                for kk, a in rv.items():
                    w = (vec.get(kk, 0) - c * a) % p
                    if w:
                        vec[kk] = w
                    else:
                        vec.pop(kk, None)
                comb = [A.add(f1, f2, -c) for f1, f2 in zip(comb, rf)]
            if not vec:
                continue
            lead = max(vec)
            iv = inv(vec[lead], p)
            rv = {kk: (a * iv) % p for kk, a in vec.items()}
            rf = [{e: (c2 * iv) % p for e, c2 in f.items()} for f in comb]
            ech[lead] = (rv, rf)
            basisF.append(rf)
        if not basisF:
            return None
        nb = len(basisF)
        cols, ys, cpiv = [], [], {}
        for y in Y:
            col = [pair(b, y, sv) for b in basisF]
            if not any(col):
                continue
            cc = list(col)
            for r_, pc in cpiv.items():
                if cc[r_]:
                    lam = cc[r_]
                    cc = [(a - lam * b) % p for a, b in zip(cc, pc)]
            lead = next((j for j in range(nb) if cc[j]), None)
            if lead is None:
                continue
            iv = inv(cc[lead], p)
            cc = [(a * iv) % p for a in cc]
            for r_ in list(cpiv):
                if cpiv[r_][lead]:
                    lam = cpiv[r_][lead]
                    cpiv[r_] = [(a - lam * b) % p for a, b in zip(cpiv[r_], cc)]
            cpiv[lead] = cc
            cols.append(col)
            ys.append(y)
            if len(cpiv) == nb:
                break
        r = len(cpiv)
        if r == 0:
            return None
        rows_keep, chosen = [], []
        for i in range(nb):
            cand = chosen + [[cols[j][i] for j in range(r)]]
            if rank_mod(cand, p) > len(chosen):
                chosen = cand
                rows_keep.append(basisF[i])
            if len(chosen) == r:
                break
        assert len(rows_keep) == r
        return (r, rows_keep, ys)

    def run(self, t, U=None, Cf=None, CV=None):
        """probe at state t with functional phi(z) = sum_i Cf_i(U_i . z) (default U = [1_t], Cf = constant term).
        CV given: the functional is evaluated on the coinvariant normal form (Vbar' probes, Lemma 11.4).
        Returns dict (h, a) -> (n0, mult), footprint tuple, spans {(v, m): rank}"""
        A, B, p = self.A, self.B, self.p
        A._bij.clear()
        A._mbd.clear()
        n = len(t)
        if U is None:
            U = [{(0,) * n: 1}]
            Cf = [{(0,) * n: 1}]

        def pair(fs, y, sv):
            tot = 0
            for f, c in zip(fs, Cf):
                if not f:
                    continue
                g = A.act(sv, y, f)
                if CV is not None:
                    g = CV.reduce(t, g)
                for e, v in g.items():
                    w = c.get(e)
                    if w:
                        tot += v * w
            return tot % p

        per_state = {}
        data = {}
        if CV is not None:
            # degree window of Lemma 11.4 for MY V': U_i . x vanishes in Vbar'_v outside q-degrees delta(v)..delta(v)+2N_0
            N0 = sum(len(g) * (len(g) - 1) // 2 for g in CV.groups(t))
            ds = [sum(e) for u in U for e in u]
            dlo, dhi = 2 * min(ds) + A.delta(t), 2 * max(ds) + A.delta(t)
        for v in range(B.nv):
            sv = B.st[v]
            lo, hi0 = A.mbd(t, sv), A.mbd(sv, t)
            if lo is None:
                continue
            hi = -hi0
            if CV is not None:
                dv = A.delta(sv)
                lo, hi = max(lo, dv - dhi), min(hi, dv + 2 * N0 - dlo)
            for m in range(lo, hi + 1):
                key = (sv, m)
                if key not in per_state:
                    X = A.basis(t, sv, m)
                    Y = A.basis(sv, t, -m)
                    if not X or not Y:
                        per_state[key] = None
                        continue
                    if CV is not None:
                        per_state[key] = self._vbar_pairing(t, sv, X, Y, U, CV, pair)
                        if per_state[key] is not None:
                            data[(v, m)] = per_state[key]
                        continue
                    # rows: tuples (U_i . x); keep a row basis of the pairing matrix
                    rows, keep = [], []
                    piv = {}
                    for x in X:
                        fs = [A.act(t, x, u) for u in U]
                        if not any(fs):
                            continue
                        row = [pair(fs, y, sv) for y in Y]
                        r = list(row)
                        for c, pr in piv.items():
                            if r[c]:
                                lam = r[c]
                                r = [(a - lam * b) % p for a, b in zip(r, pr)]
                        lead = next((j for j in range(len(Y)) if r[j]), None)
                        if lead is None:
                            continue
                        iv = inv(r[lead], p)
                        r = [(a * iv) % p for a in r]
                        for c in list(piv):
                            if piv[c][lead]:
                                lam = piv[c][lead]
                                piv[c] = [(a - lam * b) % p for a, b in zip(piv[c], r)]
                        piv[lead] = r
                        keep.append(fs)
                        rows.append(row)
                        if len(piv) == len(Y):
                            break
                    rk = len(piv)
                    if rk == 0:
                        per_state[key] = None
                        continue
                    cols = sorted(piv)
                    # the kept rows restricted to the pivot columns must be invertible
                    assert rank_mod([[rw[j] for j in cols] for rw in rows], p) == rk
                    per_state[key] = (rk, keep, [Y[j] for j in cols])
                if per_state[key] is not None:
                    data[(v, m)] = per_state[key]
        blocks = defaultdict(lambda: defaultdict(list))
        for (v, m) in data:
            blocks[B.Delta[v] + m][B.h[v]].append((v, m))
        res = {}
        for a, byh in blocks.items():
            rk = {}
            for hh in byh:
                if hh - 1 not in byh:
                    continue
                tgt = {w: mw for (w, mw) in byh[hh - 1]}
                cidx, c0 = {}, 0
                for (w, mw) in byh[hh - 1]:
                    cidx[w] = c0
                    c0 += data[(w, mw)][0]
                rows = []
                for (v, mv) in byh[hh]:
                    for fs in data[(v, mv)][1]:
                        row = [0] * c0
                        for (w, el) in B.out[v]:
                            if w not in tgt:
                                continue
                            gs = [A.act(B.st[v], el, f) if f else {} for f in fs]
                            if not any(gs):
                                continue
                            for j, y in enumerate(data[(w, tgt[w])][2]):
                                row[cidx[w] + j] = (row[cidx[w] + j] + pair(gs, y, B.st[w])) % p
                        rows.append(row)
                rk[hh] = rank_mod(rows, p) if rows and c0 else 0
            for hh, lst in byh.items():
                n0 = sum(data[k][0] for k in lst)
                mult = n0 - rk.get(hh, 0) - rk.get(hh + 1, 0)
                assert mult >= 0
                res[(hh, a)] = (n0, mult)
        m0 = min(m for (v, m) in data) if data else 0
        fp = tuple(sorted((v, m - m0, data[(v, m)][0]) for (v, m) in data))
        spans = {(v, m): data[(v, m)][0] for (v, m) in data}
        return res, fp, spans, m0


def summarise_row(res, m0):
    surv = sorted((hh, a, mm) for (hh, a), (n0, mm) in res.items() if mm)
    offs = Counter(a - hh for (hh, a, mm) in surv for _ in range(mm))
    n0 = sum(x[0] for x in res.values())
    norm = tuple((hh, a - m0, mm) for (hh, a, mm) in surv)
    return surv, offs, n0, norm


# ------------------------------------------------------------------------------------------------------------ certificates
def ebar_trace_rank(A, CV, s, want_mats=False):
    """rank of tau(a, b) = tr_{Vbar_s}(ab) on the image of E_0(s) (full basis of E_0(s), all dot monomials)"""
    p = A.p
    art = CV.artin(s)
    idx = {e: i for i, e in enumerate(art)}
    X = A.basis(s, s, 0)
    A._bij.pop((s, s), None)
    mats = []
    for x in X:
        M = np.zeros((len(art), len(art)), dtype=np.int64)
        for i, b in enumerate(art):
            g = CV.reduce(s, A.act(s, x, {b: 1}))
            for e, c in g.items():
                j = idx[e]
                assert sum(e) == sum(b), "E_0 does not preserve the y-degree"
                M[i, j] = c
        mats.append(M)
    if not mats:
        return 0, 0, len(X)
    V = np.stack([M.reshape(-1) for M in mats])
    dimE = np_rank(V, p)
    Vt = np.stack([M.T.reshape(-1) for M in mats])
    G = np_mm(V, Vt.T, p)              # G_ij = sum_kl M_i[k,l] M_j[l,k] = tr(M_i M_j)
    if want_mats:
        return np_rank(G, p), dimE, len(X), mats, art
    return np_rank(G, p), dimE, len(X)


def vbar_blocks(A, CV, s, rnd, tries=40):
    """primitive idempotents of Ebar'(s) (image of E_0(s) on Vbar'_s), each with trace-form rank 1 on its corner,
    grouped into classes by the trace pairing; returns (classes [(size, U, Cf)], rank tau, ok)"""
    p = A.p
    rk, dimE, nX, mats, art = ebar_trace_rank(A, CV, s, want_mats=True)
    n = len(art)
    V = np.stack([M.reshape(-1) for M in mats])
    rb = row_basis(V, p)
    Bs = [rb[i].reshape(n, n) for i in range(rb.shape[0])]

    def trrank(C):
        X = np.stack([c.reshape(-1) for c in C])
        Y = np.stack([c.T.reshape(-1) for c in C])
        return np_rank(np_mm(X, Y.T, p), p)

    prims, fails = [], []

    def split(e):
        corner = [np_mm(np_mm(e, Bm, p), e, p) for Bm in Bs]
        if trrank(corner) == 1:
            prims.append(e)
            return
        for _ in range(tries):
            z = np.zeros((n, n), dtype=np.int64)
            for C in corner:
                z = (z + rnd.randint(0, p - 1) * C) % p
            ev = factor_split(z, p)
            parts = []
            for lam, Pr in ev:
                f = np_mm(np_mm(e, Pr, p), e, p)
                if f.any():
                    parts.append(f)
            tot = np.zeros((n, n), dtype=np.int64)
            for f in parts:
                tot = (tot + f) % p
            if len(parts) > 1 and np.array_equal(tot, e % p):
                for f in parts:
                    split(f)
                return
        fails.append(e)

    split(np.eye(n, dtype=np.int64))
    cls = []
    for e in prims:
        for c in cls:
            f = c[0]
            X = np.stack([np_mm(np_mm(e, Bm, p), f, p).reshape(-1) for Bm in Bs])
            Y = np.stack([np_mm(np_mm(f, Bm, p), e, p).T.reshape(-1) for Bm in Bs])
            if np_mm(X, Y.T, p).any():
                c.append(e)
                break
        else:
            cls.append([e])
    out = []
    for c in cls:
        e = c[0]
        R = row_basis(e, p)                       # rows: basis of the image (row convention f -> f e)
        # C with e = C R: rows of e are combinations of rows of R
        piv = [int(np.nonzero(r)[0][0]) for r in R]
        C = e[:, piv] % p                         # R is in rref with identity at the pivot columns
        U = [{art[j]: int(R[i, j]) for j in range(n) if R[i, j]} for i in range(R.shape[0])]
        Cf = [{art[j]: int(C[j, i]) for j in range(n) if C[j, i]} for i in range(R.shape[0])]
        out.append((len(c), U, Cf))
    ok = (not fails) and sum(sz * sz for sz, _, _ in out) == rk
    return out, rk, ok


def faithful_rep(A, s, X, Dmax=12):
    """matrices of the basis X of E_0(s) on W = polynomials of degree <= D in V_s, D minimal with a faithful image"""
    p = A.p
    n = len(s)
    black = [i for i in range(n) if s[i][0] == "b"]
    for D in range(0, Dmax + 1):
        mons = []
        for d in range(D + 1):
            for combo in itertools.combinations_with_replacement(black, d):
                e = [0] * n
                for i in combo:
                    e[i] += 1
                mons.append(tuple(e))
        idx = {e: i for i, e in enumerate(mons)}
        mats = []
        for x in X:
            M = np.zeros((len(mons), len(mons)), dtype=np.int64)
            for i, b in enumerate(mons):
                for e, c in A.act(s, x, {b: 1}).items():
                    M[i, idx[e]] = c
            mats.append(M)
        V = np.stack([M.reshape(-1) for M in mats])
        if np_rank(V, p) == len(X):
            return D, mons, mats
    raise RuntimeError("no faithful truncation up to degree %d at %s" % (Dmax, s))


def solve_coords(Vrows, piv_cols, Minv, target, p):
    """coordinates c with sum_k c_k Vrows[k] = target, using an invertible column submatrix"""
    tv = np.asarray(target, dtype=np.int64)[piv_cols] % p
    return np_mm(tv[None, :], Minv, p)[0]


def np_inv(M, p):
    n = M.shape[0]
    A = np.concatenate([np.array(M, dtype=np.int64) % p, np.eye(n, dtype=np.int64)], axis=1)
    r = 0
    for c in range(n):
        nz = np.nonzero(A[r:, c])[0]
        assert len(nz), "singular"
        k = r + int(nz[0])
        if k != r:
            A[[r, k]] = A[[k, r]]
        A[r] = (A[r] * inv(int(A[r, c]), p)) % p
        col = A[:, c].copy()
        col[r] = 0
        idx = np.nonzero(col)[0]
        if len(idx):
            A[idx] = (A[idx] - (col[idx, None] * A[r][None, :]) % p) % p
        r += 1
    return A[:, n:]


def pivots(V, p):
    """pivot columns of the row space of V (rows independent)"""
    A = np.array(V, dtype=np.int64) % p
    nr, nc = A.shape
    piv = []
    r = 0
    for c in range(nc):
        if r == nr:
            break
        nz = np.nonzero(A[r:, c])[0]
        if len(nz) == 0:
            continue
        k = r + int(nz[0])
        if k != r:
            A[[r, k]] = A[[k, r]]
        A[r] = (A[r] * inv(int(A[r, c]), p)) % p
        col = A[:, c].copy()
        col[r] = 0
        idx = np.nonzero(col)[0]
        if len(idx):
            A[idx] = (A[idx] - (col[idx, None] * A[r][None, :]) % p) % p
        piv.append(c)
        r += 1
    return piv


class RegularE0:
    """E_0(s) as an abstract algebra: basis X, structure constants from a faithful truncation of V_s"""

    def __init__(self, A, s):
        self.A, self.s = A, s
        p = self.p = A.p
        self.X = A.basis(s, s, 0)
        self.n = len(self.X)
        self.D, self.mons, self.mats = faithful_rep(A, s, self.X)
        V = np.stack([M.reshape(-1) for M in self.mats])
        self.V = V
        self.piv = pivots(V, p)
        self.Minv = np_inv(V[:, self.piv], p)
        n = self.n
        # structure constants C[i, j, :] = coords of x_i x_j (matrix M_i M_j, right action: first i then j)
        C = np.zeros((n, n, n), dtype=np.int64)
        for i in range(n):
            for j in range(n):
                P = np_mm(self.mats[i], self.mats[j], p).reshape(-1)
                C[i, j] = solve_coords(V, self.piv, self.Minv, P, p)
        self.C = C
        # right regular representation: R_j[i, k] = coeff of x_k in x_i x_j;  tr R_j = sum_i C[i, j, i]
        self.trR = np.array([sum(int(C[i, j, i]) for i in range(n)) % p for j in range(n)], dtype=np.int64)

    def mul(self, a, b):
        p = self.p
        out = np.zeros(self.n, dtype=np.int64)
        for i in np.nonzero(a)[0]:
            ai = int(a[i])
            row = np_mm(b[None, :], self.C[i], p)[0]       # sum_j b_j C[i, j, :]
            out = (out + ai * row) % p
        return out

    def trace_reg(self, a):
        return int(np_mm(a[None, :], self.trR[:, None], self.p)[0, 0])

    def rad_quotient_dim(self):
        """rank of the regular trace form tr(R_{x_i x_j}) = dim E/rad  (p > dim E)"""
        p, n = self.p, self.n
        G = np.zeros((n, n), dtype=np.int64)
        for i in range(n):
            G[i] = np_mm(self.C[i], self.trR[:, None], p)[:, 0]
        return np_rank(G, p)

    def coords_of_matrix(self, M):
        return solve_coords(self.V, self.piv, self.Minv, M.reshape(-1), self.p)

    # ---- primitive idempotents (Fitting idempotents of random elements in the regular representation)
    def left_mult_matrix(self, a):
        """matrix of b -> a b (row convention on coordinate vectors: (b) -> b L_a)"""
        p, n = self.p, self.n
        L = np.zeros((n, n), dtype=np.int64)
        for j in range(n):
            e = np.zeros(n, dtype=np.int64)
            e[j] = 1
            L[j] = self.mul(a, e)
        return L

    def corner_dim_rad(self, g):
        """dim (g E g)/rad via the regular trace form restricted to gEg"""
        p, n = self.p, self.n
        # basis of g E g: images g x_i g
        vecs = []
        for i in range(n):
            e = np.zeros(n, dtype=np.int64)
            e[i] = 1
            vecs.append(self.mul(self.mul(g, e), g))
        V = np.stack(vecs)
        piv = pivots(V.T, p)  # not used
        rows = []
        for a in vecs:
            rows.append([self.trace_reg(self.mul(a, b)) for b in vecs])
        return np_rank(np.array(rows, dtype=np.int64), p)

    def primitive_idempotents(self, rnd, tries=30):
        """complete set of orthogonal primitive idempotents with residue field kappa (corner check), as coordinates"""
        p, n = self.p, self.n
        one = self.coords_of_matrix(np.eye(len(self.mons), dtype=np.int64))
        prims, fails = [], []

        def poly_in(a, coeffs):
            # sum_k coeffs[k] a^k
            out = np.zeros(n, dtype=np.int64)
            pw = one.copy()
            for c in coeffs:
                out = (out + int(c) * pw) % p
                pw = self.mul(pw, a)
            return out

        def split(g):
            if self.corner_dim_rad(g) == 1:
                prims.append(g)
                return
            for _ in range(tries):
                z = np.zeros(n, dtype=np.int64)
                for i in range(n):
                    e = np.zeros(n, dtype=np.int64)
                    e[i] = 1
                    z = (z + rnd.randint(0, p - 1) * self.mul(self.mul(g, e), g)) % p
                # minimal polynomial of z acting by left multiplication on E g ... use the matrix L_z on gEg via E
                L = self.left_mult_matrix(z)
                # characteristic decomposition by eigenvalues in kappa: generalised eigenspaces of L
                ev = eigen_split(L, p)
                parts = []
                for lam, Pr in ev:
                    # idempotent e_lam = polynomial in z: Pr is the projector on coordinates; its value at 'one' times g
                    e = self.mul(g, np_mm(one[None, :], Pr, p)[0])   # e = (one) Pr  -> element; multiply by g
                    e = self.mul(e, g)
                    if e.any():
                        parts.append(e)
                if len(parts) > 1:
                    for e in parts:
                        split(e)
                    return
            fails.append(g)

        split(one)
        tot = np.zeros(n, dtype=np.int64)
        for g in prims:
            tot = (tot + g) % p
        if fails or not np.array_equal(tot % p, one % p):
            fails.append("prims do not sum to 1")
        return prims, fails


def eigen_split(L, p):
    """for the matrix L (row convention) with all eigenvalues in GF(p) (else returns []), the projectors onto the
    generalised eigenspaces (polynomials in L), as list of (eigenvalue, projector matrix).  Eigenvalues are found as
    roots of the characteristic polynomial by trial over the values L takes on a Krylov basis -- here simply by
    computing the char poly mod p and its roots by gcd with x^p - x."""
    n = L.shape[0]
    cp = charpoly(L, p)
    roots = poly_roots(cp, p)
    out = []
    I = np.eye(n, dtype=np.int64)
    for lam in roots:
        N = (L - lam * I) % p
        Nn = matpow(N, n, p)
        # generalised eigenspace = left kernel of Nn (row convention f -> f L); projector along image of Nn
        K = left_kernel(Nn, p)
        if K.shape[0] == 0:
            continue
        Im = row_basis(Nn, p)
        Bc = np.concatenate([K, Im], axis=0) if Im.shape[0] else K
        if Bc.shape[0] != n:
            return []
        Dm = np.zeros((n, n), dtype=np.int64)
        for i in range(K.shape[0]):
            Dm[i, i] = 1
        Pr = np_mm(np_mm(np_inv(Bc, p), Dm, p), Bc, p)
        out.append((lam, Pr))
    return out


def poly_at_matrix(f, Z, p):
    """f(Z) for f given by coefficients low to high (Horner)"""
    n = Z.shape[0]
    R = np.zeros((n, n), dtype=np.int64)
    I = np.eye(n, dtype=np.int64)
    for c in reversed(f):
        R = (np_mm(R, Z, p) + int(c) * I) % p
    return R


def poly_deriv(f, p):
    return [(i * f[i]) % p for i in range(1, len(f))]


def factor_split(Z, p):
    """projectors (polynomials in Z) onto the Fitting components of coprime factors of the characteristic polynomial
    of Z: one per root in GF(p), and one per degree d >= 2 for the product of the irreducible factors of degree d
    (distinct-degree factorisation of the squarefree part).  Their sum is the identity."""
    n = Z.shape[0]
    cp = charpoly(Z, p)
    while len(cp) and cp[-1] == 0:
        cp.pop()
    g = poly_gcd(cp, poly_deriv(cp, p), p)
    sq = poly_div(cp, g, p) if len(g) > 1 else list(cp)
    iv = inv(sq[-1], p)
    sq = [(c * iv) % p for c in sq]
    factors = []
    rest = list(sq)
    d = 1
    xpow = [0, 1]
    while len(rest) > 1:
        if 2 * d > len(rest) - 1:
            factors.append((len(rest) - 1, rest))
            break
        xpow = poly_powmod(xpow, p, rest, p)            # x^(p^d) mod rest
        h = [(a - b) % p for a, b in itertools.zip_longest(xpow, [0, 1], fillvalue=0)]
        gd = poly_gcd(rest, h, p)
        if len(gd) > 1:
            if d == 1:
                for lam in poly_roots(gd, p):
                    factors.append((1, [(-lam) % p, 1]))
            else:
                factors.append((d, gd))
            rest = poly_div(rest, gd, p)
            xpow = poly_mod(xpow, rest, p) if len(rest) > 1 else [0]
        d += 1
    out = []
    for deg, f in factors:
        N = matpow(poly_at_matrix(f, Z, p), n, p)
        K = left_kernel(N, p)
        if K.shape[0] == 0:
            continue
        Im = row_basis(N, p)
        Bc = np.concatenate([K, Im], axis=0) if Im.shape[0] else K
        if Bc.shape[0] != n:
            return []
        Dm = np.zeros((n, n), dtype=np.int64)
        for i in range(K.shape[0]):
            Dm[i, i] = 1
        out.append((deg, np_mm(np_mm(np_inv(Bc, p), Dm, p), Bc, p)))
    return out


def matpow(M, k, p):
    R = np.eye(M.shape[0], dtype=np.int64)
    B = M % p
    while k:
        if k & 1:
            R = np_mm(R, B, p)
        B = np_mm(B, B, p)
        k >>= 1
    return R


def row_basis(M, p):
    A = np.array(M, dtype=np.int64) % p
    nr, nc = A.shape
    r = 0
    for c in range(nc):
        if r == nr:
            break
        nz = np.nonzero(A[r:, c])[0]
        if len(nz) == 0:
            continue
        k = r + int(nz[0])
        if k != r:
            A[[r, k]] = A[[k, r]]
        A[r] = (A[r] * inv(int(A[r, c]), p)) % p
        col = A[:, c].copy()
        col[r] = 0
        idx = np.nonzero(col)[0]
        if len(idx):
            A[idx] = (A[idx] - (col[idx, None] * A[r][None, :]) % p) % p
        r += 1
    return A[:r]


def left_kernel(M, p):
    """basis of {f : f M = 0}"""
    n = M.shape[0]
    R = row_basis(M.T, p)            # rref of M^T
    piv = []
    for row in R:
        piv.append(int(np.nonzero(row)[0][0]))
    free = [j for j in range(n) if j not in piv]
    K = np.zeros((len(free), n), dtype=np.int64)
    for a, fj in enumerate(free):
        K[a, fj] = 1
        for row, pc in zip(R, piv):
            K[a, pc] = (-int(row[fj])) % p
    return K


def charpoly(M, p):
    """characteristic polynomial mod p by the Hessenberg-free Faddeev-LeVerrier is invalid mod small p; use the
    Berkowitz-free approach: evaluate det(xI - M) at n+1 points and interpolate"""
    n = M.shape[0]
    xs = list(range(1, n + 2))
    vals = [det_mod((x * np.eye(n, dtype=np.int64) - M) % p, p) for x in xs]
    # Lagrange interpolation -> coefficients (low to high)
    coeffs = [0] * (n + 1)
    for i, (xi, yi) in enumerate(zip(xs, vals)):
        num = [1]
        den = 1
        for j, xj in enumerate(xs):
            if j == i:
                continue
            num = poly_mul(num, [(-xj) % p, 1], p)
            den = den * (xi - xj) % p
        c = yi * inv(den, p) % p
        for k in range(len(num)):
            coeffs[k] = (coeffs[k] + c * num[k]) % p
    return coeffs


def det_mod(M, p):
    A = np.array(M, dtype=np.int64) % p
    n = A.shape[0]
    d = 1
    for c in range(n):
        nz = np.nonzero(A[c:, c])[0]
        if len(nz) == 0:
            return 0
        k = c + int(nz[0])
        if k != c:
            A[[c, k]] = A[[k, c]]
            d = -d
        d = d * int(A[c, c]) % p
        iv = inv(int(A[c, c]), p)
        f = (A[c + 1:, c] * iv) % p
        A[c + 1:] = (A[c + 1:] - (f[:, None] * A[c][None, :]) % p) % p
    return d % p


def poly_mul(a, b, p):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] = (out[i + j] + x * y) % p
    return out


def poly_mod(a, b, p):
    a = list(a)
    while len(a) and a[-1] == 0:
        a.pop()
    b = list(b)
    while len(b) and b[-1] == 0:
        b.pop()
    ib = inv(b[-1], p)
    while len(a) >= len(b):
        c = a[-1] * ib % p
        sh = len(a) - len(b)
        for i in range(len(b)):
            a[sh + i] = (a[sh + i] - c * b[i]) % p
        while len(a) and a[-1] == 0:
            a.pop()
    return a


def poly_gcd(a, b, p):
    a = list(a)
    b = list(b)
    while len(b) and b[-1] == 0:
        b.pop()
    while b:
        a, b = b, poly_mod(a, b, p)
    while len(a) and a[-1] == 0:
        a.pop()
    return a


def poly_powmod(base, e, mod, p):
    r = [1]
    b = poly_mod(base, mod, p)
    while e:
        if e & 1:
            r = poly_mod(poly_mul(r, b, p), mod, p)
        b = poly_mod(poly_mul(b, b, p), mod, p)
        e >>= 1
    return r


def poly_roots(f, p):
    """roots in GF(p) of f (coefficients low to high), by gcd with x^p - x and equal-degree splitting"""
    xp = poly_powmod([0, 1], p, f, p)
    g = poly_gcd(f, [(a - b) % p for a, b in itertools.zip_longest(xp, [0, 1], fillvalue=0)], p)
    roots = []
    rnd = random.Random(1)

    def rec(g):
        if len(g) <= 1:
            return
        if len(g) == 2:
            roots.append((-g[0] * inv(g[1], p)) % p)
            return
        while True:
            a = rnd.randint(0, p - 1)
            h = poly_powmod([a, 1], (p - 1) // 2, g, p)
            h = [(c - (1 if i == 0 else 0)) % p for i, c in enumerate(h + [0] * (1 - len(h)))] if h else [p - 1]
            d = poly_gcd(g, h, p)
            if 1 < len(d) < len(g):
                rec(d)
                q = poly_div(g, d, p)
                rec(q)
                return

    rec(g)
    return sorted(set(roots))


def poly_div(a, b, p):
    a = list(a)
    b = list(b)
    ib = inv(b[-1], p)
    q = [0] * (len(a) - len(b) + 1)
    while len(a) >= len(b) and any(a):
        c = a[-1] * ib % p
        sh = len(a) - len(b)
        q[sh] = c
        for i in range(len(b)):
            a[sh + i] = (a[sh + i] - c * b[i]) % p
        while len(a) and a[-1] == 0:
            a.pop()
    return q


def relcheck(A, rnd, ntest=4):
    """the relations of README_FOR_PROVERS in MY representation, on random polynomials, all 2- and 3-strand states
    with black colours of the type and at most one red strand (any colour)"""
    p = A.p
    n = int(A.ct[1])
    strands = [("b", c) for c in range(1, n + 1)] + [("r", c) for c in range(1, n + 1)]
    bad = cnt = 0

    def rpoly(s):
        f = {}
        for _ in range(3):
            e = [0] * len(s)
            for _ in range(rnd.randint(0, 3)):
                q = rnd.choice([i for i in range(len(s)) if s[i][0] == "b"] or [None])
                if q is not None:
                    e[q] += 1
            A.add(f, {tuple(e): rnd.randint(1, p - 1)})
        return f

    def word(s, w, f):
        for i in w:
            s, f = A.cross(s, i, f)
        return s, f

    for x in strands:
        for y in strands:
            s = (x, y)
            if x[0] == "r" and y[0] == "r":
                continue
            for _ in range(ntest):
                f = rpoly(s)
                _, g = word(s, (0, 0), f)
                if x[0] == "b" and y[0] == "b" and x[1] == y[1]:
                    want = {}
                elif x[0] == "b" and y[0] == "b" and frozenset((x[1], y[1])) in A.adj:
                    want = A.mullin(f, [(0, A.t[(x[1], y[1])]), (1, A.t[(y[1], x[1])])])
                elif x[0] == "r" or y[0] == "r":
                    rr, bb, q = (x, y, 1) if x[0] == "r" else (y, x, 0)
                    want = A.mullin(f, [(q, A.u[bb[1]])]) if rr[1] == bb[1] else dict(f)
                else:
                    want = dict(f)
                cnt += 1
                bad += (g != want)
                if x == y and x[0] == "b":
                    # x1 psi - psi x2 = r, psi x1 - x2 psi = r
                    _, g1 = word(s, (0,), A.mullin(f, [(0, 1)]))
                    _, g2 = word(s, (0,), f)
                    g2 = A.mullin(g2, [(1, 1)])
                    d = A.add(dict(g1), g2, -1)
                    cnt += 1
                    bad += (d != {e: v * A.r[x[1]] % p for e, v in f.items()})
                    _, g1 = word(s, (0,), f)
                    g1 = A.mullin(g1, [(0, 1)])
                    _, g2 = word(s, (0,), A.mullin(f, [(1, 1)]))
                    d = A.add(dict(g1), g2, -1)
                    cnt += 1
                    bad += (d != {e: v * A.r[x[1]] % p for e, v in f.items()})
    for x in strands:
        for y in strands:
            for z in strands:
                s = (x, y, z)
                if sum(1 for q in s if q[0] == "r") > 1:
                    continue
                for _ in range(ntest):
                    f = rpoly(s)
                    _, g1 = word(s, (0, 1, 0), f)
                    _, g2 = word(s, (1, 0, 1), f)
                    d = A.add(dict(g1), g2, -1)
                    c = 0
                    if x == z and x[0] == "b" and y[0] == "b" and frozenset((x[1], y[1])) in A.adj:
                        c = A.r[x[1]] * A.t[(x[1], y[1])] % p
                    if x == z and x[0] == "b" and y == ("r", x[1]):
                        c = A.r[x[1]] * A.u[x[1]] % p
                    want = {e: v * c % p for e, v in f.items()} if c else {}
                    cnt += 1
                    bad += (d != want)
    log("  relations of README_FOR_PROVERS in V' (psi^2, dot-crossing, braid with constants), all 2-/3-strand states: "
        "%d tests, %d failures" % (cnt, bad))
    return bad


# ------------------------------------------------------------------------------------------------------------ main
def neighbours(s):
    out = set()
    for i in range(len(s) - 1):
        if s[i][0] == "r" and s[i + 1][0] == "r":
            continue
        l = list(s)
        l[i], l[i + 1] = l[i + 1], l[i]
        out.add(tuple(l))
    return out


def main():
    a = sys.argv[1:]
    path = a[0]
    p = int(a[a.index("--p") + 1]) if "--p" in a else 1000000007
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 4242
    mode = a[a.index("--probes") + 1] if "--probes" in a else "near"
    t0 = time.time()
    raw = json.load(gzip.open(path, "rt") if path.endswith(".gz") else open(path))
    A = Algebra(raw["cartan"], p, seed)
    log("R21c_cert: %s, p = %d, seed %d, probes %s" % (path.split("/")[-1], p, seed, mode))
    B = Brane(path, A)
    rnd = random.Random(seed + 1)
    CV = Coinv(A)
    log("  Groebner self-test (e_j * monomial -> 0, normal forms Artin, r <= 4): %d failures" % CV.selftest(rnd))
    relcheck(A, rnd)
    B.d2_check(rnd)
    A.degree_check(sorted(set(B.st)), rnd)
    A._bij.clear()
    A._mbd.clear()
    if "--negdouble" in a:
        B2 = Brane(path, A)
        B2.d2_check(random.Random(seed + 2), negdouble=True)
    states = sorted(set(B.st))
    # ---- trace certificate data (all distinct vertex states)
    rankt = {}
    t1 = time.time()
    for s in states:
        rk, dimE, nX = ebar_trace_rank(A, CV, s)
        rankt[s] = (rk, dimE, nX)
    log("  trace forms of Vbar' at %d states: dim E_0 (basis count) max %d; dim Ebar max %d; rank tau values %s  [%.0fs]" % (
        len(states), max(x[2] for x in rankt.values()), max(x[1] for x in rankt.values()),
        dict(sorted(Counter(x[0] for x in rankt.values()).items())), time.time() - t1))
    if "--regcheck" in a:
        t1 = time.time()
        bad = 0
        Ds = Counter()
        for s in states:
            R = RegularE0(A, s)
            Ds[R.D] += 1
            d = R.rad_quotient_dim()
            if d != rankt[s][0]:
                bad += 1
                log("    MISMATCH at %s: regular trace rank %d, Vbar' trace rank %d" % (s, d, rankt[s][0]))
        log("  dim E_0/rad from the REGULAR representation (no Vbar, no Lemma 11.1) = rank tau_Vbar' at %d of %d "
            "states (faithful truncation degrees D: %s)  [%.0fs]" % (len(states) - bad, len(states), dict(Ds),
                                                                   time.time() - t1))
    # ---- probes
    pr_states = list(states)
    if mode in ("near", "near2"):
        n1 = set()
        for s in states:
            n1 |= neighbours(s)
        n1 -= set(states)
        pr_states += sorted(n1)
        if mode == "near2":
            n2 = set()
            for s in n1:
                n2 |= neighbours(s)
            n2 -= set(pr_states)
            pr_states += sorted(n2)
    log("  probe states: %d (vertex states %d)" % (len(pr_states), len(states)))
    P = Prober(B)
    types = {}
    t1 = time.time()
    inconsistent = 0
    vwin = CV if "--vwin" in a else None       # default probes evaluated in Vbar' with the window of Lemma 11.4
    for k, t in enumerate(pr_states):
        res, fp, spans, m0 = P.run(t, CV=vwin)
        if k % 500 == 499:
            log("    probe %d/%d, %d types so far  [%.0fs]" % (k + 1, len(pr_states), len(types), time.time() - t1))
        if not fp:
            continue
        surv, offs, n0, norm = summarise_row(res, m0)
        if fp in types:
            if types[fp]["norm"] != norm:
                inconsistent += 1
            continue
        types[fp] = dict(probe=t, surv=surv, offs=offs, n0=n0, norm=norm, spans=spans, lin=len(offs) <= 1)
    log("  %d probes -> %d distinct types (footprints); probes of one footprint with different survivors: %d  [%.0fs]" % (
        len(pr_states), len(types), inconsistent, time.time() - t1))
    certify(B, types, rankt, "probes " + mode)
    if "--blocks" in a:
        missing_by_blocks(B, P, types, rankt, rnd)
        certify(B, types, rankt, "probes %s + regular-representation blocks" % mode)
    if "--vblocks" in a:
        missing_by_vblocks(B, P, CV, types, rankt, rnd)
        certify(B, types, rankt, "probes %s + Vbar' blocks" % mode)
    if "--compare" in a:
        compare(types, a[a.index("--compare") + 1])
    if "--json" in a:
        out = dict(types=[dict(probe=[list(x) for x in T["probe"]], surv=T["surv"], n0=T["n0"],
                               spans=[[v, m, r] for (v, m), r in T["spans"].items()]) for T in types.values()])
        json.dump(out, open(a[a.index("--json") + 1], "w"))
    log("total %.0fs" % (time.time() - t0))


def certify(B, types, rankt, label):
    sq = defaultdict(int)
    for fp, T in types.items():
        for (v, m), r in T["spans"].items():
            sq[v] += r * r
    eq = 0
    deficit = []
    over = []
    for v in range(B.nv):
        rk = rankt[B.st[v]][0]
        if sq[v] == rk:
            eq += 1
        elif sq[v] < rk:
            deficit.append((v, rk - sq[v]))
        else:
            over.append(v)
    nl = [T for T in types.values() if not T["lin"]]
    tot_b = sum(T["n0"] for T in types.values())
    tot_m = sum(mm for T in types.values() for (_, _, mm) in T["surv"])
    byh = Counter()
    for T in types.values():
        for (hh, a, mm) in T["surv"]:
            byh[hh] += mm
    hs = sorted(byh)
    seq = [byh[h] for h in range(hs[0], hs[-1] + 1)] if hs else []
    single = sum(1 for T in types.values() if len(set(x[0] for x in T["surv"])) == 1)
    zero = sum(1 for T in types.values() if not T["surv"])
    log("CERT [%s]: %d types (%d non-linear; %d with survivors in a single h, %d with none), brane summands %d -> "
        "minimal %d, by h %s (palindromic %s); trace certificate sum m^2 = rank tau at %d of %d vertices, deficits at "
        "%d (total %d), found > rank at %d" % (label, len(types), len(nl), single, zero, tot_b, tot_m, seq,
                                              seq == seq[::-1], eq, B.nv, len(deficit), sum(d for _, d in deficit),
                                              len(over)))
    if deficit:
        log("  deficit vertices (v, deficit, state): %s" % [(v, d, " ".join(("W%d" if k == "r" else "%d") % c
                                                                              for k, c in B.st[v])) for v, d in deficit[:20]])
    offs = Counter()
    for T in types.values():
        for o in T["offs"]:
            offs[o] += 1
    log("  type offsets a - h (one per linear type): %s" % dict(sorted(offs.items())))
    return deficit


def missing_by_vblocks(B, P, CV, types, rankt, rnd):
    """Lemma 11.4 with the referee's V': at the deficit states (largest deficit first), decompose Ebar'(s), probe every
    summand class with phi(z) = sum_i Cf_i(U_i . z) evaluated in Vbar', add new footprints, update all deficits"""
    p = B.A.p
    sq = defaultdict(int)
    for T in types.values():
        for (v, m), r in T["spans"].items():
            sq[v] += r * r
    done = set()
    t0 = time.time()
    it = 0
    while True:
        dfc = defaultdict(int)
        for v in range(B.nv):
            d = rankt[B.st[v]][0] - sq[v]
            assert d >= 0, "found sum m^2 exceeds rank tau at vertex %d" % v
            if d:
                dfc[B.st[v]] += d
        todo = [s for s in dfc if s not in done]
        if not todo:
            break
        s = max(todo, key=lambda s: (dfc[s], s))
        done.add(s)
        it += 1
        cls, rk, ok = vbar_blocks(B.A, CV, s, rnd)
        new = 0
        for size, U, Cf in cls:
            res, fp, spans, m0 = P.run(s, U, Cf, CV=CV)
            if not fp or fp in types:
                continue
            surv, offs, n0, norm = summarise_row(res, m0)
            types[fp] = dict(probe=s, surv=surv, offs=offs, n0=n0, norm=norm, spans=spans, lin=len(offs) <= 1,
                             block=True)
            new += 1
            for (v, m), r in spans.items():
                sq[v] += r * r
            if len(offs) > 1:
                log("      NOT LINEAR: %s" % (surv,))
        log("    [%d] state %s: deficit %d, classes %s, decomposition ok %s, new types %d (total %d)  [%.0fs]" % (
            it, " ".join(("W%d" if k == "r" else "%d") % c for k, c in s), dfc[s], [c[0] for c in cls], ok, new,
            len(types), time.time() - t0))


def compare(types, path):
    """compare the referee's types with the author's stored rows: normalised spans (v, m - m0, rank) -> survivors"""
    d = json.load(open(path))
    stored = {}
    for r in d["rows"]:
        if not r["spans"]:
            continue
        m0 = min(m for (_, m, _, _) in r["spans"])
        key = tuple(sorted((vi, m - m0, rk) for (vi, m, rk, _) in r["spans"]))
        stored.setdefault(key, tuple((h, a - m0, mm) for (h, a, mm) in r["surviving"]))
    mine = {}
    for T in types.values():
        mine[tuple(sorted((v, m - (min(mm for (_, mm) in T["spans"])), r) for (v, m), r in T["spans"].items()))] = T["norm"]
    common = set(stored) & set(mine)
    same = sum(1 for k in common if tuple(map(tuple, stored[k])) == tuple(map(tuple, mine[k])))
    log("COMPARE with %s: stored types %d, referee's types %d, common (identical normalised spans) %d, of which with "
        "identical survivors %d; only stored %d, only referee %d" % (path.split("/")[-1], len(stored), len(mine),
                                                                     len(common), same, len(set(stored) - set(mine)),
                                                                     len(set(mine) - set(stored))))


def missing_by_blocks(B, P, types, rankt, rnd):
    """at the vertex states with a deficit: primitive idempotents of E_0(s) in the regular representation,
    residue functional phi(z) = tr_reg(g z g)/tr_reg(g), probe each (in V via a faithful truncation)"""
    A = B.A
    p = A.p
    sq = defaultdict(int)
    for T in types.values():
        for (v, m), r in T["spans"].items():
            sq[v] += r * r
    bad_states = sorted(set(B.st[v] for v in range(B.nv) if sq[v] < rankt[B.st[v]][0]))
    log("  --blocks: %d deficit states" % len(bad_states))
    for s in bad_states:
        R = RegularE0(A, s)
        prims, fails = R.primitive_idempotents(rnd)
        log("    state %s: dim E_0 %d, %d primitive idempotents (corner check), %d unsplit; regular trace rank %d" % (
            " ".join(("W%d" if k == "r" else "%d") % c for k, c in s), R.n, len(prims), len(fails), R.rad_quotient_dim()))
        for g in prims:
            trg = R.trace_reg(g)
            # phi(b_k) = tr_reg(g b_k g)/tr_reg(g)
            phi = []
            for k in range(R.n):
                e = np.zeros(R.n, dtype=np.int64)
                e[k] = 1
                phi.append(R.trace_reg(R.mul(R.mul(g, e), g)) * inv(trg, p) % p)
            # a functional Phi on End(W) with <Phi, M_k> = phi_k: supported on the pivot coordinates of V
            # coords: c = target[piv] Minv  =>  phi(z) = sum_k c_k phi_k = target[piv] . (Minv phi)
            w = np_mm(R.Minv, np.array(phi, dtype=np.int64)[:, None], p)[:, 0]
            nW = len(R.mons)
            U, Cf = [], []
            # target = vec(M_z), M_z[i, j] = coeff of mons[j] in mons[i] . z ; Phi = sum over pivots (i, j) w * [i, j]
            byrow = defaultdict(dict)
            for c, wc in zip(R.piv, w):
                i, j = divmod(c, nW)
                if wc:
                    byrow[i][R.mons[j]] = int(wc)
            for i, cf in byrow.items():
                U.append({R.mons[i]: 1})
                Cf.append(cf)
            res, fp, spans, m0 = P.run(s, U, Cf)
            if fp in types or not fp:
                continue
            surv, offs, n0, norm = summarise_row(res, m0)
            types[fp] = dict(probe=s, surv=surv, offs=offs, n0=n0, norm=norm, spans=spans, lin=len(offs) <= 1,
                             block=True)
            log("      NEW TYPE: brane summands %d, minimal %s, offsets %s %s" % (n0, surv, dict(offs),
                                                                              "LINEAR" if len(offs) <= 1 else "NOT LINEAR"))


if __name__ == "__main__":
    main()
