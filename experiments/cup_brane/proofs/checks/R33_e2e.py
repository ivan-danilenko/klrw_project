#!/usr/bin/env python3
"""
R33 -- END-TO-END test of (f-UT)_nu (29 Lemma 29.4 / 33 §1.1), independent of the whole argument of 33 and of any
KLR theory: only Lusztig's algebra f, his bilinear form, the bar involution and Lusztig's characterisation
    +-B = { x in _A f : bar(x) = x, (x, x) in 1 + v^-1 Z[[v^-1]] }      (Lusztig, Introduction, 14.2.3)
plus almost orthonormality of B, are used.

Statement tested: for the Kostant partitions pi of nu listed by DECREASING KR word i_pi, there are elements
b_pi in B with
    theta^{(j_pi)} = b_pi + sum_{sigma: i_sigma > i_pi} c_{pi sigma} b_sigma,
j_pi = the letter-wise word of 29 Def. 29.2 (KR reading; by 29 Lemma 29.4(d) the reading direction is irrelevant).
Method: process pi in that order; x_pi := theta^{(j_pi)} - sum c_sigma b_sigma with bar-invariant c in Z[v,1/v]
uniquely determined by (x_pi, b_sigma) in v^-1 Z[[v^-1]] for all earlier sigma; then (f-UT) holds at pi iff
(x_pi, x_pi) in 1 + v^-1 Z[[v^-1]] (then x_pi = b_pi; the sign is + by Lusztig's positivity, 14.4.13 -- see report).
If it fails anywhere the script says so (no assumption that (f-UT) holds is used to compute anything).

Form (Lusztig 1.2.5, 1.2.3; theta_i, theta_i) = 1/(1 - v^-2)):  with x = v^-1,
    (theta_u, theta_w) = (1 - x^2)^-n * sum over colour-preserving bijections s of x^{-E(s)},
    E(s) = sum over pairs a < b of positions of w with s(a) > s(b) of (alpha_{w_a}, alpha_{w_b});
    divided powers: 1/[u]! = x^{N_u} / R_u(x^2).
Gram entries are power series in x, computed exactly up to a stated precision; every coefficient that is read is
checked to lie within the known precision.
    python3 R33_e2e.py TYPE N ORDER NU [--prec P]       e.g.  R33_e2e.py D 4 1,2,3,4 2,4,2,2
ORDER may be 'all' (every order), 'natural', or 'sample:K'.
"""
import sys, os, time, itertools, random, importlib, argparse
from math import factorial
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R = importlib.import_module("R33_lib")


# ------------------------------------------------------------------ truncated Laurent series in x with known precision
class Ser:
    """sum_k c[k] x^(k+lo), exact for all exponents <= prec (coefficients above prec unknown, dropped)"""
    __slots__ = ("lo", "c", "prec")

    def __init__(self, lo, c, prec):
        self.lo, self.c, self.prec = lo, list(c), prec
        self._trim()

    def _trim(self):
        hi = self.prec - self.lo + 1
        if len(self.c) > hi:
            self.c = self.c[:max(hi, 0)]
        while self.c and self.c[0] == 0:
            self.c.pop(0)
            self.lo += 1
        while self.c and self.c[-1] == 0:
            self.c.pop()
        if not self.c:
            self.lo = 0

    def coeff(self, k):
        assert k <= self.prec, ("coefficient beyond known precision", k, self.prec)
        i = k - self.lo
        return self.c[i] if 0 <= i < len(self.c) else 0

    def val(self):
        return self.lo if self.c else None

    def __add__(self, o):
        prec = min(self.prec, o.prec)
        if not self.c:
            return Ser(o.lo, o.c, prec)
        if not o.c:
            return Ser(self.lo, self.c, prec)
        lo = min(self.lo, o.lo)
        hi = max(self.lo + len(self.c), o.lo + len(o.c))
        c = [0] * (hi - lo)
        for i, x in enumerate(self.c):
            c[self.lo - lo + i] += x
        for i, x in enumerate(o.c):
            c[o.lo - lo + i] += x
        return Ser(lo, c, prec)

    def neg(self):
        return Ser(self.lo, [-x for x in self.c], self.prec)

    def __sub__(self, o):
        return self + o.neg()

    def mul_laurent(self, p):
        """p: dict exponent(x) -> int (exact Laurent polynomial)"""
        if not p or not self.c:
            return Ser(0, [], self.prec + (min(p) if p else 0))
        pmin, pmax = min(p), max(p)
        lo = self.lo + pmin
        c = [0] * (len(self.c) + pmax - pmin)
        for e, a in p.items():
            off = e - pmin
            for i, x in enumerate(self.c):
                c[off + i] += a * x
        return Ser(lo, c, self.prec + pmin)


def ser_from_poly_over(num, den, prec):
    """num: dict exponent->int (Laurent), den: list of coefficients of a polynomial with den[0] = 1; returns num/den"""
    nmin = min(num)
    L = prec - nmin + 1
    inv = [0] * L                      # 1/den as power series
    inv[0] = 1
    for k in range(1, L):
        s = 0
        for j in range(1, min(k, len(den) - 1) + 1):
            s += den[j] * inv[k - j]
        inv[k] = -s
    c = [0] * L
    for e, a in num.items():
        off = e - nmin
        for k in range(L - off):
            c[off + k] += a * inv[k]
    return Ser(nmin, c, prec)


def polymul(a, b):
    c = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                c[i + j] += x * y
    return c


# ------------------------------------------------------------------ Kostant partitions, words
def kostant_partitions(roots, nu):
    roots = list(roots)
    out = []

    def rec(b, k, acc):
        if not any(b):
            out.append(tuple(acc))
            return
        if k == len(roots):
            return
        r = roots[k]
        cur, m = b, 0
        while all(x >= 0 for x in cur):
            rec(cur, k + 1, acc + ([(r, m)] if m else []))
            cur = tuple(x - y for x, y in zip(cur, r))
            m += 1
    rec(tuple(nu), 0, [])
    return out


def words_of(pi, lyn, O):
    parts = sorted(pi, key=lambda rm: O.key(lyn[rm[0]]), reverse=True)
    i_pi = tuple(x for r, m in parts for _ in range(m) for x in lyn[r])
    j_pi = tuple(x for r, m in parts for x in R.letterwise(lyn[r], m))
    return i_pi, j_pi


# ------------------------------------------------------------------ Gram matrix of divided-power monomials
class Gram:
    def __init__(self, C, n, nu, prec):
        self.C, self.n, self.nu, self.prec = C, n, nu, prec
        self.letters = [i + 1 for i in range(n) if nu[i]]
        self.mult = {i: nu[i - 1] for i in self.letters}
        # all permutations per letter, mixed radix product
        self.perms = {i: np.array(list(itertools.permutations(range(self.mult[i]))), dtype=np.int64)
                      for i in self.letters}
        sizes = [len(self.perms[i]) for i in self.letters]
        B = int(np.prod(sizes))
        idx = np.arange(B)
        self.PI = {}
        for i, s in zip(self.letters, sizes):
            self.PI[i] = self.perms[i][idx % s]
            idx = idx // s
        self.B = B
        h = sum(nu)
        self.h = h
        self.triu = np.triu(np.ones((h, h), dtype=bool), 1)
        # (1 - x^2)^h as coefficient list
        base = [1]
        for _ in range(h):
            base = polymul(base, [1, 0, -1])
        self.base = base

    def raw(self, u, w):
        """sum over colour-preserving bijections s (w-positions -> u-positions) of x^{-E(s)}: dict exp -> int"""
        h = self.h
        Sig = np.empty((self.B, h), dtype=np.int64)
        for i in self.letters:
            pu = np.array([p for p, x in enumerate(u) if x == i], dtype=np.int64)
            pw = [p for p, x in enumerate(w) if x == i]
            Sig[:, pw] = pu[self.PI[i]]
        W = np.array([[self.C[a, b] for b in w] for a in w], dtype=np.int64) * self.triu
        inv = Sig[:, :, None] > Sig[:, None, :]
        E = (inv * W[None, :, :]).sum(axis=(1, 2))
        vals, cnts = np.unique(E, return_counts=True)
        return {int(-v): int(c) for v, c in zip(vals, cnts)}

    @staticmethod
    def runs_data(u):
        N = 0
        Rp = [1]
        for _, r in R.runs(u):
            N += r * (r - 1) // 2
            for k in range(1, r + 1):
                Rp = polymul(Rp, [1 if (j % 2 == 0) else 0 for j in range(2 * k - 1)])  # 1 + x^2 + .. + x^{2(k-1)}
        return N, Rp

    def entry(self, u, w):
        Nu, Ru = self.runs_data(u)
        Nw, Rw = self.runs_data(w)
        den = polymul(polymul(self.base, Ru), Rw)
        num = {e + Nu + Nw: c for e, c in self.raw(u, w).items()}
        return ser_from_poly_over(num, den, self.prec)


# ------------------------------------------------------------------ the test
def test_fut(t, n, order, nu, prec=60, verbose=False, plant=None):
    C = R.cartan(t, n)
    roots = R.positive_roots(C, n)
    O = R.Order(order)
    lyn = R.good_lyndon(C, n, roots, O)
    parts = kostant_partitions(roots, nu)
    data = []
    for pi in parts:
        i_pi, j_pi = words_of(pi, lyn, O)
        if plant == "plain":                     # NEGATIVE CONTROL: the plain KR word instead of the letter-wise one
            j_pi = i_pi
        data.append((O.key(i_pi), pi, i_pi, j_pi))
    data.sort(reverse=(plant != "increasing"))   # decreasing i_pi (NEGATIVE CONTROL 'increasing': the wrong way)
    keys = [d[0] for d in data]
    assert len(set(keys)) == len(keys), "i_pi not injective"
    P = len(data)
    G = Gram(C, n, nu, prec)
    T0 = time.time()
    Gm = [[None] * P for _ in range(P)]
    for a in range(P):
        for b in range(a, P):
            s = G.entry(data[a][3], data[b][3])
            Gm[a][b] = Gm[b][a] = s
    tg = time.time() - T0
    # level algorithm along decreasing i_pi
    done = []                 # indices processed
    w = {}                    # w[s][alpha] = (b_s, m_alpha)
    H = {}                    # H[(s, r)] = (b_s, b_r)
    maxdeg = 0
    minprec = prec
    fails = []
    nonzero_c = 0
    for p in range(P):
        # residuals r_s = (m_p, b_s) for s in done
        res = {s: w[s][p] for s in done}
        c = {}                # s -> dict exponent(x) -> int  (bar-invariant)
        D = max([-(r.val()) for r in res.values() if r.val() is not None and r.val() <= 0], default=-1)
        for d in range(D, -1, -1):
            a = {s: res[s].coeff(-d) for s in done}
            a = {s: v for s, v in a.items() if v}
            for s, v in a.items():
                cs = c.setdefault(s, {})
                cs[-d] = cs.get(-d, 0) + v
                if d > 0:
                    cs[d] = cs.get(d, 0) + v
                mono = {-d: v} if d == 0 else {-d: v, d: v}
                for r in done:
                    hk = H[(s, r)]
                    res[r] = res[r] - hk.mul_laurent(mono)
        bad_res = None
        for s in done:
            assert res[s].prec >= 0, ("precision lost", p, s, res[s].prec)
            minprec = min(minprec, res[s].prec)
            v = res[s].val()
            if not (v is None or v >= 1):
                bad_res = (s, v)
                break
        if bad_res is not None:
            # only possible if an EARLIER step was not a canonical basis element (then H is not 1 + O(x)); stop
            fails.append((data[p][1], data[p][2], data[p][3], "residual not cleared", bad_res))
            break
        # new element b_p = m_p - sum c_s b_s ;  w[p][alpha] = G[p][alpha] - sum c_s w[s][alpha]
        wp = []
        for al in range(P):
            acc = Gm[p][al]
            for s, cs in c.items():
                acc = acc - w[s][al].mul_laurent(cs)
            wp.append(acc)
        # (b_p, b_p) = (m_p, b_p) - sum c_s (b_s, b_p) = wp[p] - sum c_s res_final[s]
        bb = wp[p]
        for s, cs in c.items():
            bb = bb - res[s].mul_laurent(cs)
        assert bb.prec >= 0, ("precision lost", p, bb.prec)
        minprec = min(minprec, bb.prec)
        ok = bb.val() is not None and bb.val() >= 0 and bb.coeff(0) == 1 and all(
            bb.coeff(k) == 0 for k in range(bb.val(), 0))
        if not ok:
            fails.append((data[p][1], data[p][2], data[p][3], [bb.coeff(k) for k in range(-3, 2)]))
            break                                # later steps would be meaningless
        for s in done:
            H[(p, s)] = H[(s, p)] = res[s]
        H[(p, p)] = bb
        w[p] = wp
        done.append(p)
        if c:
            nonzero_c += 1
            maxdeg = max(maxdeg, max(max(abs(e) for e in cs) for cs in c.values()))
        if verbose and p % 50 == 0:
            print("  processed %d/%d  %.0fs" % (p + 1, P, time.time() - T0), flush=True)
    return dict(P=P, fails=fails, maxdeg=maxdeg, minprec=minprec, nonzero_c=nonzero_c, gram_s=round(tg, 1),
                total_s=round(time.time() - T0, 1), bij=G.B,
                lyn={r: lyn[r] for r in roots if sum(r) > 1 and R.leq(r, nu)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("t")
    ap.add_argument("n", type=int)
    ap.add_argument("order")
    ap.add_argument("nu")
    ap.add_argument("--prec", type=int, default=60)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--plant", default=None, choices=[None, "plain", "increasing"])
    a = ap.parse_args()
    n = a.n
    nu = tuple(int(x) for x in a.nu.split(","))
    if a.order == "all":
        orders = list(itertools.permutations(range(1, n + 1)))
    elif a.order == "natural":
        orders = [tuple(range(1, n + 1)), tuple(range(n, 0, -1))]
    elif a.order.startswith("sample:"):
        k = int(a.order.split(":")[1])
        rng = random.Random(3333)
        orders = [tuple(range(1, n + 1)), tuple(range(n, 0, -1))]
        while len(orders) < k + 2:
            o = list(range(1, n + 1))
            rng.shuffle(o)
            if tuple(o) not in orders:
                orders.append(tuple(o))
    else:
        orders = [tuple(int(x) for x in a.order.split(","))]
    T0 = time.time()
    nfail = 0
    for o in orders:
        r = test_fut(a.t, n, o, nu, a.prec, a.verbose, a.plant)
        nfail += len(r["fails"])
        print("%s%d order %s nu %s: |KP(nu)| = %d, bijections/pair %d, failures %d %s, max |deg c| %d, min precision %d, "
              "monomials with a correction %d, gram %.1fs, total %.1fs" % (
                  a.t, n, o, nu, r["P"], r["bij"], len(r["fails"]), r["fails"][:2], r["maxdeg"], r["minprec"], r["nonzero_c"],
                  r["gram_s"], r["total_s"]), flush=True)
    print("SUMMARY %s%d nu=%s orders=%d plant=%s failures=%d %.1fs" % (a.t, n, nu, len(orders), a.plant, nfail,
                                                                        time.time() - T0))


if __name__ == "__main__":
    main()
