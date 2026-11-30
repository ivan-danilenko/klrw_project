#!/usr/bin/env python3
"""
R26b -- the complement idempotents of a stored brane-free complex (26 §9 step 2), checked with klrw directly and the
referee's own combinatorics (R26b_comb.py); nothing imported from 26_* / 23_*.

For each complement type U (summand idempotent g_U stored in the complex, source state s = the summand's state):
 C0  the decomposition: c_T := [q^0]<b_T, m_s> (own series) for all earlier types T (whole types first, complements in
     order), and the stored combination of U equals  m_s - sum_{T<U} c_T b_T  (as state combinations);
 C1  g_U^2 = g_U exactly over Q[params^{+-1}];  g_s g_U = g_U = g_U g_s  for the referee's own divided-power g_s;
 C2  dim (g_s A g_s)_d for d < 0 (should be 0) and d = 0 (should be [q^0]G_ss = 1 + sum c_T^2), from ALL KLRW basis
     elements of e_s A e_s of degree d (own reduced words, dots at the source), at a random non-zero rational point;
 C3  (g_U A g_U)_0 = g_U (g_s A g_s)_0 g_U has dimension 1 (so End(P'_U)_{<=0} = kappa: P'_U is non-zero and
     indecomposable, directly in A);
 C4  for every subtracted T (c_T > 0): (g_s A g_T)_{bal 0} has dimension c_T, and g_U (g_s A g_T)_{bal 0} = 0,
     (g_T A g_s)_{bal 0} g_U = 0 (no degree-0 map between P'_U and P'_T in either direction);
 C5  optionally (--deg2) dim (g_U A g_U)_2 = [q^2]C'_UU.

    sage -python R26b_compl.py FILE TERMS CT RANK [--sample N] [--seed S] [--deg2]
"""
import sys
import os
import json
import gzip
import time
import random
import itertools
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from R26b_d2 import Lau, log  # noqa: E402  (referee's own module)
from R26b_comb import Comb, parse_state, fmt_state  # noqa: E402
from sage.all import QQ, matrix  # noqa: E402


class Basis:
    def __init__(self, E, comb, point):
        self.E, self.C, self.point = E, comb, point
        self.cache = {}

    def to_lau(self, z):
        E = self.E
        out = defaultdict(lambda: defaultdict(lambda: QQ(0)))
        for b, poly in z:
            for exp, c in poly.dict().items():
                out[(b, tuple(exp[i] for i in E.DI))][tuple(exp[i] for i in E.PI)] += QQ(c)
        return E.clean(out)

    def dots_at(self, s, de):
        E = self.E
        st = E.st(fmt_state(s))
        (b, _), = list(E.K.idempotent(st))
        return {(b, tuple(de)): {tuple([0] * len(E.PN)): QQ(1)}}

    def elements(self, s, t, m):
        """all KLRW basis elements x^a psi_w of e_s A e_t of q-degree m (dots at s), as Laurent objects"""
        E = self.E
        nd = len(E.DN)
        for pi in self.C.bijections(s, t):
            dg = self.C.deg(s, pi)
            if dg > m or (m - dg) % 2:
                continue
            k = (m - dg) // 2
            w = self.C.reduced_word(pi)
            key = (s, pi)
            if key not in self.cache:
                self.cache[key] = self.to_lau(E.A.word(fmt_state(s), w)) if w else self.dots_at(s, [0] * nd)
            psi = self.cache[key]
            for combo in itertools.combinations_with_replacement(range(nd), k):
                de = [0] * nd
                for i in combo:
                    de[i] += 1
                yield E.mul(self.dots_at(s, de), psi) if k else psi

    def ev(self, x):
        out = {}
        for k, P in x.items():
            v = QQ(0)
            for pe, c in P.items():
                t = c
                for nm, e in zip(self.E.PN, pe):
                    if e:
                        t *= self.point[nm] ** e
                v += t
            if v:
                out[k] = v
        return out

    def span(self, elems):
        """independent subset (at the evaluation point) and its rank"""
        keys, rows, keep = {}, [], []
        rk = 0
        for x in elems:
            v = self.ev(x)
            if not v:
                continue
            for k in v:
                keys.setdefault(k, len(keys))
            row = [QQ(0)] * len(keys)
            for k, c in v.items():
                row[keys[k]] = c
            cand = [r + [QQ(0)] * (len(keys) - len(r)) for r in rows] + [row]
            r2 = matrix(QQ, cand).rank()
            if r2 > rk:
                rows.append(row)
                keep.append(x)
                rk = r2
        return keep, rk


def divided_power(E, s):
    """referee's g_s: product over runs of r^{-k(k-1)/2} x^delta psi_{w0} (dot exponents (k-1, ..., 1, 0) on the run's
    strands from the left); the first of several normalisations that is idempotent"""
    from R26b_comb import Comb as _C  # noqa
    runs = []
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i] and not isinstance(s[i], tuple):
            j += 1
        if j > i:
            runs.append((i, j - i + 1, s[i]))
        i = j + 1
    st = E.st(fmt_state(s))
    (b0, _), = list(E.K.idempotent(st))
    g = {(b0, tuple([0] * len(E.DN))): {tuple([0] * len(E.PN)): QQ(1)}}
    # dot variable of the strand at position p: x_<colour>_<index among strands of that colour, 1-based from the left>
    def dotname(p):
        c = s[p]
        return "x_%d_%d" % (c, sum(1 for q in range(p + 1) if s[q] == c))
    for (start, k, c) in runs:
        w0 = []
        for a in range(k - 1, 0, -1):
            w0 += list(range(start + 1, start + 1 + a))
        psi = E.parse([]) if False else None
        Bz = E.A.word(fmt_state(s), tuple(w0))
        conv = defaultdict(lambda: defaultdict(lambda: QQ(0)))
        for bb, poly in Bz:
            for exp, cc in poly.dict().items():
                conv[(bb, tuple(exp[i] for i in E.DI))][tuple(exp[i] for i in E.PI)] += QQ(cc)
        psi = E.clean(conv)
        best = None
        for perm in itertools.permutations(range(k)):
            de = [0] * len(E.DN)
            for a, p in enumerate(range(start, start + k)):
                de[E.DN.index(dotname(p))] += perm[a]
            pe = [0] * len(E.PN)
            pe[E.PN.index("r_%d" % c)] = -(k * (k - 1) // 2)
            dots = {(b0, tuple(de)): {tuple(pe): QQ(1)}}
            e = E.mul(dots, psi)
            if E.mul(e, e) == e:
                best = e
                break
        assert best is not None, ("no idempotent normalisation", fmt_state(s), start, k)
        g = E.mul(g, best)
    return g


def q0_vector(comb, s, states):
    """[q^0] G_{t s} for all t in states"""
    out = {}
    for t in states:
        out[t] = comb.G(t, s, 0).get(0, 0)
    return out


def main():
    a = sys.argv[1:]
    path, tpath, ct = a[0], a[1], [a[2], int(a[3])]
    nsample = int(a[a.index("--sample") + 1]) if "--sample" in a else 10 ** 9
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 11
    deg2 = "--deg2" in a
    op = gzip.open if path.endswith(".gz") else open
    d = json.load(op(path, "rt"))
    terms = json.load(open(tpath))
    types = terms["types"]
    nW = sum(1 for t in types if t["member"])
    combos = [[(parse_state(s_), int(c_)) for s_, c_ in t["combination"]] for t in types]
    gstored, sstate = {}, {}
    for sm in d["summands"]:
        if sm["type"] not in gstored:
            gstored[sm["type"]] = sm["idempotent"]
            sstate[sm["type"]] = sm["state"]
    comb = Comb(*ct)
    E = Lau(ct, d["summands"][0]["state"])
    rnd = random.Random(seed)
    point = {nm: QQ(rnd.choice([2, 3, 5, 7, -2, -3])) / rnd.choice([1, 2, 3, 5, 7]) for nm in E.PN}
    B = Basis(E, comb, point)
    log("%s: %d types (%d whole, %d complements); evaluation point %s" % (d.get("case"), len(types), nW,
                                                                         len(types) - nW, point))
    allU = list(range(nW, len(types)))
    rnd.shuffle(allU)
    sample = sorted(allU[:nsample])
    stats = Counter()
    gcache = {}

    def g_of(T):
        if T not in gcache:
            gcache[T] = E.parse(gstored[T]) if T >= nW else divided_power(E, parse_state(types[T]["member"]))
        return gcache[T]
    for U in sample:
        t0 = time.time()
        s = parse_state(sstate[U])
        Ns = comb.N(s)
        # C0: decomposition
        allstates = sorted(set(st for T in range(U) for st, _ in combos[T]), key=str)
        q0 = q0_vector(comb, s, allstates)
        cT = {}
        for T in range(U):
            v = sum(co * q0[st] for st, co in combos[T])
            if v:
                cT[T] = v
        lhs = defaultdict(int)
        lhs[s] += 1
        for T, c in cT.items():
            for st, co in combos[T]:
                lhs[st] -= c * co
        lhs = {k: v for k, v in lhs.items() if v}
        rhs = defaultdict(int)
        for st, co in combos[U]:
            rhs[st] += co
        ok0 = lhs == dict(rhs)
        Gss = comb.G(s, s, 2)
        stats["C0 combination = m_s - sum c_T b_T"] += ok0
        # C1
        gU = g_of(U)
        gs = divided_power(E, s)
        ok1 = (E.mul(gU, gU) == gU) and E.mul(gs, gU) == gU and E.mul(gU, gs) == gU
        stats["C1 g_U^2 = g_U and g_U in g_s A g_s"] += ok1
        # C2
        neg = {}
        dmin = min(comb.deg(s, pi) for pi in comb.bijections(s, s))   # lowest degree of e_s A e_s itself
        for dd in range(dmin, 0):
            if dd % 2:
                continue
            _, rk = B.span(E.mul(E.mul(gs, x), gs) for x in B.elements(s, s, dd))
            neg[dd] = rk
        Y0, rk0 = B.span(E.mul(E.mul(gs, x), gs) for x in B.elements(s, s, 0))
        ok2 = all(v == 0 for v in neg.values()) and rk0 == Gss.get(0, 0) == 1 + sum(c * c for c in cT.values())
        stats["C2 (g_sAg_s)_{<0} = 0, dim_0 = [q^0]G_ss = 1 + sum c_T^2"] += ok2
        # C3
        _, rkU = B.span(E.mul(E.mul(gU, y), gU) for y in Y0)
        stats["C3 dim (g_UAg_U)_0 = 1"] += (rkU == 1)
        # C4
        ok4 = True
        det4 = []
        for T, c in cT.items():
            sT = s_of = parse_state(types[T]["member"]) if T < nW else parse_state(sstate[T])
            oT = comb.N(sT)
            gT = g_of(T)
            Z, rkz = B.span(E.mul(E.mul(gs, x), gT) for x in B.elements(s, sT, Ns - oT))
            Zr, rkzr = B.span(E.mul(E.mul(gT, x), gs) for x in B.elements(sT, s, oT - Ns))
            kill = all(not B.ev(E.mul(gU, z)) for z in Z) and all(not B.ev(E.mul(z, gU)) for z in Zr)
            det4.append((T, c, rkz, rkzr, kill))
            if not (rkz == c and rkzr == c and kill):
                ok4 = False
        stats["C4 subtracted T: dims c_T and g_U kills them"] += ok4
        extra = ""
        if deg2:
            Y2, rk2 = B.span(E.mul(E.mul(gs, x), gs) for x in B.elements(s, s, 2))
            _, rkU2 = B.span(E.mul(E.mul(gU, y), gU) for y in Y2)
            cuu = comb.Cprime(combos[U], combos[U], 2).get(2, 0)
            stats["C5 dim (g_UAg_U)_2 = [q^2]C'_UU"] += (rkU2 == cuu)
            extra = "; deg 2: (g_sAg_s)_2 %d (G_ss %d), (g_UAg_U)_2 %d vs [q^2]C'_UU %d" % (rk2, Gss.get(2, 0), rkU2, cuu)
        log("U=%d s=%s N_s=%d: c_T %s; C0 %s; C1 %s; neg dims %s, dim(g_sAg_s)_0 %d (G_ss[0] %d); dim(g_UAg_U)_0 %d; "
            "C4 (T, c_T, dim, dim', killed) %s%s; terms(g_U) %d [%.0fs]" % (
                U, fmt_state(s), Ns, cT, ok0, ok1, neg, rk0, Gss.get(0, 0), rkU, det4, extra, len(gU), time.time() - t0))
        stats["checked"] += 1
        E.pc.clear()
        E.clear_klrw()
    log("RESULT complements: %s" % dict(stats))


if __name__ == "__main__":
    main()
