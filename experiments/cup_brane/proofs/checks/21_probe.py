"""
21, round 4 -- PROBES: the minimal model of a complex of vertex projectives WITHOUT decomposing any projective.

    sage -python 21_probe.py brane FILE15 [--probes vertex|all] [--p P] [--seed S] [--check N] [--json OUT]
    sage -python 21_probe.py env TYPE RANK RED WORD [...]        (single envelope, differential of 13_lib.Rec)

Idea (21 section 9.1).  Let V = (+)_s V_s, V_s = k[y_1..y_n], be the polynomial representation (RIGHT action, the
operators of 01_polyrep.py, parameters = random non-zero residues mod p).  For a state t, the degree-0 algebra
E_0(t) = (e_t A e_t)_0 maps the constant 1_t to a multiple of itself, so z |-> chi_t(z) := (1_t . z) is a character of
E_0(t); it singles out ONE indecomposable summand P_T of P_t (T = T(t), the "probe type"; its block of E_0/rad is 1x1).
For x in e_t A e_v (degree m) and y in e_v A e_t (degree -m):
  * the rank of B_v,m[x, y] = chi_t(x y) = ((1_t . x) . y) is the multiplicity of P_T at position a = Delta(v) + m in
    P_v (pairing rank as in R21, with phi_T = chi_t; no idempotent is ever computed);
  * the top complex of the block (T, a) is L_T (x)_A P_. (L_T the right simple of T): its differential v -> w has rank
    rank[ chi_t(x d_vw y) ] = rank[ ((1_t . x) . d_vw) . y ];
  * multiplicity of P_T<a> in degree h of the MINIMAL model = sum_v rank B - rk_h - rk_{h+1}.
So for every probe t one gets dim Ext^h(L, L_T<a>) for all (h, a) of the type T(t).  "Linear for T" = all surviving
(h, a) have the same offset a - h (so a renormalisation of the type offset makes it diagonal).
Coverage: only the types of the form T(t), t a probe state, are tested (no certificate that every type of the brane
is such a T(t)); the validation on sl_4 omega_2 (all 34 types known) is in the log.
Checks: --check N compares the operators with klrw's products on N random pairs of basis elements (rho(a*b) =
rho(b) o rho(a)) and checks that chi_t is multiplicative on E_0(t) for some states.
"""
import os
import sys
import json
import time
import random
import importlib
import itertools
from collections import defaultdict, Counter, deque

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TOP = importlib.import_module("21_top")
BR = importlib.import_module("21_branes")
log = TOP.log
from sage.all import GF, PolynomialRing, matrix  # noqa: E402
from klrw.stable_envelopes import braid_from_marked_state  # noqa: E402


def tok_of_node(x):
    return ("W%d" % x.node) if x.is_framing() else int(x.node)


def toks(colst):
    return tuple(("W%d" % c) if kd == "r" else c for kd, c in colst)


def colst_of(tk):
    return tuple(("r", int(a[1:])) if isinstance(a, str) else ("b", a) for a in tk)


def is_red(a):
    return isinstance(a, str)


def key(a):
    return 10 ** 6 if is_red(a) else a


class Poly(dict):
    """polynomial over GF(p) as {exponent tuple: residue}; arithmetic in PR"""
    pass


class PR:
    """polynomial representation over GF(p) (RIGHT action, operators of 01_polyrep.py), parameters evaluated at random
    non-zero residues; polynomials are dicts {exponent tuple: residue} (pure Python, round 4: faster than Singular)"""

    def __init__(self, D, edges, n, p, seed):
        self.D, self.p = D, p
        self.F = GF(p)
        self.adj = set(frozenset(e) for e in edges)
        self.n = n
        rnd = random.Random(seed)
        self.names = list(D.variable_names())
        self.val = {}
        for nm in self.names:
            if not nm.startswith("x_"):
                self.val[nm] = rnd.randint(1, p - 1)
        self.zero_exp = (0,) * n

    def one(self):
        return {self.zero_exp: 1}

    def par(self, nm):
        return self.val[nm]

    def add_into(self, acc, f, c=1):
        p = self.p
        for e, v in f.items():
            w = (acc.get(e, 0) + c * v) % p
            if w:
                acc[e] = w
            else:
                acc.pop(e, None)
        return acc

    def mono_mul(self, f, mono, c=1):
        """f * c * y^mono (mono = exponent tuple)"""
        p = self.p
        out = {}
        for e, v in f.items():
            out[tuple(a + b for a, b in zip(e, mono))] = (v * c) % p
        return out

    def lin_mul(self, f, i, ci, j, cj):
        """f * (ci y_i + cj y_j), 0-based positions"""
        p = self.p
        out = {}
        for e, v in f.items():
            if ci:
                l = list(e); l[i] += 1; t = tuple(l)
                w = (out.get(t, 0) + v * ci) % p
                if w: out[t] = w
                else: out.pop(t, None)
            if cj:
                l = list(e); l[j] += 1; t = tuple(l)
                w = (out.get(t, 0) + v * cj) % p
                if w: out[t] = w
                else: out.pop(t, None)
        return out

    @staticmethod
    def swap(f, i):
        out = {}
        for e, v in f.items():
            l = list(e); l[i], l[i + 1] = l[i + 1], l[i]
            out[tuple(l)] = v
        return out

    def demazure(self, f, i, c):
        """c * (f - s_i f)/(y_i - y_{i+1}), 0-based i"""
        p = self.p
        out = {}
        for e, v in f.items():
            a, b = e[i], e[i + 1]
            if a == b:
                continue
            if a > b:
                lo, k, sg = b, a - b, 1
            else:
                lo, k, sg = a, b - a, -1
            vv = (sg * v * c) % p
            l = list(e)
            for r in range(k):
                l[i], l[i + 1] = lo + r, lo + k - 1 - r
                t = tuple(l)
                w = (out.get(t, 0) + vv) % p
                if w: out[t] = w
                else: out.pop(t, None)
        return out

    def psi(self, s, i, f):
        """f . psi_i (1-based i) for f in V_s; returns (new state, polynomial)"""
        a, b = s[i - 1], s[i]
        t = list(s)
        t[i - 1], t[i] = b, a
        t = tuple(t)
        if not is_red(a) and a == b:
            return t, self.demazure(f, i - 1, self.val["r_%d" % a])
        g = self.swap(f, i - 1)
        if key(a) < key(b):
            return t, g
        # Q of the TARGET state t at positions i, i+1
        a2, b2 = t[i - 1], t[i]
        if not is_red(a2) and not is_red(b2):
            if frozenset((a2, b2)) in self.adj:
                return t, self.lin_mul(g, i - 1, self.val["t_%d_%d" % (a2, b2)], i, self.val["t_%d_%d" % (b2, a2)])
            return t, g
        if is_red(b2):
            return t, (self.lin_mul(g, i - 1, self.val["u_%d" % a2], i, 0) if a2 == int(b2[1:]) else g)
        return t, (self.lin_mul(g, i - 1, 0, i, self.val["u_%d" % b2]) if b2 == int(a2[1:]) else g)

    def coeff(self, s, c):
        """coefficient polynomial (dots of the LEFT state s, parameters) -> dict"""
        res = {}
        p = self.p
        for exp, cf in c.iterator_exp_coeff():
            v = int(self.F(cf))
            mono = [0] * self.n
            for pos, power in exp.sparse_iter():
                nm = self.names[pos]
                if nm.startswith("x_"):
                    _, col, idx = nm.split("_")
                    col, idx = int(col), int(idx)
                    q = [j for j in range(len(s)) if s[j] == col][idx - 1]
                    mono[q] += power
                else:
                    v = v * pow(self.val[nm], power, p) % p
            t = tuple(mono)
            w = (res.get(t, 0) + v) % p
            if w: res[t] = w
            else: res.pop(t, None)
        return res

    def compile(self, s, el):
        """el in e_s A e_* (klrw element) -> list of (multiplier poly, word)"""
        out = []
        for b, c in el:
            left = tuple(tok_of_node(x) for x in b.left_state())
            assert left == s, (left, s)
            out.append((self.coeff(s, c), tuple(b.word())))
        return out

    def mul(self, f, g):
        p = self.p
        out = {}
        for e1, v1 in f.items():
            for e2, v2 in g.items():
                t = tuple(a + b for a, b in zip(e1, e2))
                w = (out.get(t, 0) + v1 * v2) % p
                if w: out[t] = w
                else: out.pop(t, None)
        return out

    def act(self, s, comp, f):
        """f in V_s, comp = compiled element; returns the polynomial in V_t (t = right state)"""
        tot = {}
        for mult, word in comp:
            if len(mult) == 1:
                (e, c), = mult.items()
                g = self.mono_mul(f, e, c)
            else:
                g = self.mul(mult, f)
            st = s
            for i in word:
                st, g = self.psi(st, i, g)
                if not g:
                    break
            if g:
                self.add_into(tot, g)
        return tot

    def deg0(self, f):
        """the constant of a polynomial that must be constant"""
        if not f:
            return 0
        assert len(f) == 1 and self.zero_exp in f, "not a constant"
        return f[self.zero_exp]


class Probe:
    def __init__(self, ctx, verts, st_of, h, dq, comps, p=268435399, seed=11, edges=None):
        self.ctx = ctx
        self.Lx = TOP.Lin(ctx, p, seed)          # used only for its bases (klrw basis braids x dot monomials)
        self.E = ctx.P.E if edges is None else edges
        self.verts = verts
        self.st = {v: toks(TOP.colstate(st_of[v])) for v in verts}
        self.kst = {v: st_of[v] for v in verts}
        self.h, self.dq = h, dq
        n = len(next(iter(self.st.values())))
        self.P = PR(ctx.D, self.E, n, p, seed)
        self.F = self.P.F
        self.out = defaultdict(list)
        for (a, b, x) in comps:
            self.out[a].append((b, x))
        self._comp = {}
        self._basis = {}
        self._words = {}
        self.want_span = False
        self.vidx = {v: i for i, v in enumerate(verts)}
        self._mbd = {}
        self.knode = {}
        for v in verts:
            self.knode[self.st[v]] = st_of[v]

    def kstate(self, tk):
        return self.knode[tk]

    def mbd(self, a, b):
        if (a, b) not in self._mbd:
            self._mbd[(a, b)] = BR.min_braid_degree(self.E, colst_of(a), colst_of(b))
        return self._mbd[(a, b)]

    def basis_iter(self, a, b, m):
        """the same basis as basis(), generated lazily (not stored)"""
        ca, cb = colst_of(a), colst_of(b)
        n = len(ca)
        black = [i for i in range(n) if ca[i][0] == "b"]
        for img in BR.bijections(ca, cb):
            d0 = BR.braid_q(self.E, ca, img)
            if d0 > m or (m - d0) % 2:
                continue
            k = (m - d0) // 2
            right = [None] * n
            for i, j in enumerate(img):
                right[j] = i
            word = tuple(braid_from_marked_state(list(range(n)), right))
            for combo in itertools.combinations_with_replacement(black, k):
                e = [0] * n
                for i in combo:
                    e[i] += 1
                yield [({tuple(e): 1}, word)]

    def basis(self, a, b, m):
        """basis of (e_a A e_b)_m (basis theorem F1): for every colour-preserving bijection a -> b a reduced word (klrw's
        braid_from_marked_state, no klrw algebra object), times the dot monomials of the right degree at the source;
        returned compiled: list of [(dot monomial {exp: 1}, word)]"""
        kk = (a, b, m)
        if kk in self._basis:
            return self._basis[kk]
        ca, cb = colst_of(a), colst_of(b)
        n = len(ca)
        black = [i for i in range(n) if ca[i][0] == "b"]
        out = []
        for img in BR.bijections(ca, cb):
            d0 = BR.braid_q(self.E, ca, img)
            if d0 > m or (m - d0) % 2:
                continue
            k = (m - d0) // 2
            ki = tuple(img)
            if ki not in self._words:
                right = [None] * n
                for i, j in enumerate(img):
                    right[j] = i
                self._words[ki] = tuple(braid_from_marked_state(list(range(n)), right))
            word = self._words[ki]
            for combo in itertools.combinations_with_replacement(black, k):
                e = [0] * n
                for i in combo:
                    e[i] += 1
                out.append([({tuple(e): 1}, word)])
        self._basis[kk] = out
        return out

    def dcomp(self, v, w, x):
        kk = (v, w)
        if kk not in self._comp:
            self._comp[kk] = self.P.compile(self.st[v], x)
        return self._comp[kk]

    def span_dim(self, t, s, m):
        """S = dim span{1_t . x : x in (e_t A e_s)_m} (sparse incremental echelon over monomials, mod p);
        S <= dim (g_t A e_s)_m, with equality if g_t A -> V, a -> 1_t.a, is injective there (round 5 certificate)"""
        P = self.P
        pm = P.p
        rows = {}       # leading monomial -> monic row (dict)
        one = P.one()
        for x in self.basis_iter(t, s, m):
            f = P.act(t, x, one)
            while f:
                lead = max(f)
                if lead not in rows:
                    inv = pow(f[lead], pm - 2, pm)
                    rows[lead] = {e: (c * inv) % pm for e, c in f.items()}
                    break
                c = f[lead]
                f = P.add_into(dict(f), rows[lead], -c)
        return len(rows)

    def const(self, f):
        return self.P.deg0(f)

    def reduce_span(self, polys):
        """a basis (subset) of the span of a list of polynomials, mod p"""
        F = self.F
        mons = {}
        for f in polys:
            for e in f:
                mons.setdefault(e, len(mons))
        if not mons:
            return []
        M = matrix(F, len(polys), len(mons))
        for i, f in enumerate(polys):
            for e, v in f.items():
                M[i, mons[e]] = v
        return [polys[i] for i in M.pivot_rows()]

    def run(self, t):
        """probe state t (token tuple; must be one of the vertex states so that its klrw node is known)"""
        P, F = self.P, self.F
        self._basis = {}          # bases depend on the probe: no reuse across probes (memory)
        self._words = {}
        if len(self._mbd) > 200000:
            self._mbd = {}
        one = P.one()
        data = {}      # (v, m) -> (list of polys P_x (pivot rows), list of compiled y (pivot cols), rank)
        for v in self.verts:
            s = self.st[v]
            lo, hi = self.mbd(t, s), -self.mbd(s, t)
            for m in range(lo, hi + 1):
                if (m - lo) % 2:
                    continue
                Y = self.basis(s, t, -m)
                if not Y:
                    continue
                # stream over X = (e_t A e_s)_m, keep only the rows chi_t(x y) that raise the rank (memory O(|Y|))
                pmod = self.P.p
                piv = {}          # pivot column -> reduced row (list)
                keep = []         # polynomials 1_t.x of the kept rows
                ny = len(Y)
                for x in self.basis_iter(t, s, m):
                    f = P.act(t, x, one)
                    if not f:
                        continue
                    row = [0] * ny
                    nz = False
                    for j, y in enumerate(Y):
                        g = P.act(s, y, f)
                        if g:
                            row[j] = self.const(g)
                            nz = True
                    if not nz:
                        continue
                    for c, prow in piv.items():
                        if row[c]:
                            lam = row[c]
                            row = [(a - lam * b) % pmod for a, b in zip(row, prow)]
                    lead = next((j for j in range(ny) if row[j]), None)
                    if lead is None:
                        continue
                    inv = pow(row[lead], pmod - 2, pmod)
                    row = [(a * inv) % pmod for a in row]
                    for c in list(piv):
                        if piv[c][lead]:
                            lam = piv[c][lead]
                            piv[c] = [(a - lam * b) % pmod for a, b in zip(piv[c], row)]
                    piv[lead] = row
                    keep.append(f)
                    if len(piv) == ny:
                        break
                r = len(piv)
                if r:
                    cols = sorted(piv)
                    S = self.span_dim(t, s, m) if self.want_span else 0
                    data[(v, m)] = (keep, [Y[j] for j in cols], r, S)
        blocks = defaultdict(lambda: defaultdict(list))
        for (v, m), (_, _, r, _) in data.items():
            blocks[self.dq[v] + m][self.h[v]].append((v, m))
        res = {}
        for a, byh in blocks.items():
            rk = {}
            for hh in byh:
                if hh - 1 not in byh:
                    continue
                src, tgt = byh[hh], byh[hh - 1]
                tset = {w: mw for (w, mw) in tgt}
                cidx, c0 = {}, 0
                for (w, mw) in tgt:
                    cidx[w] = c0
                    c0 += data[(w, mw)][2]
                rows = []
                for (v, mv) in src:
                    pxs = data[(v, mv)][0]
                    for f in pxs:
                        row = [F(0)] * c0
                        for (w, x) in self.out[v]:
                            if w not in tset:
                                continue
                            g = P.act(self.st[v], self.dcomp(v, w, x), f)
                            if not g:
                                continue
                            for j, y in enumerate(data[(w, tset[w])][1]):
                                z = P.act(self.st[w], y, g)
                                if z:
                                    row[cidx[w] + j] += self.const(z)
                        rows.append(row)
                rk[hh] = matrix(F, rows).rank() if rows and c0 else 0
            for hh, lst in byh.items():
                n0 = sum(data[k][2] for k in lst)
                mult = n0 - rk.get(hh, 0) - rk.get(hh + 1, 0)
                assert mult >= 0
                res[(hh, a)] = (n0, mult)
        m0 = min(m for (v, m) in data) if data else 0
        self.last_footprint = tuple(sorted((repr(v), m - m0, data[(v, m)][2]) for (v, m) in data))
        self.last_spans = [(self.vidx[v], m, data[(v, m)][2], data[(v, m)][3]) for (v, m) in data]
        return res


def vtest(pb, Nlist):
    """homology of V (x)_A P (V = polynomial representation, right module): in total degree N the complex is
    (+)_v (V_v)_{q-degree N - Delta(v)}; q-degree of a monomial of y-degree k in V_s is 2k + delta_s, with
    delta_s = #{i < j : strands of s interacting with crossing degree 1, key order inverted} (the grading of V).
    A contractible P gives an exact complex; a resolution P of M gives Tor^A(V, M)."""
    P = pb.P
    def delta(s):
        d = 0
        for i in range(len(s)):
            for j in range(i + 1, len(s)):
                a, b = s[i], s[j]
                if is_red(a) and is_red(b):
                    continue
                c = BR.cross_q(pb.E, colst_of((a,))[0], colst_of((b,))[0])
                if c == 1 and key(a) > key(b):
                    d += 1
        return d
    dl = {v: delta(pb.st[v]) for v in pb.verts}
    out = {}
    for N in Nlist:
        bas = {}
        for v in pb.verts:
            k2 = N - pb.dq[v] - dl[v]
            if k2 < 0 or k2 % 2:
                continue
            s = pb.st[v]
            black = [i for i in range(len(s)) if not is_red(s[i])]
            mons = []
            for combo in itertools.combinations_with_replacement(black, k2 // 2):
                e = [0] * len(s)
                for i in combo:
                    e[i] += 1
                mons.append(tuple(e))
            bas[v] = (mons, {m: i for i, m in enumerate(mons)})
        byh = defaultdict(list)
        for v in bas:
            byh[pb.h[v]].append(v)
        rk = {}
        for hh in byh:
            if hh - 1 not in byh:
                continue
            tgt = byh[hh - 1]
            cidx, c0 = {}, 0
            for w in tgt:
                cidx[w] = c0
                c0 += len(bas[w][0])
            rows = []
            for v in byh[hh]:
                for mono in bas[v][0]:
                    row = [0] * c0
                    for (w, x) in pb.out[v]:
                        if w not in bas:
                            continue
                        g = P.act(pb.st[v], pb.dcomp(v, w, x), {mono: 1})
                        for e, c in g.items():
                            assert e in bas[w][1], "V (x) P: degree bookkeeping failed"
                            row[cidx[w] + bas[w][1][e]] = (row[cidx[w] + bas[w][1][e]] + c) % P.p
                    rows.append(row)
            rk[hh] = matrix(pb.F, rows).rank() if rows and c0 else 0
        hom = {}
        for hh, vs in byh.items():
            dim = sum(len(bas[v][0]) for v in vs)
            hm = dim - rk.get(hh, 0) - rk.get(hh + 1, 0)
            if hm:
                hom[hh] = hm
        out[N] = hom
        log("  V (x) P in total degree %d: dims by h %s, homology %s" % (
            N, dict(sorted((hh, sum(len(bas[v][0]) for v in vs)) for hh, vs in byh.items())), hom))
    return out


def certificate(pb, rows):
    """round 5 coverage certificate: for every vertex v,
        dim (e_v A e_v)_0  >=  sum over distinct probe types T, positions m of  mult_T(v, m) * S_T(v, m),
    S_T(v, m) = dim span{1_t . (e_t A e_v)_m} <= dim (g_t A e_v)_m.  The true right-hand side (with dim (g_t A e_v)_m) is
    the contribution of the found summands g_t A<-m> of e_v A to (e_v A e_v)_0, and a missing summand g_0 A adds at least
    dim (g_0 A e_v)_0 >= 1.  So EQUALITY certifies that the found types exhaust P_v (and that S_T = dim g_tAe_v there)."""
    best = {}
    for r in rows:
        fp = r["footprint"]
        cur = best.setdefault(fp, {})
        for (vi, m, rk, S) in r["spans"]:
            # same type from several probes: same ranks (normalised footprint); positions may be shifted -> key by
            # (vi, rank-pattern) is not needed: take, per vertex, the multiset {(m - m0, rk, S)} of the first probe,
            # and the maximum S over probes of the same type at the same relative position
            pass
    # per type: relative positions; use the first probe of each footprint, S maximised over its duplicates
    first = {}
    for r in rows:
        fp = r["footprint"]
        sp = r["spans"]
        if not sp:
            continue
        m0 = min(m for (_, m, _, _) in sp)
        rel = {(vi, m - m0): (rk, S) for (vi, m, rk, S) in sp}
        if fp not in first:
            first[fp] = rel
        else:
            for kk, (rk, S) in rel.items():
                if kk in first[fp]:
                    rk0, S0 = first[fp][kk]
                    first[fp][kk] = (rk0, max(S0, S))
    rhs = defaultdict(int)
    for fp, rel in first.items():
        for (vi, mm), (rk, S) in rel.items():
            rhs[vi] += rk * S
    eq = deficit = 0
    worst = []
    for vi, v in enumerate(pb.verts):
        s = pb.st[v]
        lhs = BR.hom_dims(pb.E, colst_of(s), colst_of(s), 0)[0]
        if lhs == rhs[vi]:
            eq += 1
        else:
            deficit += lhs - rhs[vi]
            worst.append((lhs - rhs[vi], lhs, " ".join(map(str, s))))
            assert lhs > rhs[vi], "certificate inequality violated: %s %s %s" % (s, lhs, rhs[vi])
    worst.sort(reverse=True)
    log("  CERTIFICATE dim(e_v A e_v)_0 = sum_T mult * dim span: equality at %d of %d vertices; total deficit %d; "
        "worst %s" % (eq, len(pb.verts), deficit, worst[:5]))
    return eq, worst


def summarise(res):
    surv = sorted((hh, a, mm) for (hh, a), (n0, mm) in res.items() if mm)
    offs = Counter(a - hh for (hh, a, mm) in surv for _ in range(mm))
    allo = Counter(a - hh for (hh, a), (n0, mm) in res.items() for _ in range(n0))
    return surv, offs, allo


def canon_class(tk, adj):
    """lexicographically least state in the commutation class (swaps of adjacent non-interacting strands)"""
    def free(a, b):
        if is_red(a) and is_red(b):
            return False
        if is_red(a) or is_red(b):
            r, c = (a, b) if is_red(a) else (b, a)
            return int(r[1:]) != c
        return a != b and frozenset((a, b)) not in adj
    seen = {tk}
    dq = deque([tk])
    while dq:
        s = dq.popleft()
        for i in range(len(s) - 1):
            if free(s[i], s[i + 1]):
                t = list(s)
                t[i], t[i + 1] = t[i + 1], t[i]
                t = tuple(t)
                if t not in seen:
                    seen.add(t)
                    dq.append(t)
        if len(seen) > 200000:
            break
    return min(seen, key=lambda z: tuple(str(c) for c in z))


def selfcheck(pb, N, seed=5):
    """rho(a*b) = rho(b) o rho(a) on random basis elements between vertex states; chi multiplicative"""
    rnd = random.Random(seed)
    P = pb.P
    sts = sorted(set(pb.st.values()), key=str)
    fails = n = 0
    tries = 0
    while n < N and tries < 50 * N:
        tries += 1
        a, b, c = rnd.choice(sts), rnd.choice(sts), rnd.choice(sts)
        m1 = pb.mbd(a, b) + 2 * rnd.randint(0, 1)
        m2 = pb.mbd(b, c) + 2 * rnd.randint(0, 1)
        X = pb.Lx.basis(pb.kstate(a), pb.kstate(b), m1)[0]
        Y = pb.Lx.basis(pb.kstate(b), pb.kstate(c), m2)[0]
        if not X or not Y:
            continue
        x, y = rnd.choice(X), rnd.choice(Y)
        xy = x * y
        blacks = [q for q in range(len(a)) if not is_red(a[q])]
        f = {}
        for _ in range(3):
            e = [0] * len(a)
            for _ in range(rnd.randint(0, 2)):
                e[rnd.choice(blacks)] += 1
            P.add_into(f, {tuple(e): rnd.randint(1, 5)})
        lhs = P.act(a, P.compile(a, xy), f) if not xy.is_zero() else {}
        rhs = P.act(b, P.compile(b, y), P.act(a, P.compile(a, x), f))
        n += 1
        if lhs != rhs:
            fails += 1
    log("  self-check rho(a*b) = rho(b) o rho(a): %d random pairs of basis elements, %d failures" % (n, fails))
    # chi multiplicative on E_0 of a few states; and the klrw-free bases have the dimensions of klrw's bases
    bad = cnt = 0
    dimbad = 0
    for s in sts[:6]:
        E0 = pb.Lx.basis(pb.kstate(s), pb.kstate(s), 0)[0]
        if len(E0) != len(pb.basis(s, s, 0)):
            dimbad += 1
        for _ in range(8):
            x, y = rnd.choice(E0), rnd.choice(E0)
            cx = P.act(s, P.compile(s, x), P.one())
            cy = P.act(s, P.compile(s, y), P.one())
            xy = x * y
            cxy = P.act(s, P.compile(s, xy), P.one()) if not xy.is_zero() else {}
            cnt += 1
            if P.deg0(cxy) != (P.deg0(cx) * P.deg0(cy)) % P.p:
                bad += 1
    log("  chi_t multiplicative and constant-valued on E_0(t): %d tests, %d failures; basis dimension mismatches %d" % (
        cnt, bad, dimbad))
    # the klrw-free basis spans the same operators: a klrw basis element of (e_s A e_t)_m acts inside their span
    return fails == 0 and bad == 0


_PB = None


def _cut(res):
    hc = getattr(_PB, "hcut", None)
    return res if hc is None else {k: v for k, v in res.items() if k[0] < hc}


def _work(t):
    import hashlib
    if getattr(_PB, "vbar", None) is not None:
        # round 6: the same probe computed in the coinvariant module Vbar with the degree window of 21 section 11.4
        VB, N0, RC = _PB.vbar
        one = {(0,) * len(t): 1}
        res, fp, spans = RC.vprobe_run(_PB, VB, t, [one], [one], N0)
        return t, _cut(res), (fp, spans)
    res = _PB.run(t)
    fp = hashlib.md5(repr(_PB.last_footprint).encode()).hexdigest()[:16]
    return t, _cut(res), (fp, _PB.last_spans)


def analyse(pb, probes, label, out_json=None, workers=1):
    t0 = time.time()
    rows = []
    global _PB
    _PB = pb
    if workers > 1:
        import multiprocessing as mp
        pool = mp.get_context("fork").Pool(workers, maxtasksperchild=25)
        it = pool.imap(_work, probes)
    else:
        it = map(_work, probes)
    for k, (t, res, fpr) in enumerate(it):
        surv, offs, allo = summarise(res)
        lin = len(offs) <= 1
        tot_in = sum(n0 for (n0, mm) in res.values())
        fp, spans = fpr
        rows.append(dict(probe=" ".join(map(str, t)), linear=lin, offsets=dict(offs), all_offsets=dict(allo),
                         surviving=surv, summands_in_brane=tot_in, footprint=fp,
                         spans=spans if pb.want_span else None))
        log("  probe %3d/%d %s: brane summands %d (offsets a-h %s) -> minimal %s; offsets %s %s  [%.0fs]" % (
            k + 1, len(probes), " ".join(map(str, t)), tot_in, dict(allo),
            [(hh, a, mm) for (hh, a, mm) in surv], dict(offs), "LINEAR" if lin else "NOT LINEAR",
            time.time() - t0))
        if out_json and (k % 100 == 99 or k == len(probes) - 1):
            json.dump(dict(label=label, rows=rows), open(out_json, "w"))
    if workers > 1:
        pool.close()          # round 6: release the probe workers before the certificates fork new ones
        pool.join()
    nl = [r for r in rows if not r["linear"]]
    if pb.want_span and getattr(pb, "vbar", None) is None:
        certificate(pb, rows)
    log("%s: %d probes, %d with more than one surviving offset (non-linear)" % (label, len(rows), len(nl)))
    byfp = {}
    for r in rows:
        byfp.setdefault(r["footprint"], r)
    tot = sum(mm for r in byfp.values() for (_, _, mm) in r["surviving"])
    totb = sum(r["summands_in_brane"] for r in byfp.values())
    polys = Counter(tuple(sorted(Counter({hh - min(x[0] for x in r["surviving"]): 0 for (hh, a, mm) in r["surviving"]}).keys()))
                    for r in byfp.values() if r["surviving"])
    ext = Counter()
    for r in byfp.values():
        if r["surviving"]:
            h0 = min(x[0] for x in r["surviving"])
            ext[(h0, tuple((hh - h0, mm) for (hh, a, mm) in r["surviving"]))] += 1
    log("  distinct probe types (by footprint in the brane): %d; their summands in the brane %d, in the minimal "
        "model %d" % (len(byfp), totb, tot))
    log("  Ext polynomials of the distinct probe types: t^h0 * [(h - h0, mult)] : count")
    for k, c in sorted(ext.items()):
        log("     t^%d %s : %d" % (k[0], list(k[1]), c))
    return rows


def main_brane(path, args):
    p = int(args[args.index("--p") + 1]) if "--p" in args else 268435399
    seed = int(args[args.index("--seed") + 1]) if "--seed" in args else 11
    br, verts, states, h, deg, comps, endo = BR.analyse(path)
    env = br["env"]
    st_of = {v: env[v[0]].state(v[1]) for v in verts}
    dq = {v: int(deg[v].ordinary_grading()) for v in verts}
    pb = Probe(br["ctx"], verts, st_of, h, dq, comps, p=p, seed=seed)
    return pb, os.path.basename(path)


def main_brane22(path, args):
    """a brane file of 22_brane.py (verified; loader 22_load.py); Delta(v) = -eq(v) (entries have degree eq(t) - eq(s))"""
    p = int(args[args.index("--p") + 1]) if "--p" in args else 268435399
    seed = int(args[args.index("--seed") + 1]) if "--seed" in args else 11
    LD22 = importlib.import_module("22_load")
    Lb = LD22.load(path)
    raw, K, proj = Lb["raw"], Lb["K"], Lb["proj"]
    ct = [raw["case"][0], int(raw["case"][1])]
    verts = list(range(len(proj)))
    st_of = {v: proj[v]["st"] for v in verts}
    h = {v: int(proj[v]["h"]) for v in verts}
    dq = {v: -int(proj[v]["deg"].ordinary_grading()) for v in verts}
    comps = [(s_, t_, x) for (s_, t_), x in Lb["E"].items()]
    bad = sum(1 for (a_, b_, x) in comps if int(x.degree().ordinary_grading()) != dq[a_] - dq[b_])
    log("%s: %d projectives, %d entries; degree check failures %d; Delta_q - h values %s" % (
        os.path.basename(path), len(verts), len(comps), bad, dict(Counter(dq[v] - h[v] for v in verts))))
    pb = Probe(_Ctx(K, ct), verts, st_of, h, dq, comps, p=p, seed=seed)
    return pb, os.path.basename(path)


class _P:
    pass


class _Ctx:
    def __init__(self, KLRW, ct):
        from degree_model import edges as dynkin_edges
        self.KLRW = KLRW
        self.D = KLRW.base()
        self.Braid = KLRW.KLRWBraid
        self.P = _P()
        self.P.E = dynkin_edges(ct)


def main_env(t, rank, red, wspec, args):
    p = int(args[args.index("--p") + 1]) if "--p" in args else 268435399
    seed = int(args[args.index("--seed") + 1]) if "--seed" in args else 11
    R13 = importlib.import_module("13_lib")
    from cupbrane import minuscule_word
    ct = [t, int(rank)]
    red = int(red)
    if wspec.startswith("minuscule"):
        w = list(minuscule_word(ct, red))
        if ":" in wspec:
            w = w[:int(wspec.split(":")[1])]
    else:
        w = [int(x) for x in (wspec.split(",") if "," in wspec else list(wspec))]
    R = R13.Rec(ct, red, w)
    S = R.S
    m = len(w)
    verts = [(0, frozenset(i + 1 for i in range(m) if e[i])) for e in itertools.product((0, 1), repeat=m)]
    hmax = int(args[args.index("--hmax") + 1]) if "--hmax" in args else None
    if hmax is not None:
        # round 6: the truncated cube h <= hmax (a subcomplex: d lowers h); minimal multiplicities valid for h < hmax
        verts = [v for v in verts if len(v[1]) <= hmax]
        log("truncated cube: %d vertices with h <= %d" % (len(verts), hmax))
    comps = []
    t_d = time.time()
    for k_, v in enumerate(verts):
        for K, el in R.D(m, v[1]).items():
            comps.append((v, (0, frozenset(K)), el))
        if hmax is not None and k_ % 200 == 199:
            log("  differential: %d of %d vertices [%.0fs]" % (k_ + 1, len(verts), time.time() - t_d))
    if hmax is not None:
        vs = set(verts)
        assert all(b in vs for (a_, b, x) in comps), "the truncated cube is not closed under d"
    st_of = {v: S.state(S.labels(v[1])) for v in verts}
    h = {v: len(v[1]) for v in verts}
    adj = defaultdict(list)
    for (a, b, x) in comps:
        dx = x.degree(check_if_homogeneous=True)
        adj[a].append((b, dx, 1))
        adj[b].append((a, dx, -1))
    deg = {}
    zero = comps[0][2].degree() * 0
    for v0 in verts:
        if v0 in deg:
            continue
        deg[v0] = zero
        dqq = deque([v0])
        while dqq:
            a = dqq.popleft()
            for b, dx, sg in adj[a]:
                if b not in deg:
                    deg[b] = deg[a] - dx if sg > 0 else deg[a] + dx
                    dqq.append(b)
    dq = {v: int(deg[v].ordinary_grading()) for v in verts}
    log("word %s (%s%s, red %d): %d vertices, %d components, non-divisible %d; Delta_q - h values %s" % (
        "".join(map(str, w)), t, rank, red, len(verts), len(comps), sum(len(x) for x in R.nondiv.values()),
        dict(Counter(dq[v] - h[v] for v in verts))))
    pb = Probe(_Ctx(S.KLRW, ct), verts, st_of, h, dq, comps, p=p, seed=seed)
    pb.hcut = hmax
    # certificate / missing-type search only where the multiplicities are used (h < hmax)
    pb.cert_hmax = None if hmax is None else hmax - 1
    return pb, "env_%s%s_%d_%s%s" % (t, rank, red, "".join(map(str, w)), "" if hmax is None else "_h%d" % hmax)


if __name__ == "__main__":
    a = sys.argv[1:]
    t0 = time.time()
    if a[0] == "brane":
        pb, label = main_brane(a[1], a)
    elif a[0] == "brane22":
        pb, label = main_brane22(a[1], a)
    else:
        pb, label = main_env(a[1], a[2], a[3], a[4], a)
    log("setup %.0fs" % (time.time() - t0))
    if "--check" in a:
        selfcheck(pb, int(a[a.index("--check") + 1]))
    if "--vtest" in a:
        lo_, hi_ = map(int, a[a.index("--vtest") + 1].split(":"))
        vtest(pb, list(range(lo_, hi_ + 1)))
        if "--vonly" in a:
            sys.exit(0)
    # probes: one state per commutation class of the vertex states
    cls = {}
    ph = int(a[a.index("--probe-hmax") + 1]) if "--probe-hmax" in a else None
    pverts = [v for v in pb.verts if ph is None or pb.h[v] <= ph]
    for v in pverts:
        s = pb.st[v]
        c = canon_class(s, pb.P.adj)
        cls.setdefault(c, s)
    probes = sorted(cls.values(), key=lambda z: tuple(map(str, z)))
    if "--probes" in a and a[a.index("--probes") + 1] == "near":
        # add the states at distance one (one adjacent transposition of interacting strands) from a vertex state
        extra = {}
        for v in pverts:
            ks = pb.kst[v]
            s = pb.st[v]
            for i in range(len(s) - 1):
                if is_red(s[i]) and is_red(s[i + 1]):
                    continue
                nodes = list(ks)
                nodes[i], nodes[i + 1] = nodes[i + 1], nodes[i]
                kt = ks.parent()._element_constructor_(tuple(nodes))
                t = tuple(tok_of_node(x) for x in kt)
                c = canon_class(t, pb.P.adj)
                if c in cls or c in extra:
                    continue
                extra[c] = t
                pb.knode[t] = kt
        log("extra probes at distance one: %d" % len(extra))
        probes += sorted(extra.values(), key=lambda z: tuple(map(str, z)))
        if "--near2" in a:
            # distance two; with --near2only only these are run (the others are assumed done in another run)
            extra2 = {}
            for t1 in list(extra.values()):
                ks = pb.knode[t1]
                for i in range(len(t1) - 1):
                    if is_red(t1[i]) and is_red(t1[i + 1]):
                        continue
                    nodes = list(ks)
                    nodes[i], nodes[i + 1] = nodes[i + 1], nodes[i]
                    kt = ks.parent()._element_constructor_(tuple(nodes))
                    t = tuple(tok_of_node(x) for x in kt)
                    c = canon_class(t, pb.P.adj)
                    if c in cls or c in extra or c in extra2:
                        continue
                    extra2[c] = t
                    pb.knode[t] = kt
            log("extra probes at distance two: %d" % len(extra2))
            p2 = sorted(extra2.values(), key=lambda z: tuple(map(str, z)))
            probes = p2 if "--near2only" in a else probes + p2
    if "--probe-verts" in a:
        # round 6: probe the states of the listed cube vertices (env mode; "6,12,15,16;6,12,15", "-" = the empty set)
        sel = []
        for spec in a[a.index("--probe-verts") + 1].split(";"):
            I = frozenset() if spec == "-" else frozenset(int(x) for x in spec.split(","))
            sel.append(pb.st[(0, I)])
        probes = list(dict.fromkeys(sel))
    if "--only" in a:
        k0, k1 = map(int, a[a.index("--only") + 1].split(":"))
        probes = probes[k0:k1]
    log("vertex states %d, commutation classes (probes) %d" % (len(set(pb.st.values())), len(probes)))
    out = a[a.index("--json") + 1] if "--json" in a else None
    nw = int(a[a.index("--workers") + 1]) if "--workers" in a else 1
    pb.want_span = "--cert" in a or "--tracecert" in a or "--lamrank" in a or "--missing" in a
    if "--vbcheck" in a or "--tracecert" in a or "--lamrank" in a or "--missing" in a or "--summary" in a:
        RC = importlib.import_module("21_rankcert")
    if "--vbcheck" in a:
        RC.selfcheck(pb, int(a[a.index("--vbcheck") + 1]))
    pb.vbar = None
    if "--vbar" in a:
        RC = importlib.import_module("21_rankcert")
        VB = RC.Vbar(pb.P)
        for v in pb.verts:
            for pos in VB.groups(pb.st[v]):
                VB.table(len(pos))
        N0 = max(sum(mm) for L in VB.artin(pb.st[pb.verts[0]]).values() for mm in L)
        pb.vbar = (VB, N0, RC)
        RC.degree_check(pb, VB)
        log("probes computed in Vbar (dim %d, top degree N0 = %d), degree window bounded by its support" % (
            sum(len(L) for L in VB.artin(pb.st[pb.verts[0]]).values()), N0))
    if "--rows-from" in a:
        # round 6: reuse the probe rows (with spans) of an earlier run with the same prime, seed and probe set
        rows = json.load(open(a[a.index("--rows-from") + 1]))["rows"]
        log("probe rows loaded from %s: %d rows, %d footprints" % (
            a[a.index("--rows-from") + 1], len(rows), len(set(r["footprint"] for r in rows))))
    else:
        rows = analyse(pb, probes, label, out, workers=nw)
    if "--summary" in a:
        RC.summary(rows, label)
    if "--tracecert" in a:
        RC.trace_certificate(pb, rows, workers=nw, canon=canon_class, label=label)
    if "--lamrank" in a:
        RC.lam_certificate(pb, rows, workers=nw, label=label)
    if "--missing" in a:
        # round 6: decompose Ebar(s) at the deficit vertex states and probe every summand class (21 section 11.3)
        rows2, new_rows = RC.missing_types(pb, rows, label=label, workers=nw)
        if "--missing-json" in a:
            json.dump(dict(label=label, rows=rows2, new_rows=new_rows), open(a[a.index("--missing-json") + 1], "w"))
        if "--lamrank" in a and new_rows:
            RC.lam_certificate(pb, rows2, workers=nw, label=label + " with the new types")
    log("total %.0fs" % (time.time() - t0))
