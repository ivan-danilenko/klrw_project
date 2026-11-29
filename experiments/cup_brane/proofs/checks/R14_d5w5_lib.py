"""
R14 (referee of 14/15) -- independent re-implementation of the normal-form hom space M_N of 10 Def. 5.2 on a set of
source vertices, the chain-map system d_S X + X d_T = 0 and an EXACT solver over QQ (fraction-free over ZZ, with
certificates).  Used for the claim of 15 section 2 that N does not exist at D_5 omega_5 step 0.

Only 12_lib is used (tree-formula envelopes S, T, their differentials, the klrw basis braid of a bijection).
Everything else is written here from the text of 10 Def. 5.2 / 15 section 1:
  * coordinate = (U, U2, sigma, dot monomial at the source); element = klrw basis braid of sigma * dots * the
    parameter monomial forced by the degree; degrees taken from klrw itself (element.degree()), the vertex
    degrees by a walk along the differential with a homogeneity check on every component;
  * strand-monotone = no strand crosses a red strand from right to left (region A < B < C non-decreasing);
  * Xin5 = 10 Def. 5.2 (2) literally (movers = elements whose stack differs between S and T; depth = position in
    the stack of the SOURCE envelope);
  * exact elimination over ZZ (fraction-free, sparse), tracking row combinations, so that an inconsistency comes
    with a left-kernel certificate y (y A = 0, y b != 0) that is then re-verified against the original rows.
"""
import os
import sys
import time
import itertools
import importlib
from collections import defaultdict, Counter
from fractions import Fraction
from math import gcd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("12_lib")
from sage.all import QQ, ZZ, matrix, vector  # noqa: E402


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------------------------------------ degrees
class Deg:
    def __init__(self, ctx):
        self.ctx = ctx
        self.KL = ctx.KLRW
        self.G = self.KL.grading_group
        D = ctx.D
        self.D = D
        self.names = list(D.variable_names())
        self.pn = [n for n in self.names if not n.startswith("x_")]
        self.xn = [n for n in self.names if n.startswith("x_")]
        v = lambda n: tuple(int(a) for a in D.element_degree(D(n), self.G)._vector_())
        self.pdeg = {n: v(n) for n in self.pn}
        self.xdeg = {n: v(n) for n in self.xn}
        self.dim = len(next(iter(self.pdeg.values())))
        # the q coordinate: zero on every parameter, 2 on every dot
        qs = [i for i in range(self.dim) if all(d[i] == 0 for d in self.pdeg.values()) and all(d[i] == 2 for d in self.xdeg.values())]
        assert len(qs) == 1
        self.q = qs[0]
        self.A = matrix(QQ, [list(self.pdeg[n]) for n in self.pn]).transpose()
        assert self.A.rank() == len(self.pn), "parameter degrees dependent"
        self.colours = sorted(set(int(n.split("_")[1]) for n in self.xn))
        self.mult = Counter(int(n.split("_")[1]) for n in self.xn)
        self.cdeg = {c: self.xdeg["x_%d_1" % c] for c in self.colours}
        self._sol = {}

    def vec(self, g):
        return tuple(int(a) for a in g._vector_())

    def of(self, el):
        return self.vec(el.degree(check_if_homogeneous=True))

    def params_for(self, R):
        """unique exponent vector e (dict name -> exponent >= 0) with sum e_n deg(n) = R, else None"""
        R = tuple(R)
        if R in self._sol:
            return self._sol[R]
        try:
            e = self.A.solve_right(vector(QQ, R))
        except ValueError:
            self._sol[R] = None
            return None
        if self.A * e != vector(QQ, R) or any(x.denominator() != 1 or x < 0 for x in e):
            self._sol[R] = None
            return None
        out = {n: int(x) for n, x in zip(self.pn, e) if x}
        self._sol[R] = out
        return out


def vadd(a, b):
    return tuple(x + y for x, y in zip(a, b))


def vsub(a, b):
    return tuple(x - y for x, y in zip(a, b))


class VertexDeg:
    """Delta(U): degree of a component U -> W is Delta(W) - Delta(U); Delta(empty) = 0; computed along d and
    checked for homogeneity on every component of d(U)."""

    def __init__(self, env, dg):
        self.env, self.dg = env, dg
        self.c = {frozenset(): (0,) * dg.dim}
        self.checked = 0

    def __call__(self, U):
        if U in self.c:
            return self.c[U]
        comps = self.env.d(U)
        vals = set()
        for w, x in comps.items():
            vals.add(vsub(self(w), self.dg.of(x)))
            self.checked += 1
        assert len(vals) == 1, ("inhomogeneous vertex degree", U, vals)
        self.c[U] = vals.pop()
        return self.c[U]


# ------------------------------------------------------------------------------------------------ predicates
def region(env, q, U):
    if env.side[q] == "L":
        return 1 if q in U else 0
    return 2 if q in U else 1


class NF:
    """strand-monotone and Xin5 (10 Def. 5.2), written from the text"""

    def __init__(self, P, S, T):
        self.P, self.S, self.T = P, S, T
        self.movers = frozenset(q for q in P.elems if S.side[q] != T.side[q])
        self.depth = {}
        for i, q in enumerate(S.left):
            self.depth[q] = ("L", i + 1)
        for i, q in enumerate(S.right):
            self.depth[q] = ("R", i + 1)
        lt = lambda a, b: (a, b) in P.less
        adj = lambda a, b: frozenset((P.colour[a], P.colour[b])) in P.E
        self.lk = {}
        for a in P.elems:
            for b in P.elems:
                if a != b and P.colour[a] == P.colour[b]:
                    lo, hi = (a, b) if lt(a, b) else (b, a)
                    self.lk[frozenset((a, b))] = [y for y in P.elems if lt(lo, y) and lt(y, hi) and adj(y, lo)]

    def monotone(self, U, U2, sig):
        return all(region(self.T, sig[a], U2) >= region(self.S, a, U) for a in self.P.elems)

    def xin5_ok(self, U, U2, sig):
        P = self.P
        cross = set(a for a in P.elems if region(self.S, a, U) != region(self.T, sig[a], U2))
        pairs = set(frozenset((a, sig[a])) for a in P.elems if sig[a] != a and sig[sig[a]] == a)
        exch = set(x for pr in pairs for x in pr)
        for pr in pairs:
            for stack in ("L", "R"):
                Ls = [y for y in self.lk[pr] if self.depth[y][0] == stack and y not in self.movers and y not in exch]
                if not any(y in cross for y in Ls):
                    continue
                inner = min(Ls, key=lambda y: self.depth[y][1])
                if inner not in cross:
                    return False
        return True


def colour_perms(P):
    by = defaultdict(list)
    for q in P.elems:
        by[P.colour[q]].append(q)
    groups = list(by.values())
    for ch in itertools.product(*[list(itertools.permutations(g)) for g in groups]):
        s = {}
        for g, im in zip(groups, ch):
            s.update(zip(g, im))
        yield s


# ------------------------------------------------------------------------------------------------ the space
class Space:
    """coordinates of homogeneous maps S -> T of degree `off` (component U -> U2 has degree DT(U2) - DS(U) + off),
    |U2| = |U| + hshift, on the given sources; filters: mono, xin5; at most max_dots dots."""

    def __init__(self, ctx, S, T, sources, off, hshift=0, mono=True, xin5=True, max_dots=4, targets=None, verbose=True):
        self.ctx, self.S, self.T = ctx, S, T
        self.P = ctx.P
        self.dg = Deg(ctx)
        self.DS, self.DT = VertexDeg(S, self.dg), VertexDeg(T, self.dg)
        self.nf = NF(self.P, S, T)
        self.off = tuple(off)
        self.sources = list(sources)
        self.coords = []
        self.stats = Counter()
        t0 = time.time()
        sigs = list(colour_perms(self.P))
        Tverts = list(targets) if targets is not None else list(T.vertices())
        for U in self.sources:
            dU = self.DS(U)
            for U2 in Tverts:
                if len(U2) != len(U) + hshift:
                    continue
                for sig in sigs:
                    self.stats["cand"] += 1
                    if mono and not self.nf.monotone(U, U2, sig):
                        continue
                    if xin5 and not self.nf.xin5_ok(U, U2, sig):
                        self.stats["xin5_excluded"] += 1
                        continue
                    b = L.braid(S, U, T, U2, sig)
                    bdeg = self.dg.of(self.ctx.KLRW.term(b, self.ctx.D(1)))
                    R = vsub(vadd(vsub(self.DT(U2), dU), self.off), bdeg)
                    if R[self.dg.q] % 2 or R[self.dg.q] < 0:
                        continue
                    nd = R[self.dg.q] // 2
                    if nd > max_dots:
                        self.stats["too_many_dots"] += 1
                        continue
                    for cm in itertools.combinations_with_replacement(self.dg.colours, nd):
                        Rp = R
                        for c in cm:
                            Rp = vsub(Rp, self.dg.cdeg[c])
                        e = self.dg.params_for(Rp)
                        if e is None:
                            continue
                        per = Counter(cm)
                        lists = [list(itertools.combinations_with_replacement(["x_%d_%d" % (c, i + 1) for i in range(self.dg.mult[c])], k))
                                 for c, k in sorted(per.items())]
                        for combo in itertools.product(*lists):
                            dots = Counter(v for tup in combo for v in tup)
                            self.coords.append((U, U2, tuple(sorted(sig.items())), tuple(sorted(dots.items())), tuple(sorted(e.items())), b))
                            self.stats["coords"] += 1
        if verbose:
            log("   space: %d coordinates on %d sources [%.1fs] %s" % (len(self.coords), len(self.sources), time.time() - t0, dict(self.stats)))

    def element(self, k, coeff=1):
        U, U2, sig, dots, e, b = self.coords[k]
        D = self.ctx.D
        m = D(coeff)
        for n, x in e:
            m *= D(n) ** x
        for n, x in dots:
            m *= D(n) ** x
        return self.ctx.KLRW.term(b, m)

    def find(self, U, U2, sig=None, dots=()):
        sid = tuple(sorted((sig or {q: q for q in self.P.elems}).items()))
        return [k for k, c in enumerate(self.coords) if c[0] == U and c[1] == U2 and c[2] == sid and c[3] == tuple(dots)]


def expand(x):
    """klrw element -> dict (word, exponent tuple) -> integer coefficient"""
    out = {}
    for b, cf in x:
        w = tuple(b.word())
        for e, c in cf.iterator_exp_coeff():
            assert c.denominator() == 1
            out[(w, tuple(e))] = out.get((w, tuple(e)), 0) + int(c)
    return {k: v for k, v in out.items() if v}


def assemble(sp, sources_closed=True):
    """columns = coordinates; rows = coordinates of (d_S X + X d_T)(U -> w) for U in sp.sources.
    Requires: every d_S-target of a source is a source (checked)."""
    S, T = sp.S, sp.T
    src = set(sp.sources)
    inc = defaultdict(list)
    for Up in sp.sources:
        for U, a in S.d(Up).items():
            assert U in src, ("piece not closed under d_S", Up, U)
            inc[U].append((Up, a))
    rowid = {}
    cols = []
    t0 = time.time()
    for k in range(len(sp.coords)):
        U, U2 = sp.coords[k][0], sp.coords[k][1]
        E = sp.element(k)
        col = defaultdict(int)
        for Up, a in inc.get(U, ()):
            for key, c in expand(a * E).items():
                r = rowid.setdefault((Up, U2) + key, len(rowid))
                col[r] += c
        for w, b in T.d(U2).items():
            for key, c in expand(E * b).items():
                r = rowid.setdefault((U, w) + key, len(rowid))
                col[r] += c
        cols.append({r: v for r, v in col.items() if v})
        if k and k % 2000 == 0:
            log("      assembled %d/%d [%.0fs]" % (k, len(sp.coords), time.time() - t0))
    log("   system: %d rows x %d columns [%.1fs]" % (len(rowid), len(cols), time.time() - t0))
    return rowid, cols


# ------------------------------------------------------------------------------------------------ exact solver
def exact_solve(ncols, cols, fixed, track=True, verbose=True):
    """
    Solve sum_k x_k cols[k] = 0 with x_k = fixed[k] (k in fixed), exactly over QQ.
    Fraction-free elimination over ZZ on sparse rows (row content removed after each step).
    Returns dict(consistent, rank, nfree, kernel_dim, pivots, cert) -- cert = {orig_row: Fraction} with
    y A_free = 0 and y b != 0 when inconsistent (re-verified by verify_cert).
    """
    t0 = time.time()
    rows = defaultdict(dict)
    rhs = defaultdict(int)
    for k in range(ncols):
        for r, v in cols[k].items():
            if k in fixed:
                rhs[r] -= v * fixed[k]
            else:
                rows[r][k] = v
    allr = sorted(set(rows) | set(r for r in rhs if rhs[r]))
    work = []
    for r in allr:
        work.append([dict(rows.get(r, {})), rhs.get(r, 0), {r: 1} if track else None])
    work.sort(key=lambda w: len(w[0]))
    pivots = {}       # col -> [row dict, rhs, comb] with row[col] = pivot value (integer)
    order = []
    cert = None
    for wr in work:
        rw, bv, comb = wr
        while True:
            hit = [c for c in rw if c in pivots]
            if not hit:
                break
            c = min(hit, key=lambda z: pivots[z][3])
            prow, pb, pcomb, _ = pivots[c]
            a, pv = rw[c], prow[c]
            g = gcd(a, pv)
            fa, fp = pv // g, a // g          # new = fa*rw - fp*prow
            new = {}
            for c2, v in rw.items():
                new[c2] = fa * v
            for c2, v in prow.items():
                nv = new.get(c2, 0) - fp * v
                if nv:
                    new[c2] = nv
                else:
                    new.pop(c2, None)
            bv = fa * bv - fp * pb
            if track:
                nc = {o: fa * v for o, v in comb.items()}
                for o, v in pcomb.items():
                    nv = nc.get(o, 0) - fp * v
                    if nv:
                        nc[o] = nv
                    else:
                        nc.pop(o, None)
                comb = nc
            # remove content
            cont = 0
            for v in new.values():
                cont = gcd(cont, v)
            cont = gcd(cont, bv)
            if track:
                for v in comb.values():
                    cont = gcd(cont, v)
            if cont > 1:
                new = {c2: v // cont for c2, v in new.items()}
                bv //= cont
                if track:
                    comb = {o: v // cont for o, v in comb.items()}
            rw = new
        if not rw:
            if bv:
                cert = (comb, bv)
                if verbose:
                    log("   INCONSISTENT over QQ (exact) [%.1fs]: certificate with %d original rows" % (time.time() - t0, len(comb) if comb else -1))
                return dict(consistent=False, cert=cert, rank=len(pivots), time=time.time() - t0, allrows=allr)
            continue
        c0 = min(rw, key=lambda z: (len(cols[z]), z))
        pivots[c0] = [rw, bv, comb, len(order)]
        order.append(c0)
    nfree = ncols - len(fixed)
    res = dict(consistent=True, rank=len(pivots), nfree=nfree, kernel_dim=nfree - len(pivots), pivots=pivots, order=order,
               time=time.time() - t0)
    if verbose:
        log("   consistent over QQ: %d free unknowns, rank %d, kernel %d [%.1fs]" % (nfree, len(pivots), nfree - len(pivots), time.time() - t0))
    return res


def verify_cert(cols, fixed, comb):
    """y A_free = 0 and y b != 0 on the ORIGINAL columns (b = - sum_{k fixed} fixed[k] col_k)"""
    for k, col in enumerate(cols):
        if k in fixed:
            continue
        s = sum(comb.get(r, 0) * v for r, v in col.items())
        if s:
            return False, "y A != 0 at column %d" % k
    yb = 0
    for k in fixed:
        yb -= fixed[k] * sum(comb.get(r, 0) * v for r, v in cols[k].items())
    return yb != 0, "y b = %s" % yb


def particular_and_kernel(ncols, fixed, res):
    """from the echelon data: a particular solution (free = 0) and a kernel basis (one vector per free column), exact"""
    pivots, order = res["pivots"], res["order"]
    free = [k for k in range(ncols) if k not in fixed and k not in pivots]

    def back(xinit, bscale):
        x = dict(xinit)
        for c in reversed(order):
            rw, bv, _, _ = pivots[c]
            s = Fraction(bv * bscale)
            for c2, v in rw.items():
                if c2 != c:
                    s -= v * x.get(c2, 0)
            x[c] = s / rw[c]
        return x
    part = back({k: Fraction(v) for k, v in fixed.items()}, 1)
    kern = [back({f: Fraction(1)}, 0) for f in free]
    return part, kern, free
