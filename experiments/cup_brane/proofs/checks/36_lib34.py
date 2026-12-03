#!/usr/bin/env python3
"""36 (front 36, end-to-end) -- VERBATIM COPY of 34_lib.py (front 34, working copy of 2026-12-02 15:47, SHA-256 prefix
54f16f966ac10045), copied 2026-12-03; only change: data directory 34_data -> 36_data.  Front 34 may still change its
own file; this copy is frozen.
"""
"""
34 -- library of front 34 (joint propagation of the quadratic relations).

PRODUCTS-FREE INPUT ONLY: this module reads
  * 34_data/cartan_CASE.json.gz  (34_cartan.py: C' mod q^4 from the states; arrows = {[q^1]C' = 1}),
  * 34_data/rule_CASE.json.gz    (34_rule.py: Rule 32.8 at whole types, polynomial representation, no KLRW product).
It never opens R31_data/rel_*, 31_data/rel_*, any product pickle or any stored complex (those are read only by the
separate verification script 34_verify.py).

Imported read-only from the referees' code: R31_ruleg.batch_rank / fmod / span_basis / annihilator (modular ranks,
small GF(2) helpers), R31_lib.rank / left_kernel / rref / GF2 (exact linear algebra over Q with Fractions).

Model (34 §1):
  * the quiver: types T, arrows a_TU for [q^1]C'_TU = 1 (symmetric);
  * off-diagonal relations R(T,V), T != V, by the SHAPE RULE (Conj. 31.3) from k = #2-paths and b = [q^2]C'_TV:
      Z (b = 0): every 2-path is a relation;  F (b = k): none;
      P (b = 1, k >= 2): p_{U_i} - sigma_i p_{U_0} (i >= 1), sigma_i = (-1)^{bit};
      C (b = k-1 >= 2): one relation p_{U_0} + sum_{i>=1} c_i p_{U_i}, c_i = (-1)^{bit};
    (U_0 < U_1 < ... the middle vertices) -- in the normalisation in which every off-diagonal coefficient is +-1
    (invariant form of Conj. 31.3, R31 §1.2).  The bits are ABSOLUTE (bit 0 = coefficient +1 as written above).
  * diagonal relation spaces D(T) subset Q^{N(T)} of dimension |N(T)| - [q^2]C'_TT: from Rule 32.8 at covered
    types, D = 0 or D = everything where the dimension forces it, otherwise unknown;
  * the degree-3 numbers: dim A_3(T,W) = #3-paths - rank(R(x)V + V(x)R)(T,W) must equal [q^3]C'_TW.
"""
import os
import sys
import json
import gzip
import time
from fractions import Fraction
from collections import defaultdict, Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R31_ruleg as RG  # noqa: E402
from R31_lib import rank as qrank, left_kernel, rref, GF2  # noqa: E402

RG.EXACT_LOW = True          # a rank below the target modulo both primes is decided exactly over Q (never guessed)
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def jload(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return json.load(f)


def key(a, b):
    return "%d,%d" % (a, b)


# ================================================================================================= inputs
class Case:
    def __init__(self, case, use_rule=True, partial=False):
        self.case = case
        c = jload(os.path.join(HERE, "36_data", "cartan_%s.json.gz" % case))
        self.n = c["ntypes"]
        self.whole = c["whole"]
        self.arrows = sorted(tuple(a) for a in c["arrows"])
        self.aidx = {a: i for i, a in enumerate(self.arrows)}
        self.c2 = {tuple(int(x) for x in k.split(",")): v for k, v in c["c2"].items()}
        self.c3 = {tuple(int(x) for x in k.split(",")): v for k, v in c["c3"].items()}
        self.out = defaultdict(list)
        self.inn = defaultdict(list)
        for (a, b) in self.arrows:
            self.out[a].append(b)
            self.inn[b].append(a)
        for T in range(self.n):
            self.out[T].sort()
            self.inn[T].sort()
            assert self.out[T] == self.inn[T], "quiver not symmetric at %d" % T
        self.N = {T: self.out[T] for T in range(self.n)}
        self.dimD = {T: len(self.N[T]) - self.c2.get((T, T), 0) for T in range(self.n)}
        self.covered = set(T for T in range(self.n) if self.whole[T] and all(self.whole[U] for U in self.N[T]))
        self.build_offdiag()
        # diagonal spaces: dict T -> list of rows {U: Fraction} (None = unknown)
        self.D = {T: None for T in range(self.n)}
        self.Dsrc = {}
        for T in range(self.n):
            if self.dimD[T] == 0:
                self.D[T], self.Dsrc[T] = [], "dim 0"
            elif self.dimD[T] == len(self.N[T]):
                self.D[T], self.Dsrc[T] = [{U: Fraction(1)} for U in self.N[T]], "dim |N|"
        self.rule = None
        self.partial = {}
        if use_rule:
            r = jload(os.path.join(HERE, "36_data", "rule_%s.json.gz" % case))
            self.rule = r
            for Ts, e in r["types"].items():
                T = int(Ts)
                assert e["nbrs"] == self.N[T]
                rows = [{e["nbrs"][i]: Fraction(c) for i, c in row} for row in e["ker"]]
                if e["covered"]:
                    if e["cert"]:
                        assert len(rows) == self.dimD[T], (T, len(rows), self.dimD[T])
                        if self.D[T] is None:
                            self.D[T], self.Dsrc[T] = rows, "rule 32.8"
                elif e["cert"]:
                    self.partial[T] = rows       # D(T) cap Q^{whole nbrs} (only used with --partial)
        self.use_partial = partial

    # ------------------------------------------------------------------------------------------- off-diagonal
    def build_offdiag(self):
        mids = defaultdict(list)
        for (T, U) in self.arrows:
            for V in self.out[U]:
                mids[(T, V)].append(U)
        self.mids = {k: sorted(v) for k, v in mids.items()}
        self.Rel = {}           # (T,V), T != V -> list of (row {U: Fraction}, bitmap {U: bit})
        self.bits = []          # bit -> (T, V, U_i, U_0)
        self.shape = {}
        self.outside = []
        for (T, V), Us in sorted(self.mids.items()):
            if T == V:
                continue
            k = len(Us)
            b = self.c2.get((T, V), 0)
            if b == 0:
                self.shape[(T, V)] = ("Z", k)
                self.Rel[(T, V)] = [({U: Fraction(1)}, {}) for U in Us]
            elif b == k:
                self.shape[(T, V)] = ("F", k)
                self.Rel[(T, V)] = []
            elif b == 1:
                self.shape[(T, V)] = ("P", k)
                U0 = Us[0]
                rows = []
                for U in Us[1:]:
                    j = len(self.bits)
                    self.bits.append((T, V, U, U0))
                    rows.append(({U: Fraction(1), U0: Fraction(-1)}, {U0: j}))
                self.Rel[(T, V)] = rows
            elif b == k - 1:
                self.shape[(T, V)] = ("C", k)
                U0 = Us[0]
                row = {U: Fraction(1) for U in Us}
                bm = {}
                for U in Us[1:]:
                    bm[U] = len(self.bits)
                    self.bits.append((T, V, U, U0))
                self.Rel[(T, V)] = [(row, bm)]
            else:
                self.shape[(T, V)] = ("outside", k)
                self.outside.append((T, V, k, b))
        self.nb = len(self.bits)
        # the four arrows of every bit (as arrow indices)
        A = self.aidx
        self.bitarrows = [(A[(T, U)], A[(U, V)], A[(T, U0)], A[(U0, V)]) for (T, V, U, U0) in self.bits]

    def known(self, T):
        return self.D[T] is not None

    # ------------------------------------------------------------------------------------------- pairs
    def pairs_from(self, T, only=None):
        """all pairs (T, W) joined by 3-paths (W in `only` if given): yields Pair objects (rows with absolute bits)"""
        out = self.out
        byW = defaultdict(list)
        for U in out[T]:
            for V in out[U]:
                for W in out[V]:
                    if only is None or W in only:
                        byW[W].append((U, V))
        for W in sorted(byW):
            yield self.make_pair(T, W, sorted(set(byW[W])))

    def pair(self, T, W):
        out = self.out
        ps = sorted(set((U, V) for U in out[T] for V in out[U] if W in out[V]))
        return self.make_pair(T, W, ps)

    def make_pair(self, T, W, ps):
        p = Pair()
        p.T, p.W, p.paths = T, W, len(ps)
        p.adj = (W in self.out[T])
        p.needs = sorted(set([T, W])) if p.adj else []
        p.c3 = self.c3.get((T, W), 0)
        p.r0 = p.paths - p.c3
        idx = {q: i for i, q in enumerate(ps)}
        p.idx = idx
        rows, tags = [], []
        ent = defaultdict(list)
        p.missing = [X for X in p.needs if self.D[X] is None]
        Vs = sorted(set(v for _, v in ps))
        Us = sorted(set(u for u, _ in ps))
        for V in Vs:
            if V == T:
                if self.D[T] is None:
                    continue
                for r in self.D[T]:
                    row = {idx[(U, T)]: c for U, c in r.items()}
                    rows.append(row)
                    tags.append(("D", T))
                continue
            for (r, bm) in self.Rel.get((T, V), []):
                row = {idx[(U, V)]: c for U, c in r.items()}
                for U, j in bm.items():
                    ent[j].append((len(rows), idx[(U, V)]))
                rows.append(row)
                tags.append(("L", V))
        for U in Us:
            if U == W:
                if self.D[W] is None:
                    continue
                for r in self.D[W]:
                    row = {idx[(W, V)]: c for V, c in r.items()}
                    rows.append(row)
                    tags.append(("D", W))
                continue
            for (r, bm) in self.Rel.get((U, W), []):
                row = {idx[(U, V)]: c for V, c in r.items()}
                for V, j in bm.items():
                    ent[j].append((len(rows), idx[(U, V)]))
                rows.append(row)
                tags.append(("R", U))
        p.rows, p.tags = rows, tags
        p.ent = dict(ent)
        p.inv = sorted(ent)
        return p

    # ------------------------------------------------------------------------------------------- gauge
    def components(self, T, rows=None):
        """matroid components of the 2-cycles at a type with known D(T) (union of RREF supports; R31_ruleg).  With
        `rows` given: the components of that subspace instead (used for the partial-rule spaces)."""
        NT = self.N[T]
        parent = {u: u for u in NT}

        def find(u):
            while parent[u] != u:
                parent[u] = parent[parent[u]]
                u = parent[u]
            return u
        rws = self.D[T] if rows is None else rows
        for r in rref([dict(x) for x in rws])[1] if rws else []:
            us = list(r)
            for u in us[1:]:
                a, b = find(us[0]), find(u)
                if a != b:
                    parent[a] = b
        comp = defaultdict(list)
        for u in NT:
            comp[find(u)].append(u)
        return [sorted(c) for c in comp.values()]

    def local_gauge(self, p):
        """basis (ints over the positions of p.inv) of the projection onto p's bits of the group of arrow sign changes
        that preserve the diagonal spaces occurring in p's rows (D(T), D(W) for an adjacent pair)"""
        inv = p.inv
        var = {}
        for j in inv:
            for a in self.bitarrows[j]:
                var.setdefault(a, len(var))
        cons = []
        for X in p.needs:
            if self.D[X] is None:
                continue
            for c in self.comps(X):
                for u, u2 in zip(c, c[1:]):
                    row = 0
                    for a in (self.aidx[(X, u)], self.aidx[(u, X)], self.aidx[(X, u2)], self.aidx[(u2, X)]):
                        if a not in var:
                            var[a] = len(var)
                        row ^= 1 << var[a]
                    cons.append(row)
        nv = len(var)
        if cons:
            gens = RG.annihilator(RG.span_basis(cons), nv)
        else:
            gens = [1 << i for i in range(nv)]
        bitvars = [[var[a] for a in self.bitarrows[j]] for j in inv]
        imgs = []
        for g in gens:
            y = 0
            for t, vs in enumerate(bitvars):
                s = 0
                for v in vs:
                    s ^= (g >> v) & 1
                if s:
                    y |= 1 << t
            if y:
                imgs.append(y)
        return RG.span_basis(imgs)

    def comps(self, X):
        if not hasattr(self, "_comps"):
            self._comps = {}
        if X not in self._comps:
            self._comps[X] = self.components(X)
        return self._comps[X]

    def reset_comps(self):
        self._comps = {}

    def global_gauge_images(self, known, extra=None):
        """generators of the group G_K of arrow sign changes preserving D(T) for every T in `known`, and their images on
        the bits (as python ints over self.nb bits).  G_K = {eps : eps_TU + eps_UT constant on each matroid component of
        D(T), T in known}; generators: a_e (flip both arrows of an edge e) and b_C (flip the arrow (min, max) of every edge
        of a class C of edges, classes = union of the edges {T,U},{T,U'} with U, U' in one component at a known T)."""
        edges = sorted(set((min(a, b), max(a, b)) for (a, b) in self.arrows))
        eidx = {e: i for i, e in enumerate(edges)}
        parent = list(range(len(edges)))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        cl = [(T, self.comps(T)) for T in known]
        for T, rows in (extra or {}).items():
            cl.append((T, self.components(T, rows)))       # sign changes must also preserve these subspaces
        for T, cs in cl:
            for c in cs:
                for u, u2 in zip(c, c[1:]):
                    a = find(eidx[(min(T, u), max(T, u))])
                    b = find(eidx[(min(T, u2), max(T, u2))])
                    if a != b:
                        parent[a] = b
        classes = defaultdict(list)
        for i in range(len(edges)):
            classes[find(i)].append(i)
        # bits touched by each arrow (odd multiplicity)
        abits = defaultdict(set)
        for j, arr in enumerate(self.bitarrows):
            for a in arr:
                if j in abits[a]:
                    abits[a].discard(j)
                else:
                    abits[a].add(j)

        def toint(s):
            if not s:
                return 0
            ba = bytearray((self.nb + 8) // 8)
            for j in s:
                ba[j >> 3] |= 1 << (j & 7)
            return int.from_bytes(bytes(ba), "little")
        gens = []
        for (a, b) in edges:
            s = abits[self.aidx[(a, b)]] ^ abits[self.aidx[(b, a)]]
            gens.append(("edge", (a, b), toint(s)))
        for r, cl in classes.items():
            s = set()
            for i in cl:
                a, b = edges[i]
                s ^= abits[self.aidx[(a, b)]]
            gens.append(("class", len(cl), toint(s)))
        return gens, len(edges), len(classes)


class Pair:
    __slots__ = ("T", "W", "paths", "adj", "needs", "c3", "r0", "idx", "rows", "tags", "ent", "inv", "missing")


# ================================================================================================= enumeration
def admissible_interval(p, X01, lo, stats):
    """rank of p's rows (bits X01) in [lo, p.r0]?  Modular ranks are lower bounds of the rational rank: rank_p > r0 =>
    inadmissible (certain); rank_p in [lo, r0] => counted admissible (an error could only enlarge the admissible set,
    which weakens, never falsifies, the equations derived); rank_p < lo modulo both primes => decided exactly over Q."""
    r, c = len(p.rows), p.paths
    B = X01.shape[0]
    if r == 0:
        return np.array([lo <= 0] * B, dtype=bool)
    M0 = np.zeros((r, c), dtype=np.int64)
    M02 = np.zeros((r, c), dtype=np.int64)
    for i, row in enumerate(p.rows):
        for j, v in row.items():
            M0[i, j] = RG.fmod(v)
            M02[i, j] = RG.fmod(v, RG.P2)
    res = np.zeros(B, dtype=bool)
    CH = max(1, 2000000 // max(1, r * c))
    for s0 in range(0, B, CH):
        Xb = X01[s0:s0 + CH]
        Bb = Xb.shape[0]
        sign = np.ones((Bb, r, c), dtype=np.int64)
        for t, j in enumerate(p.inv):
            neg = Xb[:, t].astype(bool)
            for (i, k) in p.ent[j]:
                sign[neg, i, k] = -1
        rk = RG.batch_rank((M0[None, :, :] * sign) % RG.P)
        ok = (rk >= lo) & (rk <= p.r0)
        low = np.nonzero(rk < lo)[0]
        if len(low):
            rk2 = RG.batch_rank((M02[None, :, :] * sign[low]) % RG.P2, RG.P2)
            for t, i in enumerate(low):
                if lo <= rk2[t] <= p.r0:
                    ok[i] = True
                elif rk2[t] < lo:
                    stats["interval: exact recheck"] += 1
                    q = RG.exact_qrank(p, Xb[i])
                    ok[i] = (lo <= q <= p.r0)
        res[s0:s0 + Bb] = ok
    return res


def enumerate_pair(p, Gp, y0, Pbasis, cap, stats, lo=None):
    """admissible assignments of p's bits inside the affine space y0 + span(Gp + Pbasis) (ints over positions of p.inv),
    computed EXACTLY by enumerating y0 + C for a complement C of Gp (the admissible set is invariant under Gp).
    Returns ('big', e) | ('empty', None) | ('ok', (equations [(h, rhs)], affine_flag, n_adm, e))."""
    n = len(p.inv)
    piv = {}
    for g in Gp:
        v = g
        while v:
            h = v.bit_length() - 1
            if h in piv:
                v ^= piv[h]
            else:
                piv[h] = v
                break
    comp = []
    for b in Pbasis:
        v = b
        while v:
            h = v.bit_length() - 1
            if h in piv:
                v ^= piv[h]
            else:
                piv[h] = v
                comp.append(b)
                break
    e = len(comp)
    if e > cap:
        return "big", e
    if e:
        B01 = RG.ints_to01(comp, n).astype(np.int64)
        m = np.arange(2 ** e, dtype=np.int64)
        coeffs = ((m[:, None] >> np.arange(e)[None, :]) & 1)
        X = (coeffs @ B01) % 2
    else:
        X = np.zeros((1, n), dtype=np.int64)
    y0v = np.array([(y0 >> t) & 1 for t in range(n)], dtype=np.int64)
    X = ((X + y0v[None, :]) % 2).astype(np.int8)
    ok = RG.admissible_batch(p, X, False, stats) if lo is None else admissible_interval(p, X, lo, stats)
    adm = [int("".join(str(int(b)) for b in row[::-1]), 2) if n else 0 for row in X[ok]]
    if not adm:
        return "empty", None
    a0 = adm[0]
    diffs = RG.span_basis([a ^ a0 for a in adm])
    affine = (len(adm) == 2 ** len(diffs))
    L = RG.span_basis(list(Gp) + diffs)
    eqs = [(h, RG.parity(h & a0)) for h in RG.annihilator(L, n)] if len(L) < n else []
    return "ok", (eqs, affine, len(adm), e)


# ================================================================================================= GF(2) affine solver
class Solver:
    DENSE_LIMIT = 2.4e10      # bits; above it the core is eliminated in batches in one re-used matrix
    COMPRESS = False          # above DENSE_LIMIT: random compression instead of batches (sound, maybe incomplete)
    COMPRESS_REP = 3
    COMPRESS_EXTRA = 4000
    compressed_calls = 0
    """affine GF(2) system on nv variables: union-find with parities (node nv = the constant 0) for equations with at
    most two unknowns after substitution, and a residual list of longer equations (watched by their roots)."""

    def __init__(self, nv):
        self.nv = nv
        self.Z = nv
        self.parent = list(range(nv + 1))
        self.par = [0] * (nv + 1)
        self.size = [1] * (nv + 1)
        self.res = {}                # id -> (frozenset roots, rhs)
        self.watch = defaultdict(set)
        self.nid = 0
        self.queue = []
        self.inconsistent = 0
        self.neq = 0

    def find(self, x):
        p = 0
        path = []
        while self.parent[x] != x:
            path.append(x)
            p ^= self.par[x]
            x = self.parent[x]
        # compress
        acc = p
        for y in path:
            q = self.par[y]
            self.parent[y] = x
            self.par[y] = acc
            acc ^= q
        return x, p

    def _union(self, a, b, c):
        ra, pa = self.find(a)
        rb, pb = self.find(b)
        if ra == rb:
            if pa ^ pb != c:
                self.inconsistent += 1
            return
        if ra == self.Z or (rb != self.Z and self.size[ra] > self.size[rb]):
            ra, rb = rb, ra
            pa, pb = pb, pa
        self.parent[ra] = rb
        self.par[ra] = pa ^ pb ^ c
        self.size[rb] += self.size[ra]
        if ra in self.watch:
            for i in self.watch.pop(ra):
                self.queue.append(i)

    def add(self, vars_, rhs):
        """x_{v1} + ... + x_{vk} = rhs"""
        self.neq += 1
        self._add(vars_, rhs)
        self._drain()

    def _norm(self, vars_, rhs):
        S = set()
        acc = rhs
        for v in vars_:
            r, p = self.find(v)
            acc ^= p
            if r != self.Z:
                if r in S:
                    S.discard(r)
                else:
                    S.add(r)
        return S, acc

    def _add(self, vars_, rhs):
        S, acc = self._norm(vars_, rhs)
        if not S:
            if acc:
                self.inconsistent += 1
            return
        if len(S) == 1:
            (r,) = S
            self._union(r, self.Z, acc)
        elif len(S) == 2:
            a, b = S
            self._union(a, b, acc)
        else:
            i = self.nid
            self.nid += 1
            self.res[i] = (frozenset(S), acc)
            for r in S:
                self.watch[r].add(i)

    def _drain(self):
        while self.queue:
            i = self.queue.pop()
            if i not in self.res:
                continue
            S, acc = self.res.pop(i)
            for r in S:
                if r in self.watch:
                    self.watch[r].discard(i)
            self._add(S, acc)

    def pinned(self, v):
        r, p = self.find(v)
        return (p if r == self.Z else None)

    def eliminate_residual(self, batch=30000):
        """Exact analysis of the residual equations (over their roots): which roots are PINNED (constant on the solution
        set), fed back into the union-find (whose watch lists re-normalise the residual, so consequences cascade);
        repeated until stable.  Returns the rank of the residual system (also self.last_rank).
        Method: (1) PEELING -- an equation containing a root that occurs in no other remaining equation is set aside
        (removal order recorded); (2) the remaining 2-core is put in reduced row echelon form (M4RI / PLE through sage when
        importable, python bitsets otherwise); (3) every residual root is written as an affine function of the FREE
        variables (free columns of the core, and roots occurring only in set-aside equations without being their peeled
        root): core pivots from their RREF rows, peeled roots by back-substitution in reverse removal order.  A root is
        pinned iff its function is constant.  This is exact: every assignment of the free variables extends uniquely to a
        solution of the residual system.  rank = rank(core) + #peeled."""
        while True:
            # drop duplicate residual equations (same roots, same right-hand side)
            seen = set()
            for i, (S, acc) in list(self.res.items()):
                k = (S, acc)
                if k in seen:
                    del self.res[i]
                    for r in S:
                        self.watch[r].discard(i)
                else:
                    seen.add(k)
            del seen
            items = list(self.res.items())
            if not items:
                self.last_rank = 0
                return 0
            # structured elimination: peeling (a root in one equation only: set that equation aside) and merging (a
            # root in exactly two equations e1, e2 with |e1| + |e2| - 2 <= MAXW: replace e2 by e1 + e2, after which the
            # root occurs only in e1, which is peeled).  Row space preserved; rank = rank(core) + #peeled.
            MAXW = 40
            eqs = {i: (set(S), acc) for i, (S, acc) in items}
            col = defaultdict(set)
            for i, (S, acc) in eqs.items():
                for r in S:
                    col[r].add(i)
            allroots = set(col)
            peel = []
            q1 = [r for r, v in col.items() if len(v) == 1]
            q2 = [r for r, v in col.items() if len(v) == 2]
            ninc0 = 0
            while q1 or q2:
                if q1:
                    r = q1.pop()
                    if len(col[r]) != 1:
                        continue
                    (i,) = col[r]
                    S, acc = eqs.pop(i)
                    peel.append((r, (frozenset(S), acc)))
                    for s2 in S:
                        col[s2].discard(i)
                        n2 = len(col[s2])
                        if n2 == 1:
                            q1.append(s2)
                        elif n2 == 2:
                            q2.append(s2)
                    continue
                r = q2.pop()
                if len(col[r]) != 2:
                    continue
                i1, i2 = sorted(col[r], key=lambda i: len(eqs[i][0]))
                S1, a1 = eqs[i1]
                S2, a2 = eqs[i2]
                if len(S1) + len(S2) - 2 > MAXW:
                    continue
                Sn = S1 ^ S2
                an = a1 ^ a2
                for s2 in S2 - Sn:
                    col[s2].discard(i2)
                for s2 in Sn - S2:
                    col[s2].add(i2)
                if not Sn:
                    del eqs[i2]
                    if an:
                        ninc0 += 1
                else:
                    eqs[i2] = (Sn, an)
                for s2 in S1 | S2:
                    n2 = len(col[s2])
                    if n2 == 1:
                        q1.append(s2)
                    elif n2 == 2:
                        q2.append(s2)
            self.inconsistent += ninc0
            core = list(eqs.values())
            croots = sorted(set(r for S, _ in core for r in S))
            ridx = {r: k for k, r in enumerate(croots)}
            peelroots = set(r for r, _ in peel)
            extra = sorted(allroots - set(croots) - peelroots)
            rank_core, ninc, pinned_vals = self._param(
                [([ridx[r] for r in S], acc) for S, acc in core], len(croots), croots, extra, peel, batch)
            col = allroots
            self.inconsistent += ninc
            self.last_rank = rank_core + len(peel)
            self.last_core = (len(core), len(croots), len(peel), len(extra))
            nroots_before = len(set(self.find(v)[0] for v in col) - {self.Z})
            new = [(r, c) for r, c in pinned_vals if self.find(r)[0] != self.Z]
            if not new:
                return self.last_rank
            for r, c in new:
                self._add([r], c)
            self._drain()
            if len(set(self.find(v)[0] for v in col) - {self.Z}) == nroots_before:
                return self.last_rank

    @staticmethod
    def _param(core, nc, croots, extra, peel, batch):
        """core: list of (column indices over croots, rhs); peel: [(root, (rootset, rhs))] in removal order.
        Returns (rank of the core, 1 if the core is inconsistent else 0, [(root, value) for every pinned root])."""
        try:
            from sage.all import matrix, GF
        except Exception:
            matrix = None
        if matrix is None or not core:
            piv = {}
            bad = 0
            for cols, rhs in core:
                row = rhs << nc
                for c in cols:
                    row ^= 1 << c
                for b in sorted(piv, reverse=True):
                    if (row >> b) & 1:
                        row ^= piv[b]
                m = row & ((1 << nc) - 1)
                if not m:
                    if row:
                        bad = 1
                    continue
                h = m.bit_length() - 1
                for k in list(piv):
                    if (piv[k] >> h) & 1:
                        piv[k] ^= row
                piv[h] = row
            fc = [c for c in range(nc) if c not in piv]
            fidx = {c: t for t, c in enumerate(fc)}
            expr = {}
            for c in fc:
                expr[croots[c]] = (1 << fidx[c], 0)
            for h, row in piv.items():
                lin = 0
                for c in fc:
                    if (row >> c) & 1:
                        lin |= 1 << fidx[c]
                expr[croots[h]] = (lin, (row >> nc) & 1)
            nf = len(fc)
            for r in extra:
                expr[r] = (1 << nf, 0)
                nf += 1
            for r, (S, acc) in reversed(peel):
                lin, cst = 0, acc
                for s2 in S:
                    if s2 != r:
                        a, b = expr[s2]
                        lin ^= a
                        cst ^= b
                expr[r] = (lin, cst)
            return len(piv), bad, [(r, c) for r, (lin, c) in expr.items() if lin == 0]
        F2 = GF(2)
        if len(core) * (nc + 1) <= Solver.DENSE_LIMIT:          # one PLE on the whole core (<= 3 GB)
            cur = matrix(F2, len(core), nc + 1, sparse=False)
            for i, (cols, rhs) in enumerate(core):
                for c in cols:
                    cur[i, c] = 1
                if rhs:
                    cur[i, nc] = 1
            cur.echelonize(algorithm="pluq" if cur.nrows() * cur.ncols() > 10 ** 7 else "heuristic")
        elif Solver.COMPRESS:
            # RANDOM COMPRESSION (sound, possibly incomplete): rows = random GF(2) combinations of the equations, each
            # equation entering COMPRESS_REP of nc + COMPRESS_EXTRA compressed rows.  Every compressed row is a valid
            # equation, so every pin derived is valid; the rank can only come out smaller (fewer pins, larger reported
            # freedom), never larger.
            import random as _r
            rng = _r.Random(34 + len(core))
            H = min(len(core), nc + Solver.COMPRESS_EXTRA)
            cur = matrix(F2, H, nc + 1, sparse=False)
            one = F2(1)
            for cols, rhs in core:
                for _k in range(Solver.COMPRESS_REP):
                    i = rng.randrange(H)
                    for c in cols:
                        cur[i, c] += one
                    if rhs:
                        cur[i, nc] += one
            Solver.compressed_calls += 1
            cur.echelonize(algorithm="pluq")
        else:
            # ONE matrix of (nc + 1 + batch) rows, re-used in place: after each echelonize its first rank rows are the
            # RREF basis and the rows below are zero; the next batch is written there (constant memory)
            H = nc + 1 + batch
            cur = matrix(F2, H, nc + 1, sparse=False)
            rk = 0
            for s0 in range(0, len(core), batch):
                ch = core[s0:s0 + batch]
                for i, (cols, rhs) in enumerate(ch):
                    for c in cols:
                        cur[rk + i, c] = 1
                    if rhs:
                        cur[rk + i, nc] = 1
                cur.echelonize(algorithm="pluq")
                rk = len(cur.pivots())
        pv0 = cur.pivots()
        cur = cur.matrix_from_rows(range(len(pv0)))
        pv = list(cur.pivots())
        bad = 1 if (pv and pv[-1] == nc) else 0
        if bad:
            pv = pv[:-1]
        pset = set(pv)
        fc = [c for c in range(nc) if c not in pset]
        nf = len(fc) + len(extra)
        # expression matrix: one row per residual root; columns = the free variables, then the constant (column nf)
        order = [croots[c] for c in pv] + [croots[c] for c in fc] + list(extra) + [r for r, _ in reversed(peel)]
        pos = {r: k for k, r in enumerate(order)}
        E = matrix(F2, len(order), nf + 1, sparse=False)
        if pv:
            sub = cur.matrix_from_rows_and_columns(list(range(len(pv))), fc + [nc])
            if fc:
                E.set_block(0, 0, sub.matrix_from_columns(list(range(len(fc)))))
            for i in range(len(pv)):
                if sub[i, len(fc)]:
                    E[i, nf] = 1
        for t, c in enumerate(fc):
            E[pos[croots[c]], t] = 1
        for t, r in enumerate(extra):
            E[pos[r], len(fc) + t] = 1
        for r, (S, acc) in reversed(peel):
            k = pos[r]
            for s2 in S:
                if s2 != r:
                    E.add_multiple_of_row(k, pos[s2], 1)
            if acc:
                E[k, nf] = E[k, nf] + 1
        out = []
        Zm = E.matrix_from_columns(list(range(nf))) if nf else None
        for k, r in enumerate(order):
            if nf == 0 or Zm.row(k).is_zero():
                out.append((r, int(E[k, nf])))
        return len(pv), bad, out

    def local_pin(self, seeds, maxeq=4000):
        """SOUND but possibly incomplete pinning: the residual equations reachable from the roots of `seeds` (breadth
        first, at most about `maxeq` equations) form a subsystem whose solution set contains the projection of the global
        one; every root pinned in the subsystem (exact analysis as in eliminate_residual) is pinned globally.  Returns the
        number of roots newly pinned (the consequences are fed into the union-find and cascade)."""
        Z = self.Z
        roots = set()
        for v in seeds:
            r, _ = self.find(v)
            if r != Z:
                roots.add(r)
        eq_ids = set()
        frontier = set(roots)
        full = False
        while frontier and not full:
            nf = set()
            # roots occurring in few equations first (they are the most constraining)
            for r in sorted(frontier, key=lambda r: len(self.watch.get(r, ()))):
                for i in self.watch.get(r, ()):
                    if i not in eq_ids and i in self.res:
                        eq_ids.add(i)
                        for r2 in self.res[i][0]:
                            if r2 not in roots:
                                roots.add(r2)
                                nf.add(r2)
                        if len(eq_ids) >= maxeq:
                            full = True
                            break
                if full:
                    break
            frontier = nf
        if not eq_ids:
            return 0
        sub = [self.res[i] for i in eq_ids]
        sroots = sorted(set(r for S, _ in sub for r in S))
        ridx = {r: k for k, r in enumerate(sroots)}
        rank, ninc, pinned_vals = self._param([([ridx[r] for r in S], acc) for S, acc in sub], len(sroots), sroots,
                                              [], [], 30000)
        self.inconsistent += ninc
        n = 0
        for r, c in pinned_vals:
            if self.find(r)[0] != Z:
                self._add([r], c)
                n += 1
        self._drain()
        return n

    def free_dim(self):
        """dimension of the solution set = #roots (other than Z) - rank(residual)"""
        self.eliminate_residual()
        roots = set(self.find(v)[0] for v in range(self.nv))
        roots.discard(self.Z)
        items = list(self.res.values())
        if not items:
            return len(roots)
        rr = sorted(set(r for S, _ in items for r in S))
        ridx = {r: i for i, r in enumerate(rr)}
        return len(roots) - self.last_rank


# ================================================================================================= certificate (R31 §5.3)
def span_rows(vs):
    return rref([dict(v) for v in vs])[1]


def intersect(A, B):
    if not A or not B:
        return []
    vecs = list(A) + [{k: -c for k, c in b.items()} for b in B]
    out = []
    for r in left_kernel(vecs):
        v = defaultdict(Fraction)
        for i, a in r.items():
            if i < len(A):
                for k, c in A[i].items():
                    v[k] += a * c
        v = {k: c for k, c in v.items() if c}
        if v:
            out.append(v)
    return span_rows(out)


def zspace(case, T, p, signs):
    """Z for the unknown type T at the pair p (T = p.T or T = p.W; the other end's D known), with the off-diagonal
    bits of p set to `signs` (dict bit -> 0/1).  Returns (Z basis over N(T), rank of the other rows)."""
    NT = case.N[T]
    rows = []
    for i, row in enumerate(p.rows):
        rows.append(dict(row))
    for j, ents in p.ent.items():
        if signs[j]:
            for (i, k) in ents:
                rows[i][k] = -rows[i][k]
    if T == p.T:
        other = [r for r, tag in zip(rows, p.tags) if tag != ("D", T)]
        E = [{p.idx[(U, T)]: Fraction(1)} for U in NT]
    else:
        other = [r for r, tag in zip(rows, p.tags) if tag != ("D", T)]
        E = [{p.idx[(T, U)]: Fraction(1)} for U in NT]
    ro = qrank(other)
    ker = left_kernel(other + E)
    Z = span_rows([{NT[i - len(other)]: c for i, c in r.items() if i >= len(other)} for r in ker])
    Z = [z for z in Z if z]
    return Z, ro
