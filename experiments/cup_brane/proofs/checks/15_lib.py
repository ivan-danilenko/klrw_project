"""
15 -- a hom-space builder restricted by the DEGREE PRINCIPLE and by the NORMAL FORM N of 10, and an exact
solver for the chain-map (first order) and Massey (higher order) equations of the cup brane, on
tree-formula envelopes (12_lib), by direct products in the klrw algebra.  No klrw hom enumeration.

Conventions: those of 12_lib (products first-then; a component U -> U2 of a map is an element of
e_U A e_U2; vertices = sets U of elements with eps = 1; a first-order gluing component satisfies
d_S G + G d_T = 0; a higher component g_{km} satisfies d_k g + g d_m = - sum_l g_kl g_lm).

Coordinates (10 section 1): (source U, target U2, strand bijection sigma, dot monomial at the source);
the parameter monomial is then FORCED by the degree (10 Prop. 5.3) and must be a polynomial monomial.
Normal form N (10 Def. 5.2, "Xin5"): (1) strand-monotone; (2) inner free linker.

    from importlib import import_module; F = import_module("15_lib")
    pb = F.Problem(ctx, S, T, movers, hshift, offset, sources)      # enumerate M_N
    sol = pb.solve(fixed={coord: value} or rhs=map)                  # mod p, lifted, exact check outside
"""
import os
import sys
import time
import itertools
import importlib
import random
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("12_lib")
U12 = importlib.import_module("12_unique")
log = L.log

PRIME = 2147483629          # a prime < 2^31


# ------------------------------------------------------------------------------------------ degrees
class Grad:
    """integer-vector degree arithmetic for a Ctx (grading group of klrw, all scalings on)"""

    def __init__(self, ctx):
        from sage.all import matrix, QQ
        self.ctx = ctx
        KL = ctx.KLRW
        self.G = KL.grading_group
        D = ctx.D
        self.D = D
        self.names = list(D.variable_names())
        self.pnames = [n for n in self.names if not n.startswith("x_")]
        self.xnames = [n for n in self.names if n.startswith("x_")]
        self.vec = lambda g: tuple(int(a) for a in g._vector_())
        self.pdeg = [self.vec(D.element_degree(D(n), self.G)) for n in self.pnames]
        self.dim = len(self.pdeg[0])
        self.ddeg = {}
        for n in self.xnames:
            c = int(n.split("_")[1])
            self.ddeg[c] = self.vec(D.element_degree(D(n), self.G))
        qi = [i for i in range(self.dim) if all(v[i] == 0 for v in self.pdeg) and all(v[i] == 2 for v in self.ddeg.values())]
        assert len(qi) == 1, qi
        self.qi = qi[0]
        A = matrix(QQ, self.pdeg).transpose()          # dim x nparams
        assert A.rank() == len(self.pnames), "parameter degrees not independent"
        rows = A.pivot_rows()
        self.rows = list(rows)
        inv = A.matrix_from_rows(rows).inverse()
        den = 1
        for x in inv.list():
            den = den * x.denominator() // __import__("math").gcd(den, x.denominator())
        self.den = int(den)
        self.inv = [[int(inv[i, j] * den) for j in range(inv.ncols())] for i in range(inv.nrows())]
        self.mult = Counter()
        for n in self.xnames:
            self.mult[int(n.split("_")[1])] += 1
        self._cross = {}
        self._pmono = {}

    def solve(self, R):
        """exponent tuple e (over pnames) with sum e_i pdeg_i = R, or None"""
        Rs = [R[i] for i in self.rows]
        e = []
        for row in self.inv:
            s = sum(a * b for a, b in zip(row, Rs))
            if s % self.den:
                return None
            e.append(s // self.den)
        for i in range(self.dim):
            if sum(ei * v[i] for ei, v in zip(e, self.pdeg)) != R[i]:
                return None
        return tuple(e)

    def cross(self, ea, eb):
        k = (str(ea), str(eb))
        if k not in self._cross:
            self._cross[k] = self.vec(self.G.crossing_grading(ea, eb))
        return self._cross[k]

    def pmono(self, e):
        if e not in self._pmono:
            m = self.D.one()
            for n, x in zip(self.pnames, e):
                if x:
                    m *= self.D(n) ** x
            self._pmono[e] = m
        return self._pmono[e]


def vadd(a, b):
    return tuple(x + y for x, y in zip(a, b))


def vsub(a, b):
    return tuple(x - y for x, y in zip(a, b))


class VDeg:
    """vertex degrees of an envelope as integer vectors"""

    def __init__(self, env, gr):
        self.d = U12.Degrees(env)
        self.gr = gr
        self.c = {}

    def __call__(self, U):
        if U not in self.c:
            self.c[U] = self.gr.vec(self.d(U))
        return self.c[U]


# ------------------------------------------------------------------------------------------ regions
def region(env, q, U):
    """A = 0, B (BL / BR) = 1, C = 2"""
    if env.side[q] == "L":
        return 1 if q in U else 0
    return 2 if q in U else 1


def colour_perms(P, elems):
    """all colour-preserving bijections of the element set (dict q -> sigma(q))"""
    by = defaultdict(list)
    for q in elems:
        by[P.colour[q]].append(q)
    groups = list(by.values())
    for choice in itertools.product(*[list(itertools.permutations(g)) for g in groups]):
        sig = {}
        for g, im in zip(groups, choice):
            for a, b in zip(g, im):
                sig[a] = b
        yield sig


# ------------------------------------------------------------------------------------------ the space
class Problem:
    """
    The space M_N of homogeneous maps S -> T (envelopes of 12_lib) of the degree `offset` (the degree of
    every component U -> U2 is degT(U2) - degS(U) + offset), homological shift |U2| = |U| + hshift,
    restricted to strand-monotone coordinates satisfying the inner-free-linker condition (Xin5) with the
    given movers, on the given source vertices.
    """

    def __init__(self, ctx, S, T, movers, hshift, offset, sources=None, mono=True, xin5=True, max_dots=4,
                 gr=None, degS=None, degT=None, extra_exclude=None, verbose=True, linker=("in", "src")):
        self.ctx, self.S, self.T = ctx, S, T
        self.P = ctx.P
        self.movers = frozenset(movers)
        self.hshift = hshift
        self.gr = gr or Grad(ctx)
        self.degS = degS or VDeg(S, self.gr)
        self.degT = degT or VDeg(T, self.gr)
        self.offset = tuple(offset)
        self.sources = list(sources) if sources is not None else list(S.vertices())
        self.srcset = frozenset(self.sources)
        self.mono, self.xin5 = mono, xin5
        self.max_dots = max_dots
        self.extra_exclude = extra_exclude
        self.verbose = verbose
        self.elems = list(self.P.elems)
        self.sigmas = list(colour_perms(self.P, self.elems))
        # state entries per label (for crossing degrees)
        lab0 = S.labels(frozenset())
        st0 = S.state(frozenset())
        self.entry = {a: e for a, e in zip(lab0, st0)}
        self.linker = linker
        self.depth = {}
        E = S if linker[1] == "src" else T
        for i, q in enumerate(E.left):
            self.depth[q] = ("L", i + 1)
        for i, q in enumerate(E.right):
            self.depth[q] = ("R", i + 1)
        # sigma-symmetric convention ("sigma" in linker): right stack by the depth in the SOURCE envelope,
        # available = crossing or down (BR) at the source; left stack by the depth in the TARGET envelope,
        # available = crossing or up (BL) at the target
        self.depthS = {q: ("L", i + 1) for i, q in enumerate(S.left)}
        self.depthS.update({q: ("R", i + 1) for i, q in enumerate(S.right)})
        self.depthT = {q: ("L", i + 1) for i, q in enumerate(T.left)}
        self.depthT.update({q: ("R", i + 1) for i, q in enumerate(T.right)})
        self.linkers = {}
        for a in self.elems:
            for b in self.elems:
                if a != b and self.P.colour[a] == self.P.colour[b] and self.P.comparable(a, b):
                    self.linkers[frozenset((a, b))] = self.P.linkers(a, b)
        self.coords = []
        self.stats = Counter()
        t0 = time.time()
        self.enumerate()
        if verbose:
            log("   M_N: %d coordinates on %d sources [%.1fs] %s" % (len(self.coords), len(self.sources),
                                                                    time.time() - t0, dict(self.stats)))

    # -- normal-form predicate (10_nf.props, x_notin5)
    def xin5_violated(self, U, U2, sig):
        S, T = self.S, self.T
        crossing = set(a for a in self.elems if region(S, a, U) != region(T, sig[a], U2))
        pairs = [frozenset((a, sig[a])) for a in self.elems if sig[a] != a and sig[sig[a]] == a]
        pairs = set(pairs)
        exchanged = set(x for pr in pairs for x in pr)
        if "sigma" in self.linker:
            for pr in pairs:
                Lk = self.linkers.get(pr, [])
                for stack in ("L", "R"):
                    dep = self.depthS if stack == "R" else self.depthT
                    Ls = [z for z in Lk if dep[z][0] == stack and z not in self.movers and z not in exchanged]
                    Lc = [z for z in Ls if z in crossing]
                    if stack == "R":
                        Ls = [z for z in Ls if z in Lc or z not in U]
                    else:
                        Ls = [z for z in Ls if z in Lc or z in U2]
                    if Lc and min(Ls, key=lambda z: dep[z][1]) not in Lc:
                        return True
            return False
        for pr in pairs:
            Lk = self.linkers.get(pr, [])
            for stack in ("L", "R"):
                Ls = [z for z in Lk if self.depth[z][0] == stack and z not in self.movers and z not in exchanged]
                Lc = [z for z in Ls if z in crossing]
                if "avail" in self.linker:
                    # only linkers that cross or could cross (down at the source: A / BR)
                    Ls = [z for z in Ls if z in Lc or z not in U]
                if Lc:
                    pick = min if self.linker[0] == "in" else max
                    if pick(Ls, key=lambda z: self.depth[z][1]) not in Lc:
                        return True
        return False

    def enumerate(self):
        S, T, gr = self.S, self.T, self.gr
        elems = self.elems
        for U in self.sources:
            srcL = S.labels(U)
            dU = self.degS(U)
            rS = {a: region(S, a, U) for a in elems}
            need = len(U) + self.hshift
            for sig in self.sigmas:
                inv = {b: a for a, b in sig.items()}
                # allowed membership of each target label z in U2
                fixed_in, fixed_out, free = [], [], []
                ok = True
                for z in elems:
                    lo = rS[inv[z]] if self.mono else 0
                    if T.side[z] == "L":
                        opts = [x for x in (0, 1) if (1 if x else 0) >= lo]
                    else:
                        opts = [x for x in (0, 1) if (2 if x else 1) >= lo]
                    if not opts:
                        ok = False
                        break
                    if opts == [1]:
                        fixed_in.append(z)
                    elif opts == [0]:
                        fixed_out.append(z)
                    else:
                        free.append(z)
                if not ok:
                    continue
                k = need - len(fixed_in)
                if k < 0 or k > len(free):
                    continue
                for add in itertools.combinations(free, k):
                    U2 = frozenset(fixed_in) | frozenset(add)
                    self.stats["candidates"] += 1
                    self._consider(U, U2, sig, srcL, dU)

    def _consider(self, U, U2, sig, srcL, dU):
        S, T, gr = self.S, self.T, self.gr
        tgtL = T.labels(U2)
        tpos = {a: i for i, a in enumerate(tgtL)}
        perm = [tpos[a if a in ("WL", "WR") else sig[a]] for a in srcL]
        bdeg = (0,) * gr.dim
        n = len(perm)
        for i in range(n):
            for j in range(i + 1, n):
                if perm[i] > perm[j]:
                    bdeg = vadd(bdeg, gr.cross(self.entry[srcL[i]], self.entry[srcL[j]]))
        R = vsub(vadd(vsub(self.degT(U2), dU), self.offset), bdeg)
        if R[gr.qi] % 2:
            return
        nd = R[gr.qi] // 2
        if nd < 0:
            return
        if nd > self.max_dots:
            self.stats["too_many_dots"] += 1
            return
        if self.xin5 and self.xin5_violated(U, U2, sig):
            self.stats["xin5_excluded"] += 1
            return
        if self.extra_exclude and self.extra_exclude(U, U2, sig):
            self.stats["extra_excluded"] += 1
            return
        colours = sorted(gr.mult)
        for cm in itertools.combinations_with_replacement(colours, nd):
            Rp = R
            for c in cm:
                Rp = vsub(Rp, gr.ddeg[c])
            e = gr.solve(Rp)
            if e is None or any(x < 0 for x in e):
                continue
            # distribute the dots of each colour over the strands x_{c,1..m_c}
            per = Counter(cm)
            lists = []
            for c, k in sorted(per.items()):
                vs = ["x_%d_%d" % (c, i + 1) for i in range(gr.mult[c])]
                lists.append([tuple(x) for x in itertools.combinations_with_replacement(vs, k)])
            for combo in itertools.product(*lists):
                dots = Counter()
                for tup in combo:
                    for v in tup:
                        dots[v] += 1
                self.coords.append((U, U2, tuple(sorted(sig.items())), tuple(sorted(dots.items())), e))
                self.stats["coords"] += 1

    # -- elements
    def element(self, k, coeff=1):
        U, U2, sig, dots, e = self.coords[k]
        D = self.ctx.D
        b = L.braid(self.S, U, self.T, U2, dict(sig))
        m = self.gr.pmono(e)
        for v, x in dots:
            m = m * D(v) ** x
        return self.ctx.KLRW.term(b, D(coeff) * m)

    def index_of(self, U, U2, sig=None, dots=()):
        sig = tuple(sorted((sig or {q: q for q in self.elems}).items()))
        for k, c in enumerate(self.coords):
            if c[0] == U and c[1] == U2 and c[2] == sig and c[3] == tuple(dots):
                return k
        return None

    # -- the linear system
    def assemble(self, dS_in=None):
        """
        columns = coordinates; rows = coordinates of d_S X + X d_T at the sources in self.sources.
        Returns (rows dict key -> row index, list of column dicts {row: int}).
        """
        S, T = self.S, self.T
        t0 = time.time()
        if dS_in is None:
            dS_in = incoming(S, self.srcset)
        self.dS_in = dS_in
        rowid = {}
        cols = []
        for k in range(len(self.coords)):
            U, U2 = self.coords[k][0], self.coords[k][1]
            E = self.element(k)
            col = defaultdict(int)
            for (Up, a) in dS_in.get(U, ()):
                add_products(col, rowid, (Up, U2), a * E)
            for w, b in T.d(U2).items():
                add_products(col, rowid, (U, w), E * b)
            cols.append({r: v for r, v in col.items() if v})
            if self.verbose and k and k % 2000 == 0:
                log("      assembled %d/%d columns, %d rows [%.0fs]" % (k, len(self.coords), len(rowid), time.time() - t0))
        self.rowid, self.cols = rowid, cols
        if self.verbose:
            log("   system: %d rows x %d columns [%.1fs]" % (len(rowid), len(cols), time.time() - t0))
        return rowid, cols

    def rhs_vector(self, X):
        """coordinates of a map X (dict U -> {w: element}) on the rows (X restricted to the sources);
        rows not yet present are added (they make the system inconsistent unless X has no such row)"""
        out = defaultdict(int)
        for U in self.sources:
            for w, x in X.get(U, {}).items():
                add_products(out, self.rowid, (U, w), x)
        return dict(out)


def add_products(col, rowid, comp, x):
    for b, cf in x:
        w = tuple(b.word())
        for e, c in cf.iterator_exp_coeff():
            key = (comp[0], comp[1], w, tuple(e))
            r = rowid.get(key)
            if r is None:
                r = rowid[key] = len(rowid)
            col[r] += int(c) if c.denominator() == 1 else c


def incoming(env, sources=None):
    """U -> list of (U', d(U' -> U)) for U' in sources"""
    out = defaultdict(list)
    for Up in (sources if sources is not None else env.vertices()):
        for U, a in env.d(Up).items():
            out[U].append((Up, a))
    return out


def down_closure(env, tops):
    """the set of vertices reachable from `tops` by the differential of env (a piece closed under d)"""
    seen = set(tops)
    todo = list(tops)
    while todo:
        U = todo.pop()
        for w in env.d(U):
            if w not in seen:
                seen.add(w)
                todo.append(w)
    return seen


# ------------------------------------------------------------------------------------------ sparse solver mod p
def solve_mod_p(ncols, cols, fixed=None, rhs=None, p=PRIME, verbose=True, want_kernel=0):
    """
    Solve sum_k x_k cols[k] = rhs (dict row -> value; default 0) with x_k = fixed[k] for k in fixed,
    over GF(p).  Returns (solution list mod p or None if inconsistent, kernel dimension of the
    homogeneous system on the free unknowns).  Gaussian elimination on sparse rows (dict), with
    singleton propagation first.
    """
    fixed = dict(fixed or {})
    rhs = dict(rhs or {})
    t0 = time.time()
    # rows: row -> {col: val}
    rows = defaultdict(dict)
    b = defaultdict(int)
    for r, v in rhs.items():
        b[r] = (b[r] + v) % p
    for k in range(ncols):
        for r, v in cols[k].items():
            v = int(v) % p
            if not v:
                continue
            if k in fixed:
                b[r] = (b[r] - v * fixed[k]) % p
            else:
                rows[r][k] = v
    free_cols = [k for k in range(ncols) if k not in fixed]
    # rows with no unknown must have b = 0
    for r in list(b):
        if b[r] and r not in rows:
            if verbose:
                log("   inconsistent: a row without unknowns has nonzero rhs")
            return None, None
    allrows = [(dict(rows[r]), b.get(r, 0) % p) for r in rows]
    pivots = {}          # col -> (row dict normalised with pivot 1, rhs)
    order = []
    # elimination: process rows by increasing length (greedy Markowitz-like)
    allrows.sort(key=lambda x: len(x[0]))
    import heapq
    heap = [(len(rw), i) for i, (rw, _) in enumerate(allrows)]
    heapq.heapify(heap)
    store = {i: allrows[i] for i in range(len(allrows))}
    nproc = 0
    while heap:
        _, i = heapq.heappop(heap)
        rw, bv = store.pop(i)
        # reduce by existing pivots
        changed = True
        while True:
            hit = [c for c in rw if c in pivots]
            if not hit:
                break
            for c in hit:
                if c not in rw:
                    continue
                f = rw[c]
                prow, pb = pivots[c]
                for c2, v2 in prow.items():
                    nv = (rw.get(c2, 0) - f * v2) % p
                    if nv:
                        rw[c2] = nv
                    else:
                        rw.pop(c2, None)
                bv = (bv - f * pb) % p
        if not rw:
            if bv:
                if verbose:
                    log("   inconsistent system (mod p) [%.1fs]" % (time.time() - t0))
                return None, None
            continue
        c0 = min(rw, key=lambda c: (col_len(cols, c), c))
        inv = pow(rw[c0], p - 2, p)
        rw = {c: (v * inv) % p for c, v in rw.items()}
        bv = (bv * inv) % p
        pivots[c0] = (rw, bv)
        order.append(c0)
        nproc += 1
        if verbose and nproc % 2000 == 0:
            log("      %d pivots [%.0fs]" % (nproc, time.time() - t0))
    # back substitution: free unknowns (non-pivot) = 0
    x = {k: fixed[k] % p for k in fixed}
    for c in reversed(order):
        rw, bv = pivots[c]
        s = bv
        for c2, v2 in rw.items():
            if c2 != c:
                s = (s - v2 * x.get(c2, 0)) % p
        x[c] = s
    kernel = len(free_cols) - len(pivots)
    if verbose:
        log("   solved mod p: %d unknowns, %d pivots, kernel %d [%.1fs]" % (len(free_cols), len(pivots), kernel, time.time() - t0))
    if want_kernel and kernel:
        basis = []
        nonpiv = [c for c in free_cols if c not in pivots]
        for f in nonpiv[:want_kernel]:
            y = {f: 1}
            for c in reversed(order):
                rw, _ = pivots[c]
                s = 0
                for c2, v2 in rw.items():
                    if c2 != c:
                        s = (s - v2 * y.get(c2, 0)) % p
                y[c] = s
            basis.append([y.get(k, 0) for k in range(ncols)])
        solve_mod_p.kernel_basis = basis
    return [x.get(k, 0) for k in range(ncols)], kernel


def col_len(cols, c):
    return len(cols[c])


def lift(v, p=PRIME):
    """integer (or small rational) lift of v mod p"""
    from sage.all import QQ, Integer
    v = int(v) % p
    if v <= p // 2 and v < 10 ** 6:
        return QQ(v)
    if p - v < 10 ** 6:
        return QQ(v - p)
    from sage.arith.misc import rational_reconstruction
    return QQ(rational_reconstruction(Integer(v), Integer(p)))


def to_map(pb, x):
    """the map (dict U -> {U2: element}) with coordinates x (rationals)"""
    M = defaultdict(dict)
    for k, v in enumerate(x):
        if not v:
            continue
        U, U2 = pb.coords[k][0], pb.coords[k][1]
        el = pb.element(k, v)
        M[U][U2] = M[U][U2] + el if U2 in M[U] else el
    return {U: {w: y for w, y in row.items() if not y.is_zero()} for U, row in M.items()}


def map_coords(G, sources):
    """(U, U2, braid word, exponent tuple) -> coefficient"""
    out = {}
    for U in sources:
        for U2, x in G(U).items():
            for b, cf in x:
                for e, c in cf.iterator_exp_coeff():
                    out[(U, U2, tuple(b.word()), tuple(e))] = c
    return out


# ------------------------------------------------------------------------------------------ annotation
def term_record(ctx, S, T, U, U2, b, cf_exp, coeff, movers, extra=None):
    """machine-readable annotation of one term (braid b from U to U2, monomial exponents over D's
    variables, rational coefficient)"""
    P = ctx.P
    names = ctx.D.variable_names()
    sig = L.term_sigma(S, U, T, U2, b)
    params = {n: int(e) for n, e in zip(names, cf_exp) if e and not n.startswith("x_")}
    dots = {n: int(e) for n, e in zip(names, cf_exp) if e and n.startswith("x_")}
    # dot -> element strand at the source
    lab = [a for a in S.labels(U)]
    dot_on = {}
    for n, e in dots.items():
        _, c, k = n.split("_")
        c, k = int(c), int(k)
        strands = [a for a in lab if a not in ("WL", "WR") and P.colour[a] == c]
        dot_on[strands[k - 1]] = e
    stS, stT = S.st(U), T.st(U2)
    cycles = []
    seen = set()
    for a in P.elems:
        if a in seen or sig[a] == a:
            continue
        cyc = [a]
        seen.add(a)
        z = sig[a]
        while z != a:
            cyc.append(z)
            seen.add(z)
            z = sig[z]
        cycles.append(cyc)
    crossing = {a: "%s>%s" % (reg_name(S, a, U), reg_name(T, sig[a], U2)) for a in P.elems
                if region(S, a, U) != region(T, sig[a], U2)}
    ss = L.strand_sign(S, U, T, U2, sig) if len(U) == len(U2) else 0
    rec = dict(source={q: stS[q] for q in P.elems}, target={q: stT[q] for q in P.elems},
               sigma={a: sig[a] for a in P.elems if sig[a] != a}, word=list(b.word()),
               params=params, dots=dots, dots_on=dot_on, coeff=str(coeff),
               moves=L.describe(S, U, T, U2, sig), exchanged_cycles=cycles, crossing=crossing,
               strand_sign=ss, kappa=(str(coeff * ss) if ss else None), movers=sorted(movers, key=lambda z: int(z[1:])))
    if extra:
        rec.update(extra)
    return rec


def reg_name(env, q, U):
    return {0: "A", 1: "B", 2: "C"}[region(env, q, U)]


def map_records(ctx, S, T, G, sources, movers):
    out = []
    for U in sources:
        for U2, x in sorted(G(U).items(), key=lambda kv: sorted(kv[0])):
            for b, cf in x:
                for e, c in cf.iterator_exp_coeff():
                    out.append(term_record(ctx, S, T, U, U2, b, e, c, movers))
    return out


def env_info(env):
    return dict(left=list(env.left), right=list(env.right))
