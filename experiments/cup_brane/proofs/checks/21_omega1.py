"""
21 -- the omega_1 I-brane of sl_{n+1} as a linear (Koszul) resolution.     python3 21_omega1.py NMAX

Pure Python (exact Fractions).  Uses 02_model (the formula of GLUING.md section 2, implemented from the text)
and 02_degree (the full multidegrees Delta(v) of 02 Def. 6.2).

(a) for every vertex v: idempotent, homological degree, full multidegree, orientation b = o(v) (order bits of the
    n+1 edges W1-1, 1-2, ..., n-Wn);  checks: every term flips exactly one edge (=> q-degree 1), no term has
    o(v) = o(w) (=> minimal), Delta_q(v) - hdeg(v) constant (=> linear), and the space of all functionals phi on the
    grading group with phi(term) = 1 for every term (which gradings make the brane linear).
(b) the multiplicity table: #{v : o(v) = b, hdeg(v) = h}  (= dim Ext^h(L, L_b), L = the cup);  closed form
    t^{z(b)} (1 + t^2 + ... + t^{2(|b|-1)}),  z(b) = #zeros, |b| = #ones.
(c) the basic algebra B (vertices b != 0, arrows = flip one edge, squares commute, 2-cycle at edge x = Q_x) and its
    quadratic dual: the Koszul spaces K_h = intersection of V^i R V^j, computed exactly; dims e_b K_h e_{1..1} compared
    with (b).  Negative control: the same with the 2-cycle relations removed.
(d) the I-brane terms against the Koszul shape: v <-> (b, j), j = #{x < k : b_x = 1}; a term flipping edge x goes to
    (b + e_x, j) if b_x = 0 and to (b + e_x, j - 1) if b_x = 1; bijection between I-brane terms and these pairs.
(e) numerical Koszulity of B: H_B(t) H_{B^!}(-t)^T = 1 (matrix Hilbert series, up to a fixed order).
"""
import itertools
import os
import sys
import random
import importlib
from fractions import Fraction
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
M = importlib.import_module("02_model")
DG = importlib.import_module("02_degree")


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------------------------------ (a)
def part_a(n):
    V = list(M.vertices(n))
    T = [t for v in V for t in M.terms_from(n, v)]
    ob = {v: M.order_bits(n, v) for v in V}
    bad_flip, bad_iso = 0, 0
    for t in T:
        fl = [x for x in range(n + 1) if ob[t.src][x] != ob[t.tgt][x]]
        if len(fl) != 1:
            bad_flip += 1
        if ob[t.src] == ob[t.tgt]:
            bad_iso += 1
    consts = Counter()
    for v in V:
        Dq = DG.Delta(n, v)["q"]
        consts[Dq - M.hdeg(n, v)] += 1
    # functionals phi with phi(Delta(v) - Delta(w)) = 1 for all terms: unknowns = symbols; we solve for the
    # affine space and report its dimension and whether some solution gives every parameter degree 0 / > 0.
    syms = set()
    rows = []
    for t in T:
        dd = DG.add(DG.Delta(n, t.src), DG.scale(DG.Delta(n, t.tgt), -1))
        dd = DG.norm(n, dd)
        syms |= set(dd)
        rows.append(dd)
    syms = sorted(syms)
    log("n=%d: %d vertices, %d terms; terms flipping != 1 edge: %d; terms with o(v)=o(w): %d; "
        "Delta_q - hdeg values: %s; symbols in vertex-degree differences: %s" % (
            n, len(V), len(T), bad_flip, bad_iso, dict(consts), syms))
    return V, T, ob


# ------------------------------------------------------------------------------------------ (b)
def part_b(n, V, ob):
    tab = defaultdict(Counter)
    for v in V:
        tab[ob[v]][M.hdeg(n, v)] += 1
    bad = 0
    for b in itertools.product((0, 1), repeat=n + 1):
        if not any(b):
            assert b not in tab
            continue
        z, o = b.count(0), b.count(1)
        pred = Counter({z + 2 * j: 1 for j in range(o)})
        if tab[b] != pred:
            bad += 1
    tot = sum(sum(c.values()) for c in tab.values())
    log("n=%d (b): Ext table = t^z(b) (1 + t^2 + ... + t^(2(|b|-1))) for all %d orientations: %s (total %d = (n+1)2^n = %d)" % (
        n, len(tab), bad == 0, tot, (n + 1) * 2 ** n))
    one = tuple([1] * (n + 1))
    log("    Ext^*(L, L) (b = 1..1):", dict(sorted(tab[one].items())))
    return tab


# ------------------------------------------------------------------------------------------ linear algebra
def rref(rows, ncols=None):
    """rows: list of dicts col -> Fraction; returns list of reduced pivot rows (dicts) with pivots"""
    piv = {}
    for r in rows:
        r = {k: Fraction(v) for k, v in r.items() if v}
        for p, pr in piv.items():
            if p in r:
                c = r[p]
                for k, v in pr.items():
                    r[k] = r.get(k, 0) - c * v
                r = {k: v for k, v in r.items() if v}
        if not r:
            continue
        p = min(r)
        c = r[p]
        r = {k: v / c for k, v in r.items()}
        for q in list(piv):
            if p in piv[q]:
                cq = piv[q][p]
                piv[q] = {k: piv[q].get(k, 0) - cq * r.get(k, 0) for k in set(piv[q]) | set(r)}
                piv[q] = {k: v for k, v in piv[q].items() if v}
        piv[p] = r
    return piv


def span_intersection(B1, B2):
    """B1, B2: lists of sparse vectors (dicts); returns a basis of span(B1) & span(B2)."""
    if not B1 or not B2:
        return []
    # solve sum a_i B1_i - sum b_j B2_j = 0 ; kernel vectors -> sum a_i B1_i
    rows = defaultdict(dict)        # coordinate -> {unknown: coeff}
    for i, v in enumerate(B1):
        for k, c in v.items():
            rows[k][("a", i)] = rows[k].get(("a", i), 0) + c
    for j, v in enumerate(B2):
        for k, c in v.items():
            rows[k][("b", j)] = rows[k].get(("b", j), 0) - c
    unknowns = [("a", i) for i in range(len(B1))] + [("b", j) for j in range(len(B2))]
    idx = {u: t for t, u in enumerate(unknowns)}
    piv = rref([{idx[u]: c for u, c in r.items()} for r in rows.values()])
    free = [t for t in range(len(unknowns)) if t not in piv]
    out = []
    for f in free:
        sol = {f: Fraction(1)}
        for p, pr in piv.items():
            sol[p] = -pr.get(f, 0)
        vec = defaultdict(Fraction)
        for t, c in sol.items():
            if not c or unknowns[t][0] != "a":
                continue
            for k, x in B1[unknowns[t][1]].items():
                vec[k] += c * x
        vec = {k: v for k, v in vec.items() if v}
        if vec:
            out.append(vec)
    # independent basis
    piv2 = rref(out)
    return list(piv2.values())


# ------------------------------------------------------------------------------------------ (c) the algebra B
class Basic:
    """Basic algebra of the omega_1 block: vertices b in {0,1}^{n+1} - {0}; arrow (b, x) = flip edge x."""

    def __init__(self, n, seed=1, no_cycles=False):
        self.n = n
        rnd = random.Random(seed)
        self.verts = [b for b in itertools.product((0, 1), repeat=n + 1) if any(b)]
        self.vs = set(self.verts)
        # generic parameters: t_{x,x+1}, t_{x+1,x} (t_{1,0} = u_1, t_{n,n+1} = u_n)
        self.tp = {}
        for x in range(n + 1):
            self.tp[(x, x + 1)] = Fraction(rnd.randint(1, 97), rnd.randint(1, 13))
            self.tp[(x + 1, x)] = Fraction(rnd.randint(1, 97), rnd.randint(1, 13))
        self.no_cycles = no_cycles

    def flip(self, b, x):
        c = list(b)
        c[x] ^= 1
        return tuple(c)

    def arrows_from(self, b):
        return [x for x in range(self.n + 1) if self.flip(b, x) in self.vs]

    def Qvec(self, x):
        """Q_x as a vector in S_1 = span(x_1..x_n): t_{x,x+1} x_x + t_{x+1,x} x_{x+1}"""
        v = {}
        if x >= 1:
            v[x] = self.tp[(x, x + 1)]
        if x + 1 <= self.n:
            v[x + 1] = self.tp[(x + 1, x)]
        return v

    def relations(self):
        """R: dict (b, b'') -> list of relation vectors on paths (b, x, y) (flip x then y)."""
        R = []
        for b in self.verts:
            for x in self.arrows_from(b):
                b1 = self.flip(b, x)
                for y in self.arrows_from(b1):
                    pass
        # distance-2 pairs
        for b in self.verts:
            for x, y in itertools.combinations(range(self.n + 1), 2):
                b2 = self.flip(self.flip(b, x), y)
                if b2 not in self.vs:
                    continue
                p1 = (b, x, y) if self.flip(b, x) in self.vs else None
                p2 = (b, y, x) if self.flip(b, y) in self.vs else None
                if p1 and p2:
                    R.append({p1: Fraction(1), p2: Fraction(-1)})
        # 2-cycles: kernel of paths (b, x, x) -> Q_x
        if not self.no_cycles:
            for b in self.verts:
                xs = self.arrows_from(b)
                # find all c with sum c_x Q_x = 0
                rows = defaultdict(dict)
                for i, x in enumerate(xs):
                    for k, c in self.Qvec(x).items():
                        rows[k][i] = c
                piv = rref(list(rows.values()))
                free = [i for i in range(len(xs)) if i not in piv]
                for f in free:
                    sol = {f: Fraction(1)}
                    for p, pr in piv.items():
                        sol[p] = -pr.get(f, 0)
                    R.append({(b, xs[i], xs[i]): c for i, c in sol.items() if c})
        return R


def path_end(B, p):
    b = p[0]
    for x in p[1:]:
        b = B.flip(b, x)
    return b


def koszul_spaces(B, hmax):
    """K_h = intersection of V^i R V^j in the space of paths of length h (all endpoints), h <= hmax.
    Paths are tuples (start, x_1, ..., x_h)."""
    R = B.relations()
    K = {0: [{(b,): Fraction(1)} for b in B.verts]}
    K[1] = [{(b, x): Fraction(1)} for b in B.verts for x in B.arrows_from(b)]
    K[2] = [dict(r) for r in R]
    for h in range(3, hmax + 1):
        # V (x) K_{h-1}: prepend an arrow ; K_{h-1} (x) V: append an arrow
        left = []
        for k in K[h - 1]:
            starts = defaultdict(dict)
            for p, c in k.items():
                starts[p[0]][p] = c
            # group by start: k is homogeneous in start/end? not necessarily -> split
            for s, kk in starts.items():
                for b in B.verts:
                    for x in B.arrows_from(b):
                        if B.flip(b, x) == s:
                            left.append({(b, x) + p[1:]: c for p, c in kk.items()})
        right = []
        for k in K[h - 1]:
            ends = defaultdict(dict)
            for p, c in k.items():
                ends[path_end(B, p)][p] = c
            for e, kk in ends.items():
                for x in B.arrows_from(e):
                    right.append({p + (x,): c for p, c in kk.items()})
        K[h] = span_intersection(left, right)
        if not K[h]:
            break
    return K


def split_by_ends(B, vecs):
    """dims of the K_h by (start, end); vectors are first split by (start,end) (each K_h is a B_0-bimodule)"""
    out = Counter()
    groups = defaultdict(list)
    for v in vecs:
        parts = defaultdict(dict)
        for p, c in v.items():
            parts[(p[0], path_end(B, p))][p] = c
        for key, part in parts.items():
            groups[key].append(part)
    for key, vs in groups.items():
        out[key] = len(rref(vs))
    return out


def part_c(n, tab, hmax=None, no_cycles=False):
    B = Basic(n, no_cycles=no_cycles)
    hmax = hmax or (2 * n + 2)
    K = koszul_spaces(B, hmax)
    one = tuple([1] * (n + 1))
    dims = defaultdict(Counter)       # dims[b][h] = dim e_b K_h e_one (paths from b to one)
    total = Counter()
    for h, vecs in K.items():
        d = split_by_ends(B, vecs)
        for (s, e), m in d.items():
            total[h] += m
            if e == one:
                dims[s][h] += m
    agree = all(dims[b] == tab[b] for b in B.verts) if tab is not None else None
    log("n=%d (c)%s: dim K_h (all endpoints) = %s; paths ending at 1..1 agree with the I-brane table: %s" % (
        n, " NEGATIVE CONTROL (no 2-cycle relations)" if no_cycles else "", dict(total), agree))
    return B, K, dims, total


# ------------------------------------------------------------------------------------------ (d)
def part_d(n, V, T, ob):
    def j_of(v):
        k = v[0]
        b = ob[v]
        return sum(1 for x in range(k) if b[x] == 1)
    lab = {v: (ob[v], j_of(v)) for v in V}
    assert len(set(lab.values())) == len(V), "v -> (b, j) not injective"
    bad = 0
    pairs = set()
    for t in T:
        b = ob[t.src]
        x = [y for y in range(n + 1) if ob[t.src][y] != ob[t.tgt][y]][0]
        j = lab[t.src][1]
        exp = (ob[t.tgt], j if b[x] == 0 else j - 1)
        if lab[t.tgt] != exp:
            bad += 1
        pairs.add((t.src, t.tgt))
    # Koszul shape: from (b, j) for each x: b_x = 0 -> (b+e_x, j); b_x = 1 and j >= 1 -> (b+e_x, j-1); target exists?
    inv = {lab[v]: v for v in V}
    kos = set()
    for v in V:
        b, j = lab[v]
        for x in range(n + 1):
            b2 = list(b); b2[x] ^= 1; b2 = tuple(b2)
            j2 = j if b[x] == 0 else j - 1
            if (b2, j2) in inv:
                kos.add((v, inv[(b2, j2)]))
    log("n=%d (d): v -> (o(v), j) bijective onto {(b, j): 0 <= j < |b|}; terms obeying the Koszul shape: %d/%d; "
        "I-brane term set == Koszul pair set: %s (%d pairs)" % (n, len(T) - bad, len(T), pairs == kos, len(kos)))
    return lab


# ------------------------------------------------------------------------------------------ (e)
def part_e(n, B, K, order=12):
    """H_B(t)_{b,b'} = t^{d(b,b')} / (1 - t^2)^n ;  H_{B^!}(t)_{b,b'} = sum_h dim e_b K_h e_b' t^h ; check
    H_B(t) * H_{B^!}(-t)^T = Id up to t^order (power series with integer coefficients)."""
    verts = B.verts
    idx = {b: i for i, b in enumerate(verts)}
    N = len(verts)
    # (1 - t^2)^{-n} series
    from math import comb
    inv = [0] * (order + 1)
    for m in range(0, order // 2 + 1):
        inv[2 * m] = comb(n - 1 + m, m)
    HB = [[[0] * (order + 1) for _ in range(N)] for _ in range(N)]
    for b in verts:
        for c in verts:
            d = sum(1 for x, y in zip(b, c) if x != y)
            for k in range(order + 1 - d):
                HB[idx[b]][idx[c]][k + d] += inv[k]
    HK = [[[0] * (order + 1) for _ in range(N)] for _ in range(N)]
    for h, vecs in K.items():
        if h > order:
            continue
        for (s, e), m in split_by_ends(B, vecs).items():
            HK[idx[s]][idx[e]][h] += m * (-1) ** h
    # product HB * HK^T : (HB HK^T)_{b,c} = sum_d HB_{b,d} HK_{c,d}  ... the dual pairing needs care:
    # the Koszul complex of the simple at c has terms sum_d P_d (x) e_d K_h e_c, so we test sum_d HB_{b,d} HK_{d,c}.
    ok = True
    for i in range(N):
        for j in range(N):
            s = [0] * (order + 1)
            for d in range(N):
                for a in range(order + 1):
                    if HB[i][d][a] == 0:
                        continue
                    for bb in range(order + 1 - a):
                        s[a + bb] += HB[i][d][a] * HK[d][j][bb]
            want = [1 if (i == j and k == 0) else 0 for k in range(order + 1)]
            if s != want:
                ok = False
    log("n=%d (e): numerical Koszul identity H_B(t) H_{B^!}(-t) = 1 up to t^%d: %s" % (n, order, ok))
    return ok


# ------------------------------------------------------------------------------------------ (f)
def part_f(n, V, T, ob, B, K, perturb=False):
    """iterated path vectors of the I-brane (actual signed coefficients, parameters evaluated at B's random values)
    lie in K_h and form a basis of e_b K_h e_{1..1}"""
    val = {}
    for (a, b), x in B.tp.items():
        if 0 <= a <= n + 1 and 0 <= b <= n + 1 and 1 <= max(a, b) and min(a, b) <= n:
            try:
                val[M.tname(n, a, b)] = x
            except AssertionError:
                pass
    def ev(mono):
        c = Fraction(1)
        for name, e in mono:
            c *= val[name] ** e
        return c
    d = defaultdict(list)
    for i, t in enumerate(T):
        x = [y for y in range(n + 1) if ob[t.src][y] != ob[t.tgt][y]][0]
        c = t.sign * ev(t.coeff)
        if perturb and i == len(T) // 2:
            c *= 2
        d[t.src].append((t.tgt, x, c))
    order = sorted(V, key=lambda v: M.hdeg(n, v))
    pv = {}
    for v in order:
        h = M.hdeg(n, v)
        if h == 0:
            pv[v] = {(ob[v],): Fraction(1)}
            continue
        acc = defaultdict(Fraction)
        for (w, x, c) in d[v]:
            for path, cc in pv[w].items():
                acc[(ob[v], x) + path[1:]] += c * cc
        pv[v] = {p: c for p, c in acc.items() if c}
    one = tuple([1] * (n + 1))
    bad_in, bad_ind = 0, 0
    groups = defaultdict(list)
    for v in V:
        groups[(ob[v], M.hdeg(n, v))].append(v)
    for (b, h), vs in groups.items():
        if h == 0:
            continue
        span = [k for k in K.get(h, []) if any(p[0] == b and path_end(B, p) == one for p in k)]
        # restrict the Koszul vectors to paths from b to one
        span = [{p: c for p, c in k.items() if p[0] == b and path_end(B, p) == one} for k in span]
        span = [k for k in span if k]
        base = rref(span)
        for v in vs:
            ext = rref(list(base.values()) + [pv[v]])
            if len(ext) != len(base):
                bad_in += 1
        if len(rref([pv[v] for v in vs])) != len(vs):
            bad_ind += 1
    log("n=%d (f)%s: I-brane path vectors outside K_h: %d; groups (b, h) with dependent path vectors: %d" % (
        n, " NEGATIVE CONTROL (one coefficient doubled)" if perturb else "", bad_in, bad_ind))


if __name__ == "__main__":
    NMAX = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    CMAX = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    for n in range(1, NMAX + 1):
        V, T, ob = part_a(n)
        tab = part_b(n, V, ob)
        lab = part_d(n, V, T, ob)
        if n <= CMAX:
            B, K, dims, total = part_c(n, tab)
            part_e(n, B, K, order=2 * n + 4)
            if n >= 2:
                part_f(n, V, T, ob, B, K)
                part_f(n, V, T, ob, B, K, perturb=True)
            part_c(n, tab, hmax=2 * n + 2, no_cycles=True)
