"""
R23c (referee of 23 round 3) -- independent model of the geometric quiver representation on (+)_T IH^*(K_T) for
sl_4 omega_2 (Gr(2,4)), plain python (fractions), no code of 23_quivrep.py.

Method (different from 23_quivrep.py, which solves the GKM conditions for H_T): restrict to a generic one-parameter
subgroup t_i -> w_i u.  For a smooth projective T-variety Y with isolated fixed points whose cohomology ring is generated
by Chern classes of tautological bundles, H^{2d}_{C^*}(Y) restricted to the fixed points is V_d u^d, where
V_d = span{ monomials of weighted degree <= d in the Chern classes, evaluated at w } subset Q^{Y^T}
(localisation is injective, equivariant formality, Nakayama), so H^{2d}(Y) = V_d / V_{d-1}.  Pull-back = restriction of
tuples; push-forward f_*: (f_* a)_z = sum_{y -> z} a_y e_z / e_y (Atiyah-Bott), e = product of tangent weights at w.
Tangent weights and fixed points of every model variety are written down from its explicit description (see below);
every sub-variety's weights are asserted to be a sub-multiset of the ambient ones.  Betti numbers are checked.

Two small resolutions of the Schubert divisor D_ab = {V : V cap C^{ab} != 0} are available:
  'l' : Dt  = {(l, V) : l subset C^{ab} cap V}          (the one used by 23_quivrep.py)
  'W' : Dt' = {(V, W) : V + C^{ab} subset W, dim W = 3}  (the other one; alpha- and beta-planes exchange roles)
Both give IH(D_ab); a correct geometric model must give the same representation (up to rescaling) with either.

    python3 R23c_gkm.py [--res l|W]        # prints Betti numbers and a sample of maps
"""
import sys
import itertools
from fractions import Fraction as Fr

W_GEN = (0, 7, 25, 64)          # generic one-parameter subgroup (all pair sums distinct)


def wt(i, k):
    """the character t_k - t_i (as a pair, evaluated later)"""
    return (k, i)


def ev(w, W=W_GEN):
    k, i = w
    return Fr(W[k - 1] - W[i - 1])


def lab(V):
    return "".join(str(x) for x in sorted(V))


# ------------------------------------------------------------------ linear algebra over Q
def rref_basis(vecs):
    """row-reduce; returns list of independent rows (echelon) and pivot columns"""
    rows = []
    piv = []
    for v in vecs:
        v = list(v)
        for r, c in zip(rows, piv):
            if v[c] != 0:
                f = v[c] / r[c]
                v = [a - f * b for a, b in zip(v, r)]
        nz = [j for j, a in enumerate(v) if a != 0]
        if nz:
            rows.append(v)
            piv.append(nz[0])
    return rows, piv


def solve_coords(basis, v):
    """coordinates x with sum x_i basis_i = v (basis independent); None if not in span"""
    n = len(basis)
    m = len(v)
    # augmented system: columns = basis vectors
    A = [[basis[j][i] for j in range(n)] + [v[i]] for i in range(m)]
    r = 0
    pivc = []
    for c in range(n):
        pr = next((i for i in range(r, m) if A[i][c] != 0), None)
        if pr is None:
            continue
        A[r], A[pr] = A[pr], A[r]
        inv = 1 / A[r][c]
        A[r] = [a * inv for a in A[r]]
        for i in range(m):
            if i != r and A[i][c] != 0:
                f = A[i][c]
                A[i] = [a - f * b for a, b in zip(A[i], A[r])]
        pivc.append(c)
        r += 1
    for i in range(r, m):
        if A[i][n] != 0:
            return None
    x = [Fr(0)] * n
    for i, c in enumerate(pivc):
        x[c] = A[i][n]
    assert len(pivc) == n, "basis dependent"
    return x


# ------------------------------------------------------------------ varieties
class Var:
    """pts: list of hashable fixed points; tw[q]: list of tangent characters; gens: list of (degree, dict q -> number)"""

    def __init__(self, name, pts, tw, gens):
        self.name, self.pts, self.tw, self.gens = name, list(pts), tw, gens
        self.dim = len(tw[self.pts[0]])
        assert all(len(tw[q]) == self.dim for q in self.pts), name
        self.eul = {q: prodf(ev(x) for x in tw[q]) for q in self.pts}
        assert all(e != 0 for e in self.eul.values()), name
        self._V = {}
        self._build()

    def _build(self):
        mons = []          # (degree, vector)
        # all monomials in the generators of weighted degree <= dim
        def rec(i, deg, vec):
            if i == len(self.gens):
                mons.append((deg, vec))
                return
            dg, g = self.gens[i]
            k = 0
            v = vec
            while deg + k * dg <= self.dim:
                rec(i + 1, deg + k * dg, v)
                k += 1
                v = [a * g[q] for a, q in zip(v, self.pts)]
        rec(0, 0, [Fr(1)] * len(self.pts))
        self.V = []        # V[d] = echelon basis of V_d
        self.reps = []     # reps[d] = list of vectors completing V_{d-1} to V_d
        prev = []
        for d in range(self.dim + 1):
            vecs = prev + [v for (dg, v) in mons if dg <= d]
            ech, _ = rref_basis(vecs)
            new = []
            cur, _ = rref_basis(prev)
            for (dg, v) in mons:
                if dg <= d:
                    t, _ = rref_basis(cur + new + [v])
                    if len(t) > len(cur) + len(new):
                        new.append(v)
            self.V.append(ech)
            self.reps.append(new)
            prev = cur + new
        self.betti = [len(r) for r in self.reps]
        assert sum(self.betti) == len(self.pts), (self.name, self.betti, len(self.pts))
        assert self.betti == self.betti[::-1], (self.name, self.betti)

    def coords(self, d, vec):
        """coordinates in H^{2d} = V_d / V_{d-1} of a vector of V_d (asserted)"""
        if d < 0 or d > self.dim:
            return []
        lower = rref_basis(self.V[d - 1])[0] if d >= 1 else []
        x = solve_coords(self.reps[d] + lower, vec)
        assert x is not None, (self.name, d, "vector not in V_d")
        return x[:len(self.reps[d])]


def prodf(it):
    r = Fr(1)
    for x in it:
        r *= x
    return r


def pull(f, Ysrc, Ytgt, vec):
    """f: dict Ysrc point -> Ytgt point; vec on Ytgt -> vec on Ysrc"""
    idx = {q: i for i, q in enumerate(Ytgt.pts)}
    return [vec[idx[f[q]]] for q in Ysrc.pts]


def push(f, Ysrc, Ytgt, vec):
    idx = {q: i for i, q in enumerate(Ysrc.pts)}
    out = []
    for z in Ytgt.pts:
        s = Fr(0)
        for y in Ysrc.pts:
            if f[y] == z:
                s += vec[idx[y]] * Ytgt.eul[z] / Ysrc.eul[y]
        out.append(s)
    return out


def check_sub(Ysub, Yamb, f):
    """tangent characters of the sub-variety are a sub-multiset of the ambient ones at every point"""
    for q in Ysub.pts:
        amb = list(Yamb.tw[f[q]])
        for x in Ysub.tw[q]:
            assert x in amb, (Ysub.name, Yamb.name, q, x, Yamb.tw[f[q]])
            amb.remove(x)


# ------------------------------------------------------------------ Gr(2,4) and its T-stable subvarieties
PAIRS = [frozenset(c) for c in itertools.combinations(range(1, 5), 2)]


def tw_gr(V, ambient=range(1, 5)):
    return [wt(i, k) for i in sorted(V) for k in ambient if k not in V]


def chern_S(pts, Vof):
    """c_1(S), c_2(S) at the points (Vof(q) = the 2-plane at q)"""
    c1 = {q: sum(Fr(W_GEN[i - 1]) for i in Vof(q)) for q in pts}
    c2 = {q: prodf(Fr(W_GEN[i - 1]) for i in Vof(q)) for q in pts}
    return [(1, c1), (2, c2)]


def build(res="l"):
    comps = {}
    X = Var("Gr(2,4)", [lab(V) for V in PAIRS], {lab(V): tw_gr(V) for V in PAIRS},
            chern_S([lab(V) for V in PAIRS], lambda q: [int(c) for c in q]))
    comps["X"] = dict(var=X, codim=0, fixed=set(X.pts))
    for V in PAIRS:
        comps["p" + lab(V)] = dict(var=Var("p" + lab(V), [lab(V)], {lab(V): []}, []), codim=4, fixed={lab(V)})
    # curves C_{a;bc} = {e_a in V subset C^{abc}}
    for a in range(1, 5):
        for (b, c) in itertools.combinations([x for x in range(1, 5) if x != a], 2):
            pts = [lab({a, b}), lab({a, c})]
            tw = {lab({a, b}): [wt(b, c)], lab({a, c}): [wt(c, b)]}
            comps["C%d_%d%d" % (a, b, c)] = dict(var=Var("C", pts, tw, chern_S(pts, lambda q: [int(x) for x in q])[:1]),
                                                 codim=3, fixed=set(pts))
    # alpha-planes A_a = {e_a in V}
    for a in range(1, 5):
        pts = [lab({a, x}) for x in range(1, 5) if x != a]
        tw = {}
        for x in range(1, 5):
            if x != a:
                tw[lab({a, x})] = [wt(x, k) for k in range(1, 5) if k not in (a, x)]
        comps["A%d" % a] = dict(var=Var("A%d" % a, pts, tw, chern_S(pts, lambda q: [int(x) for x in q])[:1]),
                                codim=2, fixed=set(pts))
    # beta-planes B_abc = Gr(2, C^abc)
    for abc in itertools.combinations(range(1, 5), 3):
        pts = [lab(V) for V in PAIRS if V <= set(abc)]
        tw = {lab(V): tw_gr(V, abc) for V in PAIRS if V <= set(abc)}
        comps["B" + lab(abc)] = dict(var=Var("B" + lab(abc), pts, tw, chern_S(pts, lambda q: [int(x) for x in q])[:1]),
                                     codim=2, fixed=set(pts))
    # Q = {l + l' : l in C^12, l' in C^34}
    pts = ["13", "14", "23", "24"]
    tw = {}
    for q in pts:
        i, k = int(q[0]), int(q[1])
        tw[q] = [wt(i, 3 - i), wt(k, 7 - k)]
    gens = [(1, {q: Fr(W_GEN[int(q[0]) - 1]) for q in pts}), (1, {q: Fr(W_GEN[int(q[1]) - 1]) for q in pts})]
    comps["Q"] = dict(var=Var("Q", pts, tw, gens), codim=2, fixed=set(pts))
    for n, c in comps.items():
        if n != "X":
            check_sub(c["var"], X, {q: q for q in c["var"].pts})
    # ---------------- the Schubert divisors and their small resolutions
    arrows = []

    def add(big, small, kind, res_op, gys_op):
        arrows.append(dict(big=big, small=small, kind=kind, res=res_op, gys=gys_op))
    smooth = [n for n in comps]
    for n1 in smooth:
        for n2 in smooth:
            c1, c2 = comps[n1], comps[n2]
            if n1 != n2 and c2["codim"] == c1["codim"] + 1 and c2["fixed"] <= c1["fixed"]:
                Yb, Ys = c1["var"], c2["var"]
                f = {q: q for q in Ys.pts}
                check_sub(Ys, Yb, f)
                add(n1, n2, "smooth", (Yb, Ys, 0, lambda v, f=f, Yb=Yb, Ys=Ys: pull(f, Ys, Yb, v)),
                    (Ys, Yb, 1, lambda v, f=f, Yb=Yb, Ys=Ys: push(f, Ys, Yb, v)))
    for (a, b) in itertools.combinations(range(1, 5), 2):
        cd = [x for x in range(1, 5) if x not in (a, b)]
        nD = "D%d%d" % (a, b)
        Dfix = set(lab(V) for V in PAIRS if V & {a, b})
        if res == "l":
            # Dt = {(l, V): l subset C^ab cap V}; points (l, V={l,x})
            pts, tw = [], {}
            for l in (a, b):
                lp = b if l == a else a
                for x in range(1, 5):
                    if x == l:
                        continue
                    q = (l, lab({l, x}))
                    pts.append(q)
                    tw[q] = [wt(l, lp)] + [wt(x, k) for k in range(1, 5) if k not in (l, x)]
            gens = [(1, {q: Fr(W_GEN[q[0] - 1]) for q in pts}),
                    (1, {q: Fr(W_GEN[[int(c) for c in q[1] if int(c) != q[0]][0] - 1]) for q in pts})]
            Dt = Var("Dt" + nD, pts, tw, gens)
            proj = {q: q[1] for q in pts}

            def strict(S):
                """fixed points, tangent characters and generators of the strict transform of S in Dt"""
                if S.startswith("A"):
                    c = int(S[1])
                    P = [q for q in pts if q[0] == c]
                    T = {q: [wt(int([y for y in q[1] if int(y) != c][0]), k) for k in range(1, 5)
                             if k not in (c, int([y for y in q[1] if int(y) != c][0]))] for q in P}
                elif S.startswith("B"):
                    z = [int(y) for y in S[1:] if int(y) not in (a, b)][0]
                    P = [q for q in pts if set(int(y) for y in q[1]) <= {a, b, z}]
                    T = {}
                    for q in P:
                        l = q[0]
                        lp = b if l == a else a
                        x = [int(y) for y in q[1] if int(y) != l][0]
                        m = ({a, b, z} - {l, x}).pop()
                        T[q] = [wt(l, lp), wt(x, m)]
                else:   # Q in D12 (l in C^12) or D34 (l in C^34)
                    P = [q for q in pts if q[1] in comps["Q"]["fixed"]]
                    T = {}
                    for q in P:
                        i, k = int(q[1][0]), int(q[1][1])
                        T[q] = [wt(i, 3 - i), wt(k, 7 - k)]
                g = [(1, {q: Fr(W_GEN[q[0] - 1]) for q in P}),
                     (1, {q: Fr(W_GEN[[int(c) for c in q[1] if int(c) != q[0]][0] - 1]) for q in P})]
                return P, T, g
            Epts = [(a, lab({a, b})), (b, lab({a, b}))]
            Etw = {(a, lab({a, b})): [wt(a, b)], (b, lab({a, b})): [wt(b, a)]}
        else:
            # Dt' = {(V, W): V + C^ab subset W}; W = {a,b,z}, z in cd; points (V subset W, W)
            pts, tw = [], {}
            for z in cd:
                zp = [y for y in cd if y != z][0]
                Wset = (a, b, z)
                for V in itertools.combinations(sorted(Wset), 2):
                    q = (lab(V), lab(Wset))
                    pts.append(q)
                    m = (set(Wset) - set(V)).pop()
                    tw[q] = [wt(z, zp)] + [wt(i, m) for i in V]
            gens = chern_S(pts, lambda q: [int(c) for c in q[0]])[:2] + \
                [(1, {q: Fr(W_GEN[[int(c) for c in q[1] if int(c) not in (a, b)][0] - 1]) for q in pts})]
            Dt = Var("Dt'" + nD, pts, tw, gens)
            proj = {q: q[0] for q in pts}

            def strict(S):
                if S.startswith("A"):
                    c = int(S[1])
                    P = [q for q in pts if str(c) in q[0]]
                    T = {}
                    for q in P:
                        Wset = set(int(y) for y in q[1])
                        z = [y for y in Wset if y not in (a, b)][0]
                        zp = [y for y in cd if y != z][0]
                        V = set(int(y) for y in q[0])
                        i = [y for y in V if y != c][0]
                        m = (Wset - V).pop()
                        T[q] = [wt(z, zp), wt(i, m)]
                elif S.startswith("B"):
                    Ws = lab(set(int(y) for y in S[1:]))
                    P = [q for q in pts if q[1] == Ws]
                    T = {q: [wt(i, (set(int(y) for y in q[1]) - set(int(y) for y in q[0])).pop())
                             for i in (int(y) for y in q[0])] for q in P}
                else:   # Q: W = C^ab + l'
                    P = [q for q in pts if q[0] in comps["Q"]["fixed"] and
                         set(int(y) for y in q[1]) - {a, b} <= set(int(y) for y in q[0])]
                    T = {}
                    for q in P:
                        i, k = int(q[0][0]), int(q[0][1])
                        T[q] = [wt(i, 3 - i), wt(k, 7 - k)]
                g = chern_S(P, lambda q: [int(c) for c in q[0]])[:2] + \
                    [(1, {q: Fr(W_GEN[[int(c) for c in q[1] if int(c) not in (a, b)][0] - 1]) for q in P})]
                return P, T, g
            Epts = [(lab({a, b}), lab({a, b, z})) for z in cd]
            Etw = {(lab({a, b}), lab({a, b, cd[0]})): [wt(cd[0], cd[1])],
                   (lab({a, b}), lab({a, b, cd[1]})): [wt(cd[1], cd[0])]}
        assert Dt.betti == [1, 2, 2, 1], (nD, Dt.betti)
        assert set(proj.values()) == Dfix
        check_sub_map = {q: q for q in pts}
        comps[nD] = dict(var=Dt, codim=1, fixed=Dfix)
        # D < X
        add("X", nD, "D<X", (X, Dt, 0, lambda v, Dt=Dt, proj=proj: pull(proj, Dt, X, v)),
            (Dt, X, 1, lambda v, Dt=Dt, proj=proj: push(proj, Dt, X, v)))
        # S < D
        for n2 in ("A1", "A2", "A3", "A4", "B123", "B124", "B134", "B234", "Q"):
            if not comps[n2]["fixed"] <= Dfix:
                continue
            S = comps[n2]["var"]
            P, T, g = strict(n2)
            St = Var("St(%s in %s)" % (n2, nD), P, T, g)
            jS = {q: q for q in P}
            check_sub(St, Dt, jS)
            pS = {q: proj[q] for q in P}
            assert set(pS.values()) == set(S.pts), (n2, nD)
            assert St.dim == 2
            add(nD, n2, "S<D",
                (Dt, S, 0, lambda v, Dt=Dt, St=St, S=S, pS=pS, jS=jS: push(pS, St, S, pull(jS, St, Dt, v))),
                (S, Dt, 1, lambda v, Dt=Dt, St=St, S=S, pS=pS, jS=jS: push(jS, St, Dt, pull(pS, St, S, v))))
        # mu-pair with the vertex
        E = Var("E" + nD, Epts, Etw, [(1, {q: Fr(i) for i, q in enumerate(Epts)})])
        check_sub(E, Dt, {q: q for q in Epts})
        nP = "p" + lab({a, b})
        Pt = comps[nP]["var"]
        jE = {q: q for q in Epts}
        cE = {q: lab({a, b}) for q in Epts}
        add(nD, nP, "mu", (Dt, Pt, -1, lambda v, Dt=Dt, E=E, Pt=Pt, jE=jE, cE=cE: push(cE, E, Pt, pull(jE, E, Dt, v))),
            (Pt, Dt, 2, lambda v, Dt=Dt, E=E, Pt=Pt, jE=jE, cE=cE: push(jE, E, Dt, pull(cE, E, Pt, v))))
    return comps, arrows


def representation(res="l"):
    """spaces[(name, h)] = dim, maps[(src, tgt, h)] = matrix as list of rows (target coords x source basis), over Q"""
    comps, arrows = build(res)
    spaces = {}
    for n, c in comps.items():
        for d, k in enumerate(c["var"].betti):
            if k:
                spaces[(n, c["codim"] + 2 * d)] = k
    maps = {}
    for ar in arrows:
        for (src, tgt, spec) in ((ar["big"], ar["small"], ar["res"]), (ar["small"], ar["big"], ar["gys"])):
            Ys, Yt, sh, op = spec
            for d in range(Ys.dim + 1):
                h = comps[src]["codim"] + 2 * d
                if (src, h) not in spaces or (tgt, h + 1) not in spaces:
                    continue
                assert comps[tgt]["codim"] + 2 * (d + sh) == h + 1
                cols = [Yt.coords(d + sh, op(rep)) for rep in Ys.reps[d]]
                M = [[cols[j][i] for j in range(len(cols))] for i in range(spaces[(tgt, h + 1)])]
                maps[(src, tgt, h)] = M
    return comps, arrows, spaces, maps


if __name__ == "__main__":
    res = sys.argv[sys.argv.index("--res") + 1] if "--res" in sys.argv else "l"
    comps, arrows, spaces, maps = representation(res)
    print("resolution of the Schubert divisors: %s" % ("Dt = {(l, V)}" if res == "l" else "Dt' = {(V, W)}"))
    for n in ("X", "A1", "B123", "Q", "D12", "C1_23", "p12"):
        print("  Betti numbers of the model of %s: %s" % (n, comps[n]["var"].betti))
    print("components %d, arrow pairs %d (kinds %s), spaces %d (total dim %d), non-zero blocks %d of %d" % (
        len(comps), len(arrows), sorted(set(a["kind"] for a in arrows)), len(spaces), sum(spaces.values()),
        sum(1 for M in maps.values() if any(any(x != 0 for x in r) for r in M)), len(maps)))
    for key in [("X", "D12", 2), ("D12", "X", 3), ("D12", "A1", 3), ("A1", "D12", 4), ("D12", "B123", 3),
                ("B123", "D12", 2), ("D12", "Q", 3), ("Q", "D12", 4), ("D12", "p12", 3), ("p12", "D12", 4)]:
        print("  %s: %s" % (key, [[str(x) for x in r] for r in maps.get(key, [])]))
