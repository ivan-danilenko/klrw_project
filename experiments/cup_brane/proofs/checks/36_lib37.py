"""36 (front 36, end-to-end) -- COPY of 37_lib.py (front 37, version of 2026-12-03 13:02, SHA-256 prefix
62c380454435c19a; front 37 not refereed), copied 2026-12-03 ~13:50.  Changes: (1) R32_lib is obtained through
36_lib.r32() (the same read-only module, its case table extended in memory with D6_w1, A6_w3); (2) Case reads 36's own
data instead of the stored part files: states and whole flags from 36_data/types_CASE.json.gz, arrows / [q^2]C' /
[q^3]C' from 36_data/cartan_CASE.json.gz; idempotents only by gdiv (written from the state); (3) Case.stored(T, V)
returns 36's relation spaces R(Phi) (36_data/rel_CASE.json.gz: front 34's propagation + 36's gauge fixing, Phi
normalisation) instead of R31's stored relations.  Everything else verbatim.
"""
"""
37 -- library for front 37 (a local rule for the off-diagonal quadratic relations R(T, V), T != V).

Imports READ-ONLY: R32_lib (the referee's independent polynomial representation of 01 Def. A.2, right action, double
cosets, bubble-sort words, block reversal, the closed push-pull formulas of 32 Prop. 32.4; validated against klrw in
R32 §2.0).  Nothing of R32_lib is modified.

Data read (read-only): the part-0 pickle of the stored case (states, arrows, stored idempotents g_json, stored canonical
arrows arrow_json) through R32_lib.load_case; R31_data/rel_CASE.json.gz (the referee of 31's relation spaces, canonical
normalisation; USED ONLY FOR VERIFICATION); 34_data/cartan_CASE.json.gz ([q^2]C', [q^3]C' from the states, no product).

Conventions (as R32_lib): an operator is {pi: c}: f |-> sum_pi c * f^pi, f^pi(y) = f(y_{pi(0)}, ...); "first A then B"
= Rep.comp(A, B); M_s = polynomials symmetric in every run of s; Rep.sym(op, s) = the operator on M_s, keys normalised
(sorted inside every run of s).  A key pi of an operator V_s -> V_v is a bijection s -> v (pi(p) = position in v).

Everything here is at parameters 1 unless keep=True (then over Q(r, t, u)).
"""
import os
import sys
import json
import gzip
import random
import itertools
from collections import defaultdict, Counter
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib  # noqa: E402
RL = importlib.import_module("36_lib").r32()

SCRATCH = RL.SCRATCH
MYPARTS = os.path.join(SCRATCH, "37_parts")


def jload(p):
    return RL.jload(p)


# ------------------------------------------------------------------------------------------------ faster substitution
class Rep2(RL.Rep):
    """R32_lib.Rep with a faster substitution c -> c^pi (y_q -> y_{pi(q)}) by permuting exponent vectors; the result is
    the same rational function (checked against RL.Rep.sub in 37_fastcheck.py)"""

    def _perm(self, poly, pi):
        L = self.L
        ng = self.R.ngens()
        out = {}
        for e, cf in poly.dict().items():
            e2 = list(e)
            for q in range(L):
                e2[pi[q]] = e[q]
            out[tuple(e2)] = cf
        return self.R(out)

    def sub(self, c, pi):
        if pi == self.ident or not c:
            return c
        n, d = c.numerator(), c.denominator()
        n2, d2 = self._perm(n, pi), self._perm(d, pi)
        try:
            return self.F._element_class(self.F, n2, d2, coerce=False, reduce=False)
        except Exception:
            return self.F(n2) / self.F(d2)


def comp_at(R, A, B, s, keys):
    """components of the composite 'first A then B' (operators as dicts) at the given normalised keys only (keys of
    the right cosets k S_s, normalised by norm_key)"""
    want = set(keys)
    out = defaultdict(lambda: R.zero)
    for pi, a in A.items():
        for sg, bb in B.items():
            k = norm_key(tuple(sg[pi[p]] for p in range(R.L)), s)
            if k in want:
                out[k] += R.sub(a, sg) * bb
    return dict(out)


# ------------------------------------------------------------------------------------------------ the stored case
class Case:
    def __init__(self, case, keep=False, need_rel=True):
        self.case = case
        D36 = os.path.join(HERE, "36_data")
        ty = jload(os.path.join(D36, "types_%s.json.gz" % case))
        self.P0 = None
        self.whole = ty["whole"]
        self.st = [RL.parse_state(x) for x in ty["states"]]
        self.n = len(self.st)
        cart = jload(os.path.join(D36, "cartan_%s.json.gz" % case))
        self.arrows = sorted(tuple(a) for a in cart["arrows"])
        self.aset = set(self.arrows)
        self.out = defaultdict(list)
        self.inn = defaultdict(list)
        for (a, b) in self.arrows:
            self.out[a].append(b)
            self.inn[b].append(a)
        self.rel = jload(os.path.join(D36, "rel_%s.json.gz" % case)) if need_rel else None
        self.c2 = {tuple(int(x) for x in k.split(",")): v for k, v in cart["c2"].items()}
        self.c3 = {tuple(int(x) for x in k.split(",")): v for k, v in cart["c3"].items()}
        self.R = Rep2(case, len(self.st[0]), keep=keep)
        self.adj = self.R.adj
        self._g = {}
        self._phi = {}
        self._mv = {}

    # pairs (T, V), T != V, joined by 2-paths, with their middles
    def pairs(self):
        P = defaultdict(list)
        for T in range(self.n):
            for U in self.out[T]:
                for V in self.out[U]:
                    if V != T:
                        P[(T, V)].append(U)
        return {k: sorted(v) for k, v in P.items()}

    def stored(self, T, V):
        """stored relation space R(T,V) (R31, canonical normalisation): (mids, list of {U: Fraction})"""
        key = "%d,%d" % (T, V)
        rows = self.rel["rel"].get(key, [])
        mids = self.rel["mids"].get(key, [])
        return mids, [{int(u): Fraction(c) for u, c in row} for row in rows]

    def G(self, X, stored=False):
        """operator of the idempotent of the whole type X: by default the divided-power idempotent written from the
        state (26 §4 / 26_koszul.nh_idempotent: per run of length 2 r^-1 x_i psi_i, of length 3
        r^-3 x_i^2 x_{i+1} psi_i psi_{i+1} psi_i; the formula of 35_lib.Ops.gdiv); stored=True: the stored g_json"""
        key = (X, stored)
        if key not in self._g:
            if stored:
                self._g[key] = self.R.from_json(self.st[X], self.P0["g_json"][X])
            else:
                self._g[key] = gdiv(self.R, self.st[X])
        return self._g[key]

    def psi(self, D, T, V):
        """operator on M_{s_T} of the push-pull Psi_D = g_T psi_d psi_{w^V} g_V of a double coset D: s_T -> s_V (dict
        from R32_lib.double_cosets); closed formula if d has no same-colour inversion, else words + g_V"""
        R = self.R
        s, v = self.st[T], self.st[V]
        d = D["d"]
        mv = make_move(R, s, v, d)
        if mv.ncc == 0:
            return mv.phi_formula(), 0
        opd, t1 = R.word(s, RL.bubble(d))
        opw, t2 = R.word(v, RL.bubble(mv.wU))
        assert t1 == v and t2 == v
        return R.sym(R.comp(R.comp(opd, opw), self.G(V)), s), mv.ncc

    def move(self, T, U):
        if (T, U) not in self._mv:
            self._mv[(T, U)] = RL.Move(self.R, self.st[T], self.st[U])
        return self._mv[(T, U)]

    def phi(self, T, U, how="auto"):
        """operator of Phi_TU = g_T psi_d psi_{w^U} g_U restricted to M_{s_T} (outputs in M_{s_U}); whole T, U.
        how = 'formula' (32 Prop. 32.4(a), inversion-free only), 'word' (bubble-sort words and the stored g_U),
        'auto' (formula if inversion-free, else word)."""
        key = (T, U, how)
        if key in self._phi:
            return self._phi[key]
        M = self.move(T, U)
        assert M.ok, ("no unique delta=1 coset", T, U)
        R = self.R
        s = self.st[T]
        if how == "formula" or (how == "auto" and M.ncc == 0):
            op = M.phi_formula()
        else:
            opd, t1 = R.word(s, RL.bubble(M.d))
            opw, t2 = R.word(self.st[U], RL.bubble(M.wU))
            assert t1 == self.st[U] and t2 == self.st[U]
            op = R.sym(R.comp(R.comp(opd, opw), self.G(U)), s)
        if len(self._phi) > 20000:
            self._phi.clear()
        self._phi[key] = op
        return op

    def path(self, T, U, V, how="auto"):
        """operator of Phi_TU Phi_UV on M_{s_T}"""
        R = self.R
        return R.sym(R.comp(self.phi(T, U, how), self.phi(U, V, how)), self.st[T])

    def path_at(self, T, U, V, keys, how="auto"):
        """components of Phi_TU Phi_UV on M_{s_T} at the given normalised keys"""
        return comp_at(self.R, self.phi(T, U, how), self.phi(U, V, how), self.st[T], keys)


def gdiv(R, s):
    """operator of the divided-power idempotent of the state s (copy of 35_lib.Ops.gdiv)"""
    op = {R.ident: R.one}
    for (c, p0, ln) in RL.runs(s):
        if ln == 1:
            continue
        if ln == 2:
            mono, w = R.y[p0], [p0 + 1]
        elif ln == 3:
            mono, w = R.y[p0] ** 2 * R.y[p0 + 1], [p0 + 1, p0 + 2, p0 + 1]
        else:
            raise NotImplementedError(ln)
        wo, t = R.word(s, w)
        assert t == s
        f = R.comp({R.ident: mono * R.r(c) ** (-(ln * (ln - 1) // 2))}, wo)
        op = R.comp(op, f)
    return op


def make_move(rep, s, t, d):
    """an R32_lib.Move for an arbitrary run-minimal bijection d: s -> t (copy of 35_lib.make_move)"""
    mv = object.__new__(RL.Move)
    mv.rep, mv.s, mv.t, mv.d = rep, s, t, list(d)
    L = len(s)
    rs, rt = RL.run_id(s), RL.run_id(t)
    mv.piece = {p: (rs[p], rt[d[p]]) for p in range(L) if s[p] > 0}
    mv.dinv = [None] * L
    for p, q in enumerate(d):
        mv.dinv[q] = p
    mv.ncc = sum(1 for p in range(L) for q in range(p + 1, L) if s[p] > 0 and s[p] == s[q] and d[p] > d[q])
    mv.fT = sum(1 for p in range(L) for q in range(p + 1, L)
                if s[p] > 0 and s[p] == s[q] and rs[p] == rs[q] and mv.piece[p] != mv.piece[q])
    mv.fU = sum(1 for p in range(L) for q in range(p + 1, L)
                if s[p] > 0 and s[p] == s[q] and mv.piece[p][1] == mv.piece[q][1] and mv.piece[p] != mv.piece[q])
    mv.wU = RL.block_reversal(t, d, s)
    mv.ok = True
    return mv


# ------------------------------------------------------------------------------------------------ double cosets
def contingency(s, v, pi):
    """the double coset S_v pi S_s of a bijection pi: s -> v, as the tuple over colours of the run-contingency matrices
    (same format as R32_lib.double_cosets' 'mat')"""
    rs, rv = RL.runs(s), RL.runs(v)
    cols = sorted(set(a for a in s if a > 0))
    Rs = {c: [k for k, r in enumerate(rs) if r[0] == c] for c in cols}
    Rv = {c: [k for k, r in enumerate(rv) if r[0] == c] for c in cols}
    ridv = RL.run_id(v)
    out = []
    for c in cols:
        m = []
        for ks in Rs[c]:
            _, p0, ln = rs[ks]
            row = [0] * len(Rv[c])
            for p in range(p0, p0 + ln):
                row[Rv[c].index(ridv[pi[p]])] += 1
            m.append(tuple(row))
        out.append(tuple(m))
    return tuple(out)


class Cosets:
    """all double cosets s -> v with their delta, run-minimal representative, and the map key -> coset"""

    def __init__(self, adj, s, v):
        self.s, self.v = s, v
        self.list = RL.double_cosets(adj, s, v)
        self.by_mat = {c["mat"]: c for c in self.list}

    def of(self, pi):
        return self.by_mat[contingency(self.s, self.v, pi)]

    def delta2(self):
        return [c for c in self.list if c["delta"] == 2]


def components(op, cos):
    """split an operator V_s -> V_v (keys normalised on M_s) by double cosets: {mat: {key: coeff}}"""
    out = defaultdict(dict)
    for k, c in op.items():
        out[cos.of(k)["mat"]][k] = c
    return out


# ------------------------------------------------------------------------------------------------ exact evaluation
def points(R, L, m, funcs, rnd, lo=-10 ** 6, hi=10 ** 6):
    pts = []
    tries = 0
    while len(pts) < m:
        tries += 1
        p = [rnd.randint(lo, hi) for _ in range(L)]
        if all(f.denominator()(p) != 0 for f in funcs if f):
            pts.append(p)
        assert tries < 100 * m + 100
    return pts


def ev(f, p):
    return RL.qev(f, p)


# ------------------------------------------------------------------------------------------------ exact linear algebra
def rank_kernel(cols):
    """cols: list (one per middle U) of equal-length lists of Fractions.  Returns (rank, kernel basis as list of lists)"""
    from sage.all import matrix, QQ
    if not cols:
        return 0, []
    M = matrix(QQ, [[QQ(x) for x in c] for c in cols]).transpose()
    K = M.right_kernel().basis()
    return M.rank(), [[Fraction(int(x.numerator()), int(x.denominator())) for x in v] for v in K]


def same_space(A, B, n):
    from sage.all import matrix, QQ
    def mat(X):
        return matrix(QQ, [[QQ(x) for x in row] for row in X]) if X else matrix(QQ, 0, n)
    a, b = mat(A), mat(B)
    if a.rank() != b.rank():
        return False
    if a.nrows() == 0:
        return True
    return a.stack(b).rank() == a.rank()


def stored_rows(mids, rows, order):
    """stored relation rows (dicts U -> coeff) as lists in the column order `order`"""
    assert sorted(mids) == sorted(order), (mids, order)
    return [[row.get(U, Fraction(0)) for U in order] for row in rows]


# ------------------------------------------------------------------------------------------------ fast exact evaluation
# Pure-Python evaluation, at parameters 1, of the closed push-pull operators of inversion-free run-minimal bijections
# (32 Prop. 32.4(a) / 35 Lemma 35.1(b)): Phi_d acts on M_s by f |-> sum_{v in S_t/S_K} v(A_d/e_K) v(f o tau_d).
# A term is (key, num, den): key = v o d (tuple), num/den = lists of linear factors in the variables of t:
#   ('+', i, j) = y_i + y_j  (bigon of adjacent black colours at parameters 1),  ('1', i) = y_i  (black k with red W_k),
#   ('-', i, j) = y_i - y_j  (Euler factor).
def _key(a):
    return 10 ** 9 if a < 0 else a


def _bigon(adj, a, b, il, ir):
    """Q_{ab}(y_il, y_ir) at parameters 1 as a factor, or None for the constant 1"""
    if a > 0 and b > 0:
        return ("+", il, ir) if (a != b and (a, b) in adj) else None
    if a > 0 and b < 0:
        return ("1", il) if a == -b else None
    if a < 0 and b > 0:
        return ("1", ir) if b == -a else None
    return None


class FastMove:
    """closed push-pull of an inversion-free run-minimal bijection d: s -> t"""

    def __init__(self, adj, s, t, d):
        self.s, self.t, self.d = s, t, list(d)
        L = len(s)
        self.ncc = sum(1 for p in range(L) for q in range(p + 1, L) if s[p] > 0 and s[p] == s[q] and d[p] > d[q])
        if self.ncc:
            return
        # A_d in the variables of t (R32_lib.Move.A): for p < q inverted, colours ca = s[p], cb = s[q]; the letter goes
        # down in the colour order iff key(ca) > key(cb); then the factor is Q of the target pair (cb, ca) at
        # (y_{d(q)}, y_{d(p)}).
        num = []
        for p in range(L):
            for q in range(p + 1, L):
                if d[p] > d[q] and _key(s[p]) > _key(s[q]):
                    f = _bigon(adj, s[q], s[p], d[q], d[p])
                    if f:
                        num.append(f)
        rid = RL.run_id(s)
        dinv = [None] * L
        for p, q in enumerate(d):
            dinv[q] = p
        blocks = {q: rid[dinv[q]] for q in range(L) if t[q] > 0}
        den = []
        per_run = []
        for (c, p0, ln) in RL.runs(t):
            pos = list(range(p0, p0 + ln))
            for i, p in enumerate(pos):
                for q in pos[i + 1:]:
                    if blocks[p] != blocks[q]:
                        den.append(("-", p, q))
            labels = [blocks[p] for p in pos]
            if len(set(labels)) == 1:
                continue
            opts = []
            for arr in sorted(set(itertools.permutations(labels))):
                slots = defaultdict(list)
                for j, lb in enumerate(arr):
                    slots[lb].append(pos[j])
                it = {lb: iter(vv) for lb, vv in slots.items()}
                opts.append([(p, next(it[lb])) for p, lb in zip(pos, labels)])
            per_run.append(opts)
        self.num, self.den = num, den
        self.terms = []
        for combo in itertools.product(*per_run):
            v = list(range(L))
            for part in combo:
                for p, q in part:
                    v[p] = q
            key = tuple(v[d[p]] for p in range(L))
            self.terms.append((key, [_relabel(f, v) for f in num], [_relabel(f, v) for f in den]))
        # the term of the identity coset (v = 1): key d itself
        self.id_term = (tuple(self.d), list(num), list(den))


def _relabel(f, v):
    if f[0] == "1":
        return ("1", v[f[1]])
    return (f[0], v[f[1]], v[f[2]])


def _fval(f, p):
    if f[0] == "1":
        return p[f[1]]
    if f[0] == "+":
        return p[f[1]] + p[f[2]]
    return p[f[1]] - p[f[2]]


def term_value(num, den, p):
    x = Fraction(1)
    for f in num:
        x *= _fval(f, p)
    for f in den:
        x /= _fval(f, p)
    return x


def norm_key(k, s):
    """representative of the right coset k S_s: inside every run of s the images sorted"""
    rep = list(k)
    for (_, p0, ln) in RL.runs(s):
        if ln > 1:
            R_ = range(p0, p0 + ln)
            for p, q in zip(R_, sorted(k[p] for p in R_)):
                rep[p] = q
    return tuple(rep)


def fast_path_components(m1, m2, keys, pts):
    """components of the composite (first m1: s -> u, then m2: u -> v; both inversion-free) at the given keys (run-
    minimal representatives, i.e. normalised keys), evaluated at the points pts: {key: [value at each point]}.
    Composite term of (k1, n1, d1) and (k2, n2, d2): key k2 o k1, coefficient (n1/d1)^{k2} * n2/d2."""
    s = m1.s
    want = set(keys)
    out = {k: [Fraction(0)] * len(pts) for k in keys}
    for (k1, n1, e1) in m1.terms:
        for (k2, n2, e2) in m2.terms:
            k = norm_key(tuple(k2[k1[p]] for p in range(len(k1))), s)
            if k not in want:
                continue
            nn = [_relabel(f, k2) for f in n1] + n2
            dd = [_relabel(f, k2) for f in e1] + e2
            for i, p in enumerate(pts):
                out[k][i] += term_value(nn, dd, p)
    return out


def sha_header(path):
    """print SHA-256 and contents of a prediction file (top of a decisive log)"""
    import hashlib
    data = open(path, "rb").read()
    print("# prediction file:", path)
    print("# SHA-256:", hashlib.sha256(data).hexdigest())
    print("# ---- contents ----")
    print(data.decode())
    print("# ---- end of prediction file ----", flush=True)
