"""
R37 (referee of 37) -- own library.  Imports NOTHING from 37_* / 35_*.  Uses:
  * R32_lib.Rep -- the referee of 32's polynomial representation of 01 Def. A.2 (right action), validated against klrw
    products in R32 §2.0 (letters, from_json, comp, sym, word).  Only the representation is taken from there; double
    cosets, run-minimal representatives, delta, block reversals, bubble words, the push-pull elements, the coordinate
    solve and the comparisons are written here from the definitions (26 Lemma 26.2, 32 §2, 37 §1).
  * stored data read-only: part files (states, arrows, g_json, arrow_json) through R32_lib.load_case; R31's relation
    spaces R31_data/rel_CASE.json.gz (canonical normalisation, parameters 1); R26b's Laurent products through R31_lib
    (only in the parameter-kept comparison).

Conventions (as R32_lib): an operator is {pi: c}: f |-> sum_pi c * f^pi, f^pi(y) = f(y_pi(0), ...); "first A then B" =
Rep.comp(A, B); the operator of a in g_s A g_v on M_s (run-symmetric inputs) is Rep.sym(op, s) (keys sorted inside the
runs of s).  A bijection w: strand at position p goes to position w[p].
"""
import os
import sys
import itertools
import random
from collections import defaultdict
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R32_lib as RL  # noqa: E402

SCRATCH = RL.SCRATCH
MYPARTS = os.path.join(SCRATCH, "R37_parts")


# ------------------------------------------------------------------------------------------------- combinatorics (own)
def runs(s):
    """[(colour, first position, length)] of the maximal blocks of equal black letters (red strands break runs)"""
    out = []
    i = 0
    n = len(s)
    while i < n:
        if s[i] < 0:
            i += 1
            continue
        j = i
        while j + 1 < n and s[j + 1] == s[i]:
            j += 1
        out.append((s[i], i, j - i + 1))
        i = j + 1
    return out


def Nruns(s):
    return sum(l * (l - 1) // 2 for (_, _, l) in runs(s))


def cdeg(adj, a, b):
    """degree of a crossing of strands of colours a, b (README): -2 equal black; 1 adjacent black or (k, W_k); else 0"""
    if a > 0 and b > 0:
        if a == b:
            return -2
        return 1 if (a, b) in adj else 0
    if a > 0 and b < 0:
        return 1 if a == -b else 0
    if a < 0 and b > 0:
        return 1 if b == -a else 0
    return 0


def degw(adj, s, w):
    L = len(s)
    return sum(cdeg(adj, s[p], s[q]) for p in range(L) for q in range(p + 1, L) if w[p] > w[q])


def ncc(s, w):
    L = len(s)
    return sum(1 for p in range(L) for q in range(p + 1, L) if s[p] > 0 and s[p] == s[q] and w[p] > w[q])


def _contingencies(rows, cols):
    """all non-negative integer matrices with the given row and column sums"""
    if not rows:
        if all(c == 0 for c in cols):
            yield ()
        return
    def comp(n, bounds):
        if not bounds:
            if n == 0:
                yield ()
            return
        for x in range(min(n, bounds[0]) + 1):
            for rest in comp(n - x, bounds[1:]):
                yield (x,) + rest
    for row in comp(rows[0], cols):
        for rest in _contingencies(rows[1:], [c - x for c, x in zip(cols, row)]):
            yield (row,) + rest


def cosets(adj, s, v):
    """all S_v x S_s double cosets of colour-preserving bijections s -> v (reds in order), each as a dict with
    d (run-minimal representative: increasing on every run of s, inverse increasing on every run of v), delta
    (= deg psi_d - N_s - N_v + 2 N_d, 26 Lemma 26.2), Nd, ncc, mat (contingency tables per colour)"""
    rs, rv = runs(s), runs(v)
    cols = sorted(set(a for a in s if a > 0))
    assert cols == sorted(set(a for a in v if a > 0))
    per = []
    for c in cols:
        Rs = [r for r in rs if r[0] == c]
        Rv = [r for r in rv if r[0] == c]
        per.append((c, Rs, Rv, list(_contingencies([r[2] for r in Rs], [r[2] for r in Rv]))))
    redS = [p for p, a in enumerate(s) if a < 0]
    redV = [p for p, a in enumerate(v) if a < 0]
    assert [s[p] for p in redS] == [v[p] for p in redV]
    Ns, Nv = Nruns(s), Nruns(v)
    out = []
    for combo in itertools.product(*[x[3] for x in per]):
        d = [None] * len(s)
        for a, b in zip(redS, redV):
            d[a] = b
        Nd = 0
        for (c, Rs, Rv, _), m in zip(per, combo):
            fill = [0] * len(Rv)                       # strands already placed in each target run
            for i, (_, p0, ln) in enumerate(Rs):
                k = 0
                for j, (_, q0, _) in enumerate(Rv):
                    for _x in range(m[i][j]):
                        d[p0 + k] = q0 + fill[j]
                        fill[j] += 1
                        k += 1
                    Nd += m[i][j] * (m[i][j] - 1) // 2
        delta = degw(adj, s, d) - Ns - Nv + 2 * Nd
        out.append(dict(d=d, delta=delta, Nd=Nd, ncc=ncc(s, d), mat=combo))
    return out


def coset_of(s, v, w):
    """contingency tables of the double coset of a bijection w: s -> v (same format as cosets()['mat'])"""
    rs, rv = runs(s), runs(v)
    rid = {}
    for k, (_, q0, ln) in enumerate(rv):
        for q in range(q0, q0 + ln):
            rid[q] = k
    cols = sorted(set(a for a in s if a > 0))
    out = []
    for c in cols:
        Rs = [r for r in rs if r[0] == c]
        Rvk = [k for k, r in enumerate(rv) if r[0] == c]
        m = []
        for (_, p0, ln) in Rs:
            row = [0] * len(Rvk)
            for p in range(p0, p0 + ln):
                row[Rvk.index(rid[w[p]])] += 1
            m.append(tuple(row))
        out.append(tuple(m))
    return tuple(out)


def block_rev(s, v, d):
    """w^v: inside every run of v reverse the order of the blocks (maximal groups of consecutive positions whose strands
    come, under d, from one run of s), keeping the order inside each block.  Returns w (strand at q goes to w[q])."""
    rid = {}
    for k, (_, p0, ln) in enumerate(runs(s)):
        for p in range(p0, p0 + ln):
            rid[p] = k
    dinv = {q: p for p, q in enumerate(d)}
    w = list(range(len(v)))
    for (_, q0, ln) in runs(v):
        blocks = []
        for q in range(q0, q0 + ln):
            r = rid[dinv[q]]
            if blocks and blocks[-1][0] == r:
                blocks[-1][1].append(q)
            else:
                blocks.append((r, [q]))
        pos = q0
        for _, bl in reversed(blocks):
            for q in bl:
                w[q] = pos
                pos += 1
    return w


def fU(s, v, d):
    """number of pairs of strands in one run of v coming from different runs of s"""
    rid = {}
    for k, (_, p0, ln) in enumerate(runs(s)):
        for p in range(p0, p0 + ln):
            rid[p] = k
    dinv = {q: p for p, q in enumerate(d)}
    n = 0
    for (_, q0, ln) in runs(v):
        for a in range(q0, q0 + ln):
            for b in range(a + 1, q0 + ln):
                n += rid[dinv[a]] != rid[dinv[b]]
    return n


def bubble_word(w):
    """reduced word (1-based letters, first letter first) of the bijection w, by bubble sort"""
    arr = list(range(len(w)))
    word = []
    changed = True
    while changed:
        changed = False
        for i in range(len(arr) - 1):
            if w[arr[i]] > w[arr[i + 1]]:
                arr[i], arr[i + 1] = arr[i + 1], arr[i]
                word.append(i + 1)
                changed = True
    return word


def is_increasing_on_runs(s, w):
    for (_, p0, ln) in runs(s):
        for p in range(p0, p0 + ln - 1):
            if w[p] > w[p + 1]:
                return False
    return True


def all_bij(s, v):
    """all colour-preserving bijections s -> v with the reds in order"""
    cols = sorted(set(s))
    posS = {c: [p for p, a in enumerate(s) if a == c] for c in cols}
    posV = {c: [p for p, a in enumerate(v) if a == c] for c in cols}
    blacks = [c for c in cols if c > 0]
    base = [None] * len(s)
    for c in cols:
        if c < 0:
            for a, b in zip(posS[c], posV[c]):
                base[a] = b
    for combo in itertools.product(*[itertools.permutations(posV[c]) for c in blacks]):
        w = list(base)
        for c, img in zip(blacks, combo):
            for p, q in zip(posS[c], img):
                w[p] = q
        yield w


# ------------------------------------------------------------------------------------------------- representation
class Rep(RL.Rep):
    """R32_lib.Rep with a faster substitution (exponent vectors permuted; same rational function)"""

    def sub(self, c, pi):
        if pi == self.ident or not c:
            return c
        L = self.L
        R = self.R

        def perm(poly):
            out = {}
            for e, cf in poly.dict().items():
                e2 = list(e)
                for q in range(L):
                    e2[pi[q]] = e[q]
                out[tuple(e2)] = cf
            return R(out)
        return self.F(perm(c.numerator())) / self.F(perm(c.denominator()))


class Case:
    def __init__(self, case, keep=False):
        self.case = case
        self.P0, self.whole = RL.load_case(case)
        self.st = [RL.parse_state(x) for x in self.P0["states"]]
        self.n = len(self.st)
        self.arrows = sorted(tuple(a) for a in self.P0["arrows"])
        self.out = defaultdict(list)
        for (a, b) in self.arrows:
            self.out[a].append(b)
        self.adj = RL.edges(RL.CT[case])
        self.R = Rep(case, len(self.st[0]), keep=keep)
        self.keep = keep
        self._g = {}
        self._phi = {}
        self._cos = {}

    def pairs(self):
        P = defaultdict(list)
        for T in range(self.n):
            for U in self.out[T]:
                for V in self.out[U]:
                    if V != T:
                        P[(T, V)].append(U)
        return {k: sorted(v) for k, v in P.items()}

    def whole_pair(self, T, V, Us):
        return self.whole[T] and self.whole[V] and all(self.whole[U] for U in Us)

    def cos(self, T, V):
        k = (T, V)
        if k not in self._cos:
            if len(self._cos) > 5000:
                self._cos.clear()
            self._cos[k] = cosets(self.adj, self.st[T], self.st[V])
        return self._cos[k]

    def g(self, X):
        """operator of the STORED idempotent g_json[X] on V_{s_X} (all inputs)"""
        if X not in self._g:
            self._g[X] = self.R.from_json(self.st[X], self.P0["g_json"][X])
        return self._g[X]

    def pushpull(self, T, V, d, omit_w=False):
        """operator on M_{s_T} of g_T psi_d psi_{w^V} g_V (bubble-sort words; stored idempotents)"""
        R = self.R
        s, v = self.st[T], self.st[V]
        opd, t1 = R.word(s, bubble_word(d))
        assert t1 == v, (s, v, d)
        op = R.sym(opd, s)                     # inputs in M_s: g_T acts as the identity there (checked: check_gT)
        if not omit_w:
            w = block_rev(s, v, d)
            opw, t2 = R.word(v, bubble_word(w))
            assert t2 == v
            op = R.sym(R.comp(op, opw), s)
        return R.sym(R.comp(op, self.g(V)), s)

    def arrow_coset(self, T, U):
        cs = self.cos(T, U)
        one = [c for c in cs if c["delta"] == 1]
        ok = len(one) == 1 and min(c["delta"] for c in cs) >= 1
        return (one[0] if one else None), ok

    def phi(self, T, U):
        if (T, U) not in self._phi:
            c, ok = self.arrow_coset(T, U)
            assert ok, ("not exactly one delta=1 coset", T, U)
            if len(self._phi) > 4000:
                self._phi.clear()
            self._phi[(T, U)] = self.pushpull(T, U, c["d"])
        return self._phi[(T, U)]

    def path(self, T, U, V):
        R = self.R
        return R.sym(R.comp(self.phi(T, U), self.phi(U, V)), self.st[T])

    def check_gT(self, T):
        """the stored g_T acts as the identity on M_{s_T}"""
        R = self.R
        return R.equal(R.sym(self.g(T), self.st[T]), {R.ident: R.one})


# ------------------------------------------------------------------------------------------------- evaluation / solve
def ev(R, f, p, pv=None):
    """exact value (Fraction) of the rational function f at y = p (and parameters pv, a list in R.pn order, if keep)"""
    if not f:
        return Fraction(0)
    vals = list(p) + (list(pv) if R.keep else [])
    num = f.numerator()(vals)
    den = f.denominator()(vals)
    if den == 0:
        raise ZeroDivisionError
    x = num / den
    from sage.all import QQ
    x = QQ(x)
    return Fraction(int(x.numerator()), int(x.denominator()))


def solve_points(R, psis, path, npts, rnd, pv=None):
    """x with path = sum_D x_D psi_D, from ALL components (union of keys) at npts random integer points; returns
    (list of x vectors per point (Fractions) or None if inconsistent at some point, number of equations)"""
    from sage.all import matrix, vector, QQ
    keys = sorted(set(k for op in psis for k in op) | set(path))
    funcs = [op.get(k) for op in psis for k in keys if op.get(k)] + [path[k] for k in path]
    sols = []
    for _ in range(npts):
        for _t in range(200):
            p = [rnd.randint(-10 ** 6, 10 ** 6) for _ in range(R.L)]
            try:
                M = [[ev(R, op.get(k, R.zero), p, pv) for op in psis] for k in keys]
                c = [ev(R, path.get(k, R.zero), p, pv) for k in keys]
                break
            except ZeroDivisionError:
                continue
        else:
            raise RuntimeError("no regular point")
        Mm = matrix(QQ, [[QQ(x) for x in row] for row in M]) if psis else matrix(QQ, len(keys), 0)
        cv = vector(QQ, [QQ(x) for x in c])
        if not psis:
            sols.append([] if cv == 0 else None)
            continue
        try:
            x = Mm.solve_right(cv)
        except ValueError:
            sols.append(None)
            continue
        if Mm.rank() < len(psis):
            sols.append("singular")
            continue
        sols.append([Fraction(int(a.numerator()), int(a.denominator())) for a in x])
    return sols, len(keys)


def rank_at_points(R, psis, npts, rnd, pv=None):
    """rank of the matrix of all components of the psi_D (columns) evaluated at points (rows: keys x points)"""
    from sage.all import matrix, QQ
    keys = sorted(set(k for op in psis for k in op))
    rows = []
    for _ in range(npts):
        for _t in range(200):
            p = [rnd.randint(-10 ** 6, 10 ** 6) for _ in range(R.L)]
            try:
                rows += [[QQ(ev(R, op.get(k, R.zero), p, pv)) for op in psis] for k in keys]
                break
            except ZeroDivisionError:
                continue
    if not rows or not psis:
        return 0
    return matrix(QQ, rows).rank()


def left_kernel(X, k):
    """basis (list of lists of Fractions) of {mu in Q^k : mu X = 0}; X: k rows"""
    from sage.all import matrix, QQ
    if not X or not X[0]:
        return [[Fraction(int(i == j)) for j in range(k)] for i in range(k)]
    M = matrix(QQ, [[QQ(x) for x in row] for row in X])
    return [[Fraction(int(a.numerator()), int(a.denominator())) for a in v] for v in M.left_kernel().basis()]


def same_space(A, B, k):
    from sage.all import matrix, QQ
    a = matrix(QQ, [[QQ(x) for x in r] for r in A]) if A else matrix(QQ, 0, k)
    b = matrix(QQ, [[QQ(x) for x in r] for r in B]) if B else matrix(QQ, 0, k)
    if a.rank() != b.rank():
        return False
    if a.nrows() == 0:
        return True
    return a.stack(b).rank() == a.rank()


def load_rel(case):
    return RL.jload(os.path.join(HERE, "R31_data", "rel_%s.json.gz" % case))


def stored_rel(rel, T, V, Us):
    key = "%d,%d" % (T, V)
    mids = rel["mids"].get(key, [])
    assert sorted(mids) == sorted(Us), (T, V, mids, Us)
    rows = rel["rel"].get(key, [])
    return [[dict((int(u), Fraction(c)) for u, c in row).get(U, Fraction(0)) for U in Us] for row in rows]

def open_jsonl(path):
    """open R37_data/rule_<tag>.jsonl, or its gzip-compressed form .jsonl.gz (large finished runs are kept compressed)"""
    import gzip
    if os.path.exists(path):
        return open(path)
    if os.path.exists(path + ".gz"):
        return gzip.open(path + ".gz", "rt")
    raise FileNotFoundError(path)
