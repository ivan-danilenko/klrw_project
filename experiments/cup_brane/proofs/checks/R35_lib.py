"""
R35 (referee of front 35) -- own library.  Imports NOTHING from 35_*, R32_lib, 26_*, 32_* (data files are read directly).
Written from CONVENTIONS.md §3 and §5 (= 01_foundations Def. A.2):

  polynomial representation, RIGHT action, colours ordered 1 < 2 < ... < n < (red strands):
      f . x_p   = y_p f
      f . psi_i = r_c (f - s_i f)/(y_i - y_{i+1})            both strands black of colour c
      f . psi_i = s_i f                                       key(s_i) < key(s_{i+1})
      f . psi_i = Q(y_i, y_{i+1}) s_i f                       key(s_i) > key(s_{i+1}), Q = bigon of the TARGET pair
      Q_{ab}(u, v) = t_ab u + t_ba v (a ~ b black); u_k * (black variable) for black k against red W_k; 1 otherwise.

METHOD (different from front 35 and R32, which compute operator normal forms {substitution: rational coefficient}):
elements are applied to explicit POLYNOMIALS, letter by letter, f.(ab) = (f.a).b.  Variables y_p are indexed by the
POSITION p (0-based) of the current state; red positions carry a variable that never occurs.

The run idempotents g_s (stored form, 26 §4: r^-1 x_i psi_i on a run of length 2, r^-3 x_i^2 x_{i+1} psi_i psi_{i+1} psi_i
on a run of length 3) act on polynomials WITHOUT any r (the r's cancel): f -> d_{w0}(y^a f); this is checked against the
stored whole idempotents in R35_selftest.py.

States: tuples of ints, black colour c > 0, red W_k = -k.
"""
import os
import sys
import json
import gzip
import pickle
import itertools
from collections import defaultdict, Counter
from fractions import Fraction

CK = os.path.dirname(os.path.abspath(__file__))
SCRATCH = "/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad"

CTYPE = {"A5_w3": ("A", 5), "D5_w5": ("D", 5), "D6_w6": ("D", 6), "A3_w2": ("A", 3), "D4_w1": ("D", 4)}
PARTS = {"A5_w3": ("koszul4_parts", 3), "D5_w5": ("koszul4_parts", 6)}


def jload(p):
    op = gzip.open if p.endswith(".gz") else open
    with op(p, "rt") as f:
        return json.load(f)


def parse(text):
    return tuple(-int(t[1:]) if t[0] == "W" else int(t) for t in text.replace("V", "").split())


def fmt(s):
    return " ".join(("W%d" % -a) if a < 0 else str(a) for a in s)


def dynkin_adj(ct):
    typ, n = ct
    E = set()
    for i in range(1, n - 1):
        E.add((i, i + 1))
    if typ == "A":
        E.add((n - 1, n))
    elif typ == "D":
        E.add((n - 2, n))
    return E | {(b, a) for (a, b) in E}


def runs(s):
    """[(colour, first position, length)] of maximal blocks of equal black letters"""
    out, i = [], 0
    while i < len(s):
        if s[i] < 0:
            i += 1
            continue
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        out.append((s[i], i, j - i + 1))
        i = j + 1
    return out


def run_of(s):
    out = {}
    for k, (c, p0, ln) in enumerate(runs(s)):
        for p in range(p0, p0 + ln):
            out[p] = k
    return out


def Nst(s):
    return sum(ln * (ln - 1) // 2 for (_, _, ln) in runs(s))


def cdeg(adj, a, b):
    if a > 0 and b > 0:
        if a == b:
            return -2
        return 1 if (a, b) in adj else 0
    if a > 0 > b:
        return 1 if a == -b else 0
    if b > 0 > a:
        return 1 if b == -a else 0
    return 0


def inv_pairs(d):
    L = len(d)
    return [(p, q) for p in range(L) for q in range(p + 1, L) if d[p] > d[q]]


def degpsi(adj, s, d):
    return sum(cdeg(adj, s[p], s[q]) for (p, q) in inv_pairs(d))


def ncc(s, d):
    return sum(1 for (p, q) in inv_pairs(d) if s[p] > 0 and s[p] == s[q])


def double_cosets(adj, s, t):
    """all S_t x S_s double cosets of colour-preserving bijections s -> t (reds in order): list of dicts with the
    run-minimal representative d (strand at p goes to d[p]), delta (26 Lemma 26.2), N_d, ncc, length.
    Own enumeration: contingency tables m[R][R'] (source run R, target run R') with the run lengths as margins."""
    L = len(s)
    assert sorted(s) == sorted(t), (s, t)
    rs, rt = runs(s), runs(t)
    reds_s = [p for p in range(L) if s[p] < 0]
    reds_t = [p for p in range(L) if t[p] < 0]
    assert [s[p] for p in reds_s] == [t[p] for p in reds_t]
    colours = sorted(set(c for c in s if c > 0))
    per_colour = []
    for c in colours:
        R = [(p0, ln) for (cc, p0, ln) in rs if cc == c]
        Rp = [(p0, ln) for (cc, p0, ln) in rt if cc == c]
        tabs = []

        def rec(i, colrem, acc):
            if i == len(R):
                if all(x == 0 for x in colrem):
                    tabs.append([row[:] for row in acc])
                return
            n = R[i][1]

            def rows(j, rem, row):
                if j == len(Rp):
                    if rem == 0:
                        yield row[:]
                    return
                for v in range(min(rem, colrem[j]) + 1):
                    row.append(v)
                    yield from rows(j + 1, rem - v, row)
                    row.pop()
            for row in list(rows(0, n, [])):
                rec(i + 1, [colrem[j] - row[j] for j in range(len(Rp))], acc + [row])
        rec(0, [ln for (_, ln) in Rp], [])
        per_colour.append((R, Rp, tabs))
    out = []
    for combo in itertools.product(*[pc[2] for pc in per_colour]):
        d = [None] * L
        for p, q in zip(reds_s, reds_t):
            d[p] = q
        Nd = 0
        for (R, Rp, _), tab in zip(per_colour, combo):
            # target run j receives, in order of source runs, tab[i][j] strands; source run i sends its strands in
            # order to the target runs j = 0, 1, ... (run-minimal: order-preserving in every source and target run)
            fill = [p0 for (p0, _) in Rp]
            for i, (p0, ln) in enumerate(R):
                p = p0
                for j in range(len(Rp)):
                    for _ in range(tab[i][j]):
                        d[p] = fill[j]
                        fill[j] += 1
                        p += 1
                    Nd += tab[i][j] * (tab[i][j] - 1) // 2
        delta = degpsi(adj, s, d) - Nst(s) - Nst(t) + 2 * Nd
        out.append(dict(d=tuple(d), delta=delta, Nd=Nd, ncc=ncc(s, d), len=len(inv_pairs(d))))
    out.sort(key=lambda c: (c["delta"], c["len"], c["d"]))
    return out


def inverse(d):
    di = [None] * len(d)
    for p, q in enumerate(d):
        di[q] = p
    return tuple(di)


def word_right_insertion(d):
    """a reduced word (1-based letters, first letter first) of the bijection d (strand at p goes to d[p]),
    built by moving, for target = L-1 down to 0, the strand with that target rightwards to its place.
    (Deliberately NOT front 35's bubble sort.)"""
    L = len(d)
    arr = list(range(L))
    word = []
    for target in range(L - 1, -1, -1):
        src = d.index(target)
        p = arr.index(src)
        while p < target:
            arr[p], arr[p + 1] = arr[p + 1], arr[p]
            word.append(p + 1)
            p += 1
    assert all(d[arr[q]] == q for q in range(L))
    assert len(word) == len(inv_pairs(d))
    return word


def word_bubble(d):
    arr = list(range(len(d)))
    word = []
    done = False
    while not done:
        done = True
        for i in range(len(arr) - 1):
            if d[arr[i]] > d[arr[i + 1]]:
                arr[i], arr[i + 1] = arr[i + 1], arr[i]
                word.append(i + 1)
                done = False
    return word


def state_after(s, word):
    s = list(s)
    for i in word:
        s[i - 1], s[i] = s[i], s[i - 1]
    return tuple(s)


def block_rev(t, d, s):
    """bijection of t: inside every run of t reverse the order of the blocks (strands coming from one run of s),
    keeping the order inside a block (32 §2's w^U, written from its definition)"""
    ro = run_of(s)
    di = inverse(d)
    w = list(range(len(t)))
    for (c, p0, ln) in runs(t):
        blocks = []
        for q in range(p0, p0 + ln):
            src = ro[di[q]]
            if blocks and blocks[-1][0] == src:
                blocks[-1][1].append(q)
            else:
                blocks.append((src, [q]))
        assert len({b[0] for b in blocks}) == len(blocks)
        pos = p0
        for _, b in reversed(blocks):
            for q in b:
                w[q] = pos
                pos += 1
    return tuple(w)


# ----------------------------------------------------------------------------------------------- the representation
class Poly:
    """polynomials in y_0..y_{L-1} over QQ (parameters 1) or over QQ[params] / Frac(QQ[params]) (keep=True)."""

    def __init__(self, ct, L, keep=False, frac=False):
        from sage.all import QQ, PolynomialRing
        self.ct = ct
        self.adj = dynkin_adj(ct)
        n = ct[1]
        self.L = L
        self.keep = keep
        self.frac = bool(keep and frac)
        self.pnames = ["r_%d" % c for c in range(1, n + 1)] + ["u_%d" % c for c in range(1, n + 1)] + \
            sorted("t_%d_%d" % e for e in self.adj)
        if keep:
            B = PolynomialRing(QQ, self.pnames)
            self.B = B.fraction_field() if frac else B
            self.par = {nm: self.B(B(nm)) for nm in self.pnames}
        else:
            self.B = QQ
            self.par = {nm: QQ(1) for nm in self.pnames}
        self.R = PolynomialRing(self.B, ["y%d" % p for p in range(L)])
        self.y = list(self.R.gens())
        self.swaps = []
        for j in range(L - 1):
            im = list(self.y)
            im[j], im[j + 1] = im[j + 1], im[j]
            self.swaps.append(im)

    def r(self, c):
        return self.par["r_%d" % c]

    def Q(self, a, b, j):
        """bigon of the pair (a left at j, b right at j+1) in the variables y_j, y_{j+1}"""
        y = self.y
        if a > 0 and b > 0:
            if a != b and (a, b) in self.adj:
                return self.par["t_%d_%d" % (a, b)] * y[j] + self.par["t_%d_%d" % (b, a)] * y[j + 1]
            return 1
        if a > 0 > b:
            return self.par["u_%d" % a] * y[j] if a == -b else 1
        if b > 0 > a:
            return self.par["u_%d" % b] * y[j + 1] if b == -a else 1
        return 1

    @staticmethod
    def key(a):
        return 10 ** 6 if a < 0 else a

    def swap(self, f, j):
        return f(self.swaps[j])

    def dd(self, f, j):
        """divided difference (f - s_j f)/(y_j - y_{j+1}), exact"""
        if self.frac:
            return self._dd_monomial(f, j)
        num = f - self.swap(f, j)
        if num == 0:
            return self.R(0)
        q, rem = num.quo_rem(self.y[j] - self.y[j + 1])
        assert rem == 0
        return q

    def _dd_monomial(self, f, j):
        """divided difference monomial by monomial (for coefficient fields where Singular's division is unavailable):
        (y_j^a y_{j+1}^b - y_j^b y_{j+1}^a)/(y_j - y_{j+1}) = sign * (y_j y_{j+1})^min * sum_{k<|a-b|} y_j^{|a-b|-1-k} y_{j+1}^k"""
        out = defaultdict(lambda: self.B(0))
        for e, c in f.dict().items():
            e = list(e)
            a, b = e[j], e[j + 1]
            if a == b:
                continue
            m, n, sg = (b, a - b, 1) if a > b else (a, b - a, -1)
            for k in range(n):
                ee = list(e)
                ee[j] = m + n - 1 - k
                ee[j + 1] = m + k
                out[tuple(ee)] += sg * c
        return self.R({k: v for k, v in out.items() if v})

    def letter(self, f, s, i):
        """f . psi_i at the state s (i 1-based): (polynomial, target state)"""
        j = i - 1
        a, b = s[j], s[j + 1]
        t = list(s)
        t[j], t[j + 1] = b, a
        t = tuple(t)
        if a > 0 and a == b:
            return self.r(a) * self.dd(f, j), t
        if self.key(a) < self.key(b):
            return self.swap(f, j), t
        return self.Q(b, a, j) * self.swap(f, j), t

    def word(self, f, s, w):
        for i in w:
            f, s = self.letter(f, s, i)
        return f, s

    def gidem(self, f, s):
        """f . g_s, g_s = product over the runs of the stored divided-power idempotents, without r (see docstring)"""
        for (c, p0, ln) in runs(s):
            if ln == 1:
                continue
            if ln == 2:
                f = self.dd(self.y[p0] * f, p0)
            elif ln == 3:
                f = self.y[p0] ** 2 * self.y[p0 + 1] * f
                f = self.dd(f, p0)
                f = self.dd(f, p0 + 1)
                f = self.dd(f, p0)
            else:
                raise NotImplementedError(ln)
        return f

    def dotpos(self, s):
        cnt = Counter()
        out = {}
        for p, a in enumerate(s):
            if a > 0:
                cnt[a] += 1
                out["x_%d_%d" % (a, cnt[a])] = p
        return out

    def json_element(self, s, terms):
        """the stored klrw element (json terms: coefficient * parameters * dots of the LEFT state s, then the word)
        as a function on polynomials of V_s"""
        dp = self.dotpos(s)
        prepared = []
        for tm in terms:
            c = self.B(Fraction(tm["coeff"]).numerator) / self.B(Fraction(tm["coeff"]).denominator)
            if self.keep:
                for nm, e in tm.get("laurent", {}).items():
                    c *= self.par[nm] ** int(e)
            mono = self.R(1)
            for nm, e in tm["dots"].items():
                mono *= self.y[dp[nm]] ** int(e)
            t = state_after(s, tm["word"])
            assert fmt(t) == tm["right_state"].replace("V", ""), (fmt(t), tm["right_state"])
            prepared.append((c, mono, tuple(tm["word"])))

        def app(f):
            acc = self.R(0)
            for c, mono, w in prepared:
                g, _ = self.word(c * mono * f, s, w)
                acc += g
            return acc
        return app

    def pushpull(self, s, t, d, word=None, with_g=True):
        """Phi_D = g_s psi_d psi_{w^t} g_t as a function on V_s (word for psi_d: right insertion unless given)"""
        wd = list(word) if word is not None else word_right_insertion(d)
        assert state_after(s, wd) == t
        wt = block_rev(t, d, s)
        ww = word_right_insertion(wt)
        assert state_after(t, ww) == t

        def app(f):
            if with_g:
                f = self.gidem(f, s)
            f, _ = self.word(f, s, wd)
            f, _ = self.word(f, t, ww)
            if with_g:
                f = self.gidem(f, t)
            return f
        return app

    def is_const(self, f):
        """f a constant (no y)?  return it (in B) or None"""
        if f == 0:
            return self.B(0)
        if f.degree() == 0:
            return f.constant_coefficient()
        return None


def run_symmetric_tests(P, s, nrand=3, deg=3, seed=1):
    """test polynomials in M_s (symmetric in every run of s): 1, the run sums / singleton variables, a few random
    combinations of products of elementary symmetric polynomials of the runs, up to degree deg"""
    import random
    rnd = random.Random(seed)
    y = P.y
    gens = []           # elementary symmetric polynomials of the runs, and singleton variables
    for (c, p0, ln) in runs(s):
        vs = [y[p] for p in range(p0, p0 + ln)]
        for k in range(1, ln + 1):
            e = sum(P.R.prod(cmb) for cmb in itertools.combinations(vs, k))
            gens.append((e, k))
    tests = [P.R(1)]
    tests += [g for g, k in gens if k == 1][:6]
    for _ in range(nrand):
        f = P.R(0)
        for _ in range(6):
            m = P.R(rnd.randint(-3, 3))
            dg = 0
            while dg < deg:
                g, k = rnd.choice(gens)
                if dg + k > deg:
                    break
                m *= g
                dg += k
            f += m
        tests.append(f)
    return tests


# ----------------------------------------------------------------------------------------------- stored data
class Case:
    def __init__(self, case, parts=True):
        self.case = case
        self.ct = CTYPE[case]
        self.adj = dynkin_adj(self.ct)
        T = jload(os.path.join(CK, "26_data", "terms_%s.json" % case))
        self.types = T["types"]
        self.nT = len(self.types)
        self.whole = [bool(t["member"]) for t in self.types]
        self.nW = sum(self.whole)
        self.state = [parse(t["member"]) if t["member"] else None for t in self.types]
        C = jload(os.path.join(CK, "26_data", "canon_%s.json" % case))
        for k, x in enumerate(C["new"]):
            U = self.nW + k
            assert {parse(a): b for a, b in x["combination"]} == {parse(a): b for a, b in self.types[U]["combination"]}
            self.state[U] = parse(x["source"])
        self.L = len(self.state[0])
        self.P0 = None
        if parts:
            dn, M = PARTS[case]
            self.P0 = pickle.load(open(os.path.join(SCRATCH, dn, "%s_part_0_of_%d.pkl" % (case, M)), "rb"))
            self.P0.pop("products", None)
            for U in range(self.nT):
                assert parse(self.P0["states"][U]) == self.state[U]
