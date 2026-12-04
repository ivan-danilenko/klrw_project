"""
R38 (referee of front 38) -- own library.  Imports nothing from 38_*, R32_*, R37_*, 26_*, 32_*, 35_*, 37_* (klrw only
through alg.py, in the validation script).  Written from CONVENTIONS.md §§3-5 and 01 Def. A.2.

States: tuples of ints, black colour c > 0, red strand W_k = -k.  Positions 0-based.
Crossing degrees (README / 26 §1): -2 equal black, +1 adjacent black or (k, W_k), 0 otherwise.

Polynomial representation, RIGHT action (CONVENTIONS §5), colours ordered 1 < 2 < ... < W (reds last):
    f.x_p = y_p f
    f.psi_j = r_c (f - f^{(j j+1)}) / (y_j - y_{j+1})       both strands black of colour c
            = f^{(j j+1)}                                   key(left) < key(right)
            = Q_{b a}(y_j, y_{j+1}) f^{(j j+1)}             key(left) > key(right); (b, a) = TARGET pair
    Q_{ba}(u, v) = t_ba u + t_ab v (a ~ b black), u_k u (b black k, a red W_k), u_k v (b red W_k, a black k), else 1.
Substitution: f^pi(y) = f(y_{pi(0)}, ..., y_{pi(n-1)});  (f^pi)^sigma = f^{sigma o pi}.
An operator is f |-> sum_pi c_pi f^pi.  "First A then B": coefficient of sigma o pi is (a_pi)^sigma * b_sigma.

NUMERIC evaluation (exact, fractions.Fraction): the operator of a product of generators is evaluated at a point P
by processing the generators from the LAST to the FIRST: if B = sum_sigma b_sigma f^sigma is the operator of the
suffix and the next generator (to the left) has terms {eps: l_eps(y)}, the new coefficient of sigma o eps is
l_eps(P o sigma) * b_sigma(P), where (P o sigma)_q = P[sigma(q)].  So only values at permuted copies of P occur.

Generators: ('x', p) a dot on the strand at position p of the current state; ('psi', j) the crossing of positions
j, j+1 (0-based) of the current state.  An element is a list of (scalar, [generators]).
"""
import itertools
import random
from fractions import Fraction
from collections import defaultdict

# ------------------------------------------------------------------------------------------------ root data


def dynkin_edges(typ, n):
    if typ == "A":
        E = [(i, i + 1) for i in range(1, n)]
    elif typ == "D":
        E = [(i, i + 1) for i in range(1, n - 1)] + [(n - 2, n)]
    elif typ == "E":
        E = [(1, 3), (3, 4), (4, 5), (5, 6), (2, 4)] + ([(6, 7)] if n >= 7 else []) + ([(7, 8)] if n >= 8 else [])
    else:
        raise ValueError(typ)
    return E


def cartan(typ, n):
    C = [[0] * n for _ in range(n)]
    for i in range(n):
        C[i][i] = 2
    for a, b in dynkin_edges(typ, n):
        C[a - 1][b - 1] = C[b - 1][a - 1] = -1
    return C


def solve_frac(C, rhs):
    """C x = rhs over Q (Gauss)"""
    n = len(C)
    M = [[Fraction(C[i][j]) for j in range(n)] + [Fraction(rhs[i])] for i in range(n)]
    for col in range(n):
        piv = next(i for i in range(col, n) if M[i][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        for i in range(n):
            if i != col and M[i][col] != 0:
                f = M[i][col] / M[col][col]
                M[i] = [a - f * b for a, b in zip(M[i], M[col])]
    return [M[i][n] / M[i][i] for i in range(n)]


class Case:
    """(type, rank, k, k*): content omega_k + omega_{k*} in simple roots (C^{-1}(e_k + e_k*)); the left red W_k."""

    def __init__(self, typ, n, k, ks):
        self.typ, self.n, self.k, self.ks = typ, n, k, ks
        self.C = cartan(typ, n)
        rhs = [0] * n
        rhs[k - 1] += 1
        rhs[ks - 1] += 1
        x = solve_frac(self.C, rhs)
        assert all(v.denominator == 1 and v >= 0 for v in x), x
        self.content = {c + 1: int(v) for c, v in enumerate(x) if v}
        self.adj = set()
        for a, b in dynkin_edges(typ, n):
            self.adj.add((a, b))
            self.adj.add((b, a))
        self.reds = (-k, -ks)

    def cdeg(self, a, b):
        return cdeg(self.adj, a, b)


CASES = {"A3_w2": ("A", 3, 2, 2), "A4_w2": ("A", 4, 2, 3), "A5_w2": ("A", 5, 2, 4), "D4_w1": ("D", 4, 1, 1),
         "D5_w1": ("D", 5, 1, 1), "D6_w1": ("D", 6, 1, 1), "A5_w3": ("A", 5, 3, 3), "A6_w3": ("A", 6, 3, 4),
         "A7_w4": ("A", 7, 4, 4), "D5_w5": ("D", 5, 5, 4), "D6_w6": ("D", 6, 6, 6), "E6_w1": ("E", 6, 1, 6),
         "A8_w4": ("A", 8, 4, 5), "A9_w5": ("A", 9, 5, 5), "D7_w7": ("D", 7, 7, 6), "E7_w7": ("E", 7, 7, 7),
         "D8_w8": ("D", 8, 8, 8), "A10_w5": ("A", 10, 5, 6)}


def case(name):
    return Case(*CASES[name])


def cdeg(adj, a, b):
    if a > 0 and b > 0:
        if a == b:
            return -2
        return 1 if (a, b) in adj else 0
    if a > 0 and b < 0:
        return 1 if a == -b else 0
    if a < 0 and b > 0:
        return 1 if b == -a else 0
    return 0


def parse(text):
    return tuple(-int(t[1:]) if t[0] == "W" else int(t) for t in text.replace("V", "").split())


def text(s):
    return " ".join(("W%d" % -a) if a < 0 else str(a) for a in s)


def runs(s):
    """[(colour, start, length)] maximal blocks of equal BLACK letters (reds are not runs)"""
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


def runid(s):
    out = {}
    for k, (c, p0, ln) in enumerate(runs(s)):
        for p in range(p0, p0 + ln):
            out[p] = k
    return out


def Nst(s):
    return sum(ln * (ln - 1) // 2 for (_, _, ln) in runs(s))


def degpsi(adj, s, w):
    n = len(s)
    return sum(cdeg(adj, s[p], s[q]) for p in range(n) for q in range(p + 1, n) if w[p] > w[q])


# ------------------------------------------------------------------------------------------------ double cosets
def bijections(s, t):
    """all colour-preserving bijections s -> t, reds in order (tuples w, w[p] = target position)"""
    cols = sorted(set(a for a in s if a > 0))
    ps = {c: [p for p, a in enumerate(s) if a == c] for c in cols}
    pt = {c: [p for p, a in enumerate(t) if a == c] for c in cols}
    base = [None] * len(s)
    for a, b in zip([p for p, x in enumerate(s) if x < 0], [p for p, x in enumerate(t) if x < 0]):
        base[a] = b
    for combo in itertools.product(*[itertools.permutations(pt[c]) for c in cols]):
        w = list(base)
        for c, img in zip(cols, combo):
            for p, q in zip(ps[c], img):
                w[p] = q
        yield tuple(w)


def run_minimal_of(s, t, w):
    """the run-minimal element of S_t w S_s, computed by SORTING (independent of the contingency construction):
    repeat (sort the images inside every source run; sort the preimages inside every target run) until stable"""
    w = list(w)
    rs, rt = runs(s), runs(t)
    while True:
        old = list(w)
        for (_, p0, ln) in rs:
            imgs = sorted(w[p] for p in range(p0, p0 + ln))
            for p, q in zip(range(p0, p0 + ln), imgs):
                w[p] = q
        inv = {q: p for p, q in enumerate(w)}
        for (_, q0, ln) in rt:
            pre = sorted(inv[q] for q in range(q0, q0 + ln))
            for q, p in zip(range(q0, q0 + ln), pre):
                w[p] = q
        if w == old:
            return tuple(w)


def contingency(rows, cols):
    """all non-negative integer matrices with the given row and column sums (tuples of tuples)"""
    out = []

    def rec(i, rem, acc):
        if i == len(rows):
            if all(x == 0 for x in rem):
                out.append(tuple(acc))
            return

        def comp(j, left, row):
            if j == len(cols):
                if left == 0:
                    yield tuple(row)
                return
            for x in range(min(left, rem[j]) + 1):
                yield from comp(j + 1, left - x, row + [x])
        for row in comp(0, rows[i], []):
            rec(i + 1, [a - b for a, b in zip(rem, row)], acc + [row])
    rec(0, list(cols), [])
    return out


def colour_choices(s, t, c):
    """for colour c: list of (matrix, partial map {source position: target position}) of the run-minimal elements;
    rows = source runs of colour c (left to right), cols = target runs of colour c"""
    rs = [(p0, ln) for (cc, p0, ln) in runs(s) if cc == c]
    rt = [(q0, ln) for (cc, q0, ln) in runs(t) if cc == c]
    out = []
    for m in contingency([ln for _, ln in rs], [ln for _, ln in rt]):
        dm = {}
        fill = [0] * len(rt)               # strands already placed in each target run
        for i, (p0, ln) in enumerate(rs):
            k = 0
            for j, (q0, _) in enumerate(rt):
                for _ in range(m[i][j]):
                    dm[p0 + k] = q0 + fill[j]
                    fill[j] += 1
                    k += 1
        out.append((m, dm))
    return out


def double_cosets(adj, s, t):
    """all double cosets s -> t: list of dicts (d run-minimal, delta, Nd)"""
    cols = sorted(set(a for a in s if a > 0))
    ch = [colour_choices(s, t, c) for c in cols]
    reds = list(zip([p for p, x in enumerate(s) if x < 0], [p for p, x in enumerate(t) if x < 0]))
    Ns, Nt = Nst(s), Nst(t)
    out = []
    for combo in itertools.product(*ch):
        d = [None] * len(s)
        for a, b in reds:
            d[a] = b
        Nd = 0
        for m, dm in combo:
            for p, q in dm.items():
                d[p] = q
            Nd += sum(x * (x - 1) // 2 for row in m for x in row)
        d = tuple(d)
        out.append(dict(d=d, delta=degpsi(adj, s, d) - Ns - Nt + 2 * Nd, Nd=Nd))
    return out


class LowDelta:
    """enumerate the double cosets s -> t with delta <= bound by a tree dynamic programme over the Dynkin diagram:
    delta = sum_c u_c(x_c) + sum_{c ~ c'} p_{cc'}(x_c, x_c') - N_s - N_t (non-adjacent colours do not interact; reds
    are fixed in order, so red-black crossings are unary).  Independent of `double_cosets` (cross-checked)."""

    def __init__(self, cs, s, t):
        import numpy as np
        self.np = np
        self.s, self.t = s, t
        adj = cs.adj
        self.cols = sorted(set(a for a in s if a > 0))
        self.ch = {c: colour_choices(s, t, c) for c in self.cols}
        reds = list(zip([p for p, x in enumerate(s) if x < 0], [p for p, x in enumerate(t) if x < 0]))
        self.const = -Nst(s) - Nst(t)
        self.pos = {c: [p for p, a in enumerate(s) if a == c] for c in self.cols}
        self.img = {c: np.array([[dm[p] for p in self.pos[c]] for (_, dm) in self.ch[c]], dtype=np.int64)
                    for c in self.cols}
        self.u = {}
        for c in self.cols:
            P = np.array(self.pos[c])
            I = self.img[c]
            # same-colour inversions
            inv = np.zeros(len(I), dtype=np.int64)
            m = len(P)
            for i in range(m):
                for j in range(i + 1, m):
                    inv += (I[:, i] > I[:, j])
            Nd = np.array([sum(x * (x - 1) // 2 for row in mm for x in row) for (mm, _) in self.ch[c]])
            red = np.zeros(len(I), dtype=np.int64)
            for (a, b) in reds:
                if cdeg(adj, c, s[a]) == 1:
                    for i in range(m):
                        red += ((P[i] - a) * (I[:, i] - b) < 0)
            self.u[c] = -2 * inv + 2 * Nd + red
        self.pair = {}
        for c in self.cols:
            for c2 in self.cols:
                if (c, c2) in adj and c < c2:
                    P1, P2 = self.pos[c], self.pos[c2]
                    I1, I2 = self.img[c], self.img[c2]
                    M = np.zeros((len(I1), len(I2)), dtype=np.int64)
                    for i, p in enumerate(P1):
                        for j, q in enumerate(P2):
                            sgn = 1 if p < q else -1
                            # inverted iff (p - q)(d(p) - d(q)) < 0
                            M += ((I1[:, i][:, None] - I2[:, j][None, :]) * (p - q) < 0)
                    self.pair[(c, c2)] = M
                    self.pair[(c2, c)] = M.T
        # tree: root = first colour; parent-first order (BFS)
        nb = {c: [c2 for c2 in self.cols if (c, c2) in adj] for c in self.cols}
        self.order, self.parent = [], {}
        seen = set()
        for root in self.cols:
            if root in seen:
                continue
            seen.add(root)
            self.parent[root] = None
            q = [root]
            while q:
                c = q.pop(0)
                self.order.append(c)
                for c2 in nb[c]:
                    if c2 not in seen:
                        seen.add(c2)
                        self.parent[c2] = c
                        q.append(c2)
        self.children = {c: [c2 for c2 in self.cols if self.parent.get(c2) == c] for c in self.cols}
        # best[c][x] = min cost of the subtree of c given x_c (unary + pairs inside the subtree)
        self.best = {}
        for c in reversed(self.order):
            b = self.u[c].copy()
            for ch in self.children[c]:
                b = b + (self.pair[(c, ch)] + self.best[ch][None, :]).min(axis=1)
            self.best[c] = b
        self.roots = [c for c in self.order if self.parent[c] is None]

    def enumerate(self, bound, limit=None):
        """all assignments (dict colour -> choice index) with delta <= bound (at most `limit` of them if given)"""
        np = self.np
        order = self.order
        out = []
        idx = {c: i for i, c in enumerate(order)}

        def lower_rest(assign, k):
            # sum over unassigned subtree roots r (order index >= k) whose parent is assigned (or None) of min cost
            lb = 0
            for c in order[k:]:
                par = self.parent[c]
                if par is None:
                    lb += int(self.best[c].min())
                elif par in assign:
                    lb += int((self.pair[(par, c)][assign[par]] + self.best[c]).min())
            return lb

        def rec(k, assign, cost):
            if limit is not None and len(out) >= limit:
                return
            if k == len(order):
                out.append(dict(assign))
                return
            c = order[k]
            par = self.parent[c]
            base = self.u[c] + (self.pair[(par, c)][assign[par]] if par is not None else 0)
            # the rest after choosing c: subtrees hanging from assigned nodes other than c's children are unchanged
            for x in np.argsort(base + self.best[c] - self.u[c], kind="stable"):
                x = int(x)
                assign[c] = x
                lb = lower_rest(assign, k + 1)
                if cost + int(base[x]) + lb + self.const > bound:
                    del assign[c]
                    # sorted by base + subtree best: later x cannot do better for c's subtree, but other subtrees
                    # are independent of x only if c has no influence on them -- keep scanning to stay exact
                    continue
                rec(k + 1, assign, cost + int(base[x]))
                del assign[c]
        rec(0, {}, 0)
        return out

    def d_of(self, assign):
        d = [None] * len(self.s)
        for a, b in zip([p for p, x in enumerate(self.s) if x < 0], [p for p, x in enumerate(self.t) if x < 0]):
            d[a] = b
        for c in self.cols:
            for p, q in self.ch[c][assign[c]][1].items():
                d[p] = q
        return tuple(d)

    def delta_of(self, assign):
        tot = self.const
        for c in self.cols:
            tot += int(self.u[c][assign[c]])
            par = self.parent[c]
            if par is not None:
                tot += int(self.pair[(par, c)][assign[par]][assign[c]])
        return tot


def is_identity_coset(s, d):
    """d run-minimal self-bijection of s lies in S_s iff d = id"""
    return all(d[p] == p for p in range(len(d)))


# ------------------------------------------------------------------------------------------------ Bruhat order
def bruhat_leq(u, w):
    """u <= w in S_n (one-line notation, u[p] = image of p): u <= w iff for all i, k:
    #{p <= i : u(p) >= k} <= #{p <= i : w(p) >= k}  (Bjorner-Brenti Thm 2.1.5)"""
    n = len(u)
    cu = [0] * (n + 1)
    cw = [0] * (n + 1)
    for i in range(n):
        for k in range(u[i] + 1):
            cu[k] += 1
        for k in range(w[i] + 1):
            cw[k] += 1
        for k in range(n):
            if cu[k] > cw[k]:
                return False
    return True


def length(w):
    n = len(w)
    return sum(1 for p in range(n) for q in range(p + 1, n) if w[p] > w[q])


# ------------------------------------------------------------------------------------------------ words
def bubble_word(w):
    """reduced word (0-based crossing indices, first letter first) of the bijection w (strand at p ends at w[p])"""
    arr = list(range(len(w)))       # arr[i] = source strand now at position i
    word = []
    changed = True
    while changed:
        changed = False
        for i in range(len(arr) - 1):
            if w[arr[i]] > w[arr[i + 1]]:
                arr[i], arr[i + 1] = arr[i + 1], arr[i]
                word.append(i)
                changed = True
    return word


def right_insert_word(w):
    """another reduced word: place the strands from the right end, the one with the largest target first"""
    n = len(w)
    arr = list(range(n))
    word = []
    for tgt in range(n - 1, -1, -1):
        p = arr.index(w.index(tgt))
        while p < tgt:
            arr[p], arr[p + 1] = arr[p + 1], arr[p]
            word.append(p)
            p += 1
    return word


def word_perm(n, word):
    """the bijection of a word (0-based letters): strand at p ends at pi[p]"""
    arr = list(range(n))
    for j in word:
        arr[j], arr[j + 1] = arr[j + 1], arr[j]
    pi = [None] * n
    for pos, strand in enumerate(arr):
        pi[strand] = pos
    return tuple(pi)


def apply_word(s, word):
    s = list(s)
    for j in word:
        s[j], s[j + 1] = s[j + 1], s[j]
    return tuple(s)


def block_reversal(s, t, d):
    """w^t: inside every run of t reverse the order of the blocks (strands from one source run), keep the order inside
    a block; returns the bijection of t (strand at q goes to w[q])"""
    rid = runid(s)
    dinv = {q: p for p, q in enumerate(d)}
    w = list(range(len(t)))
    for (c, q0, ln) in runs(t):
        blocks = []
        for q in range(q0, q0 + ln):
            r = rid[dinv[q]]
            if blocks and blocks[-1][0] == r:
                blocks[-1][1].append(q)
            else:
                blocks.append([r, [q]])
        pos = q0
        for _, b in reversed(blocks):
            for q in b:
                w[q] = pos
                pos += 1
    return tuple(w)


# ------------------------------------------------------------------------------------------------ parameters, points
class Params:
    def __init__(self, cs, rnd=None, ones=False):
        n = cs.n
        self.r, self.u, self.t = {}, {}, {}
        for c in range(1, n + 1):
            self.r[c] = Fraction(1) if ones else rnd_nonzero(rnd)
            self.u[c] = Fraction(1) if ones else rnd_nonzero(rnd)
        for (a, b) in cs.adj:
            self.t[(a, b)] = Fraction(1) if ones else rnd_nonzero(rnd)
        self.adj = cs.adj

    def Q(self, b, a, yl, yr):
        """bigon of the TARGET pair (b left, a right) at the variables (yl, yr)"""
        if b > 0 and a > 0:
            if b != a and (b, a) in self.adj:
                return self.t[(b, a)] * yl + self.t[(a, b)] * yr
            return Fraction(1)
        if b > 0 and a < 0:
            return self.u[b] * yl if b == -a else Fraction(1)
        if b < 0 and a > 0:
            return self.u[a] * yr if a == -b else Fraction(1)
        return Fraction(1)


def rnd_nonzero(rnd):
    while True:
        v = Fraction(rnd.randint(-9, 9), rnd.randint(1, 5))
        if v:
            return v


def key(a):
    return 10 ** 9 if a < 0 else a


def rand_point(n, rnd, lo=1, hi=10 ** 6):
    vals = rnd.sample(range(lo, hi), n)
    return [Fraction(v) for v in vals]


# ------------------------------------------------------------------------------------------------ numeric operators
def states_along(s, gens):
    out = [s]
    for g in gens:
        if g[0] == "psi":
            s = apply_word(s, [g[1]])
        out.append(s)
    return out


def op_at(s, gens, P, par, scalar=Fraction(1)):
    """the operator of the product of generators (first gens[0]) starting at state s, evaluated at the point P:
    dict pi -> value"""
    n = len(s)
    sts = states_along(s, gens)
    ident = tuple(range(n))
    cur = {ident: Fraction(scalar)}
    for idx in range(len(gens) - 1, -1, -1):
        g = gens[idx]
        st = sts[idx]
        new = defaultdict(Fraction)
        if g[0] == "x":
            p = g[1]
            for sg, v in cur.items():
                new[sg] += P[sg[p]] * v
        else:
            j = g[1]
            a, b = st[j], st[j + 1]
            assert not (a < 0 and b < 0), "two reds cross"
            for sg, v in cur.items():
                yj, yj1 = P[sg[j]], P[sg[j + 1]]
                ssw = list(sg)
                ssw[j], ssw[j + 1] = sg[j + 1], sg[j]
                ssw = tuple(ssw)
                if a > 0 and a == b:
                    cf = par.r[a] / (yj - yj1)
                    new[sg] += cf * v
                    new[ssw] -= cf * v
                elif key(a) < key(b):
                    new[ssw] += v
                else:
                    new[ssw] += par.Q(b, a, yj, yj1) * v
        cur = {k: v for k, v in new.items() if v}
    return cur


def classes(s, op):
    """operator on M_s (inputs symmetric in the runs of s): coefficients summed over pi S_s; representative: images
    sorted inside every source run"""
    rr = [list(range(p0, p0 + ln)) for (_, p0, ln) in runs(s) if ln > 1]
    if not rr:
        return dict(op)
    out = defaultdict(Fraction)
    for pi, v in op.items():
        rep = list(pi)
        for R in rr:
            for p, q in zip(R, sorted(pi[p] for p in R)):
                rep[p] = q
        out[tuple(rep)] += v
    return {k: v for k, v in out.items() if v}


def class_rep(s, pi):
    rep = list(pi)
    for (_, p0, ln) in runs(s):
        R = list(range(p0, p0 + ln))
        for p, q in zip(R, sorted(pi[p] for p in R)):
            rep[p] = q
    return tuple(rep)


def run_idempotent(s, par):
    """g_s = prod over runs of r_c^{-k(k-1)/2} x^{staircase} psi_{w_0} (dots first); returns (scalar, gens).
    k = 2: r^-1 x_i psi_i; k = 3: r^-3 x_i^2 x_{i+1} psi_i psi_{i+1} psi_i (26 §4's first candidate)"""
    sc = Fraction(1)
    gens = []
    for (c, p0, ln) in runs(s):
        if ln < 2:
            continue
        sc /= par.r[c] ** (ln * (ln - 1) // 2)
        for i in range(ln - 1):
            gens += [("x", p0 + i)] * (ln - 1 - i)
        # psi_{w_0} on the run: bubble word of the reversal
        rev = list(range(len(s)))
        for i in range(ln):
            rev[p0 + i] = p0 + ln - 1 - i
        gens += [("psi", j) for j in bubble_word(rev)]
    return sc, gens


def pushpull_gens(s, t, d, par, word_d=None, left_g=True, right_g=True, omit_w=False):
    """Phi_D = g_s psi_d psi_{w^t} g_t: (scalar, gens)"""
    sc = Fraction(1)
    gens = []
    if left_g:
        a, g = run_idempotent(s, par)
        sc *= a
        gens += g
    wd = bubble_word(d) if word_d is None else word_d
    assert word_perm(len(s), wd) == tuple(d), "word is not a word of d"
    assert apply_word(s, wd) == t
    gens += [("psi", j) for j in wd]
    if not omit_w:
        w = block_reversal(s, t, d)
        gens += [("psi", j) for j in bubble_word(w)]
    if right_g:
        a, g = run_idempotent(t, par)
        sc *= a
        gens += g
    return sc, gens


def top_value(s, d, P, par):
    """top(d) of 38 Lemma 38.0(b) at P (variables of the target): prod over inverted pairs p < q of
    r_c/(y_d(p) - y_d(q)) (same colour), 1 (key(s_p) < key(s_q)), Q_{s_q s_p}(y_d(q), y_d(p)) otherwise"""
    n = len(s)
    out = Fraction(1)
    for p in range(n):
        for q in range(p + 1, n):
            if d[p] > d[q]:
                a, b = s[p], s[q]
                if a > 0 and a == b:
                    out *= par.r[a] / (P[d[p]] - P[d[q]])
                elif key(a) > key(b):
                    out *= par.Q(b, a, P[d[q]], P[d[p]])
    return out


def eK_rf_value(s, t, d, P, par):
    """(e_K, r^{f_t}) at P: pairs p < q in one run of t from different blocks (source runs)"""
    rid = runid(s)
    dinv = {q: p for p, q in enumerate(d)}
    e, rf = Fraction(1), Fraction(1)
    for (c, q0, ln) in runs(t):
        for p in range(q0, q0 + ln):
            for q in range(p + 1, q0 + ln):
                if rid[dinv[p]] != rid[dinv[q]]:
                    e *= (P[p] - P[q])
                    rf *= par.r[c]
    return e, rf


def ncc(s, d):
    n = len(s)
    return sum(1 for p in range(n) for q in range(p + 1, n) if s[p] > 0 and s[p] == s[q] and d[p] > d[q])


def frac_rank(rows):
    """rank of a list of rows of Fractions (Gauss)"""
    M = [list(r) for r in rows]
    rk = 0
    ncol = len(M[0]) if M else 0
    for col in range(ncol):
        piv = next((i for i in range(rk, len(M)) if M[i][col] != 0), None)
        if piv is None:
            continue
        M[rk], M[piv] = M[piv], M[rk]
        pv = M[rk][col]
        for i in range(len(M)):
            if i != rk and M[i][col] != 0:
                f = M[i][col] / pv
                M[i] = [a - f * b for a, b in zip(M[i], M[rk])]
        rk += 1
    return rk


def modp_rank(rows, prime=2147483647):
    """rank modulo a large prime of integer/fraction rows (a lower bound for the rank over Q when denominators are
    prime to p)"""
    M = []
    for r in rows:
        M.append([(Fraction(x).numerator * pow(Fraction(x).denominator, prime - 2, prime)) % prime for x in r])
    rk = 0
    ncol = len(M[0]) if M else 0
    for col in range(ncol):
        piv = next((i for i in range(rk, len(M)) if M[i][col] != 0), None)
        if piv is None:
            continue
        M[rk], M[piv] = M[piv], M[rk]
        inv = pow(M[rk][col], prime - 2, prime)
        M[rk] = [(x * inv) % prime for x in M[rk]]
        for i in range(len(M)):
            if i != rk and M[i][col] != 0:
                f = M[i][col]
                M[i] = [(a - f * b) % prime for a, b in zip(M[i], M[rk])]
        rk += 1
    return rk


# ------------------------------------------------------------------------------------------------ modular evaluation
# The same operators, evaluated modulo the prime PR (exact arithmetic in F_p).  A rank computed mod p is a LOWER bound
# for the rank over Q of the corresponding rational matrix (whenever all the rational values reduce, i.e. no
# denominator vanishes mod p -- a ZeroDivisionError is raised otherwise), so "rank mod p = number of rows" certifies
# linear independence over Q.  Equalities checked mod p at random points are evidence, as at random rational points.
PR = (1 << 61) - 1


def inv_mod(x):
    x %= PR
    if x == 0:
        raise ZeroDivisionError("zero mod p")
    return pow(x, PR - 2, PR)


class ParamsMod:
    def __init__(self, cs, rnd=None, ones=False):
        n = cs.n
        g = (lambda: 1) if ones else (lambda: rnd.randrange(2, PR - 1))
        self.r = {c: g() for c in range(1, n + 1)}
        self.u = {c: g() for c in range(1, n + 1)}
        self.t = {e: g() for e in cs.adj}
        self.adj = cs.adj

    def Q(self, b, a, yl, yr):
        if b > 0 and a > 0:
            if b != a and (b, a) in self.adj:
                return (self.t[(b, a)] * yl + self.t[(a, b)] * yr) % PR
            return 1
        if b > 0 and a < 0:
            return self.u[b] * yl % PR if b == -a else 1
        if b < 0 and a > 0:
            return self.u[a] * yr % PR if a == -b else 1
        return 1


def rand_point_mod(n, rnd):
    while True:
        P = [rnd.randrange(1, PR) for _ in range(n)]
        if len(set(P)) == n:
            return P


def op_mod(s, gens, Ps, par, scalar=1):
    """operator of the product of generators at the points Ps (list of points): dict pi -> list of values mod PR"""
    n = len(s)
    m = len(Ps)
    sts = states_along(s, gens)
    ident = tuple(range(n))
    cur = {ident: [scalar % PR] * m}
    for idx in range(len(gens) - 1, -1, -1):
        g = gens[idx]
        st = sts[idx]
        new = {}
        if g[0] == "x":
            p = g[1]
            for sg, v in cur.items():
                q = sg[p]
                new[sg] = [(P[q] * x) % PR for P, x in zip(Ps, v)]
        else:
            j = g[1]
            a, b = st[j], st[j + 1]
            assert not (a < 0 and b < 0), "two reds cross"
            same = a > 0 and a == b
            up = key(a) < key(b)
            for sg, v in cur.items():
                ssw = list(sg)
                ssw[j], ssw[j + 1] = sg[j + 1], sg[j]
                ssw = tuple(ssw)
                q0, q1 = sg[j], sg[j + 1]
                if same:
                    r = par.r[a]
                    cf = [r * inv_mod(P[q0] - P[q1]) % PR for P in Ps]
                    add = [(c * x) % PR for c, x in zip(cf, v)]
                    o = new.get(sg)
                    new[sg] = add if o is None else [(x + y) % PR for x, y in zip(o, add)]
                    o = new.get(ssw)
                    new[ssw] = [(-x) % PR for x in add] if o is None else [(x - y) % PR for x, y in zip(o, add)]
                elif up:
                    o = new.get(ssw)
                    new[ssw] = list(v) if o is None else [(x + y) % PR for x, y in zip(o, v)]
                else:
                    add = [(par.Q(b, a, P[q0], P[q1]) * x) % PR for P, x in zip(Ps, v)]
                    o = new.get(ssw)
                    new[ssw] = add if o is None else [(x + y) % PR for x, y in zip(o, add)]
        cur = {k: v for k, v in new.items() if any(v)}
    return cur


def id_component_mod(s, gens, Ps, par, scalar=1):
    """the IDENTITY-CLASS coefficient on M_s (sum of the coefficients c_kappa, kappa in the run group S_s) of the
    operator of a generator sequence from s back to s, at the points Ps -- with pruning: in the right-to-left pass a
    suffix permutation sigma (positions after gens[:idx] -> final positions) is kept only if every position j can still
    be reached, through some subword of gens[:idx] (same-colour letters optional, other letters forced), by a source
    strand p in the run of sigma(j) (necessary for sigma o eps to lie in S_s).  Validated against op_mod + classes_mod
    in R38_verify_ce.py --check-prune."""
    n = len(s)
    m = len(Ps)
    sts = states_along(s, gens)
    rid = runid(s)
    runof = [rid.get(p, ("red", p)) for p in range(n)]
    # reach[k][j] = set of source runs of strands that can be at position j after gens[:k]
    reach = [[{runof[j]} for j in range(n)]]
    for k, g in enumerate(gens):
        cur = [set(x) for x in reach[-1]]
        if g[0] == "psi":
            j = g[1]
            a, b = sts[k][j], sts[k][j + 1]
            if a > 0 and a == b:
                u = cur[j] | cur[j + 1]
                cur[j], cur[j + 1] = set(u), set(u)
            else:
                cur[j], cur[j + 1] = cur[j + 1], cur[j]
        reach.append(cur)

    def alive(sg, k):
        R = reach[k]
        return all(runof[sg[j]] in R[j] for j in range(n))
    ident = tuple(range(n))
    cur = {ident: [scalar % PR] * m}
    for idx in range(len(gens) - 1, -1, -1):
        g = gens[idx]
        st = sts[idx]
        new = {}
        if g[0] == "x":
            p = g[1]
            for sg, v in cur.items():
                q = sg[p]
                new[sg] = [(P[q] * x) % PR for P, x in zip(Ps, v)]
        else:
            j = g[1]
            a, b = st[j], st[j + 1]
            same = a > 0 and a == b
            up = key(a) < key(b)
            for sg, v in cur.items():
                ssw = list(sg)
                ssw[j], ssw[j + 1] = sg[j + 1], sg[j]
                ssw = tuple(ssw)
                q0, q1 = sg[j], sg[j + 1]
                if same:
                    r = par.r[a]
                    cf = [r * inv_mod(P[q0] - P[q1]) % PR for P in Ps]
                    add = [(c * x) % PR for c, x in zip(cf, v)]
                    o = new.get(sg)
                    new[sg] = add if o is None else [(x + y) % PR for x, y in zip(o, add)]
                    o = new.get(ssw)
                    new[ssw] = [(-x) % PR for x in add] if o is None else [(x - y) % PR for x, y in zip(o, add)]
                elif up:
                    o = new.get(ssw)
                    new[ssw] = list(v) if o is None else [(x + y) % PR for x, y in zip(o, v)]
                else:
                    add = [(par.Q(b, a, P[q0], P[q1]) * x) % PR for P, x in zip(Ps, v)]
                    o = new.get(ssw)
                    new[ssw] = add if o is None else [(x + y) % PR for x, y in zip(o, add)]
        cur = {k: v for k, v in new.items() if any(v) and alive(k, idx)}
    tot = [0] * m
    for kappa, v in cur.items():
        if all(runof[kappa[p]] == runof[p] for p in range(n)):
            tot = [(x + y) % PR for x, y in zip(tot, v)]
    return tot


def classes_mod(s, op):
    rr = [list(range(p0, p0 + ln)) for (_, p0, ln) in runs(s) if ln > 1]
    if not rr:
        return dict(op)
    out = {}
    for pi, v in op.items():
        rep = list(pi)
        for R in rr:
            for p, q in zip(R, sorted(pi[p] for p in R)):
                rep[p] = q
        rep = tuple(rep)
        o = out.get(rep)
        out[rep] = list(v) if o is None else [(x + y) % PR for x, y in zip(o, v)]
    return {k: v for k, v in out.items() if any(v)}


def idem_mod(s, par):
    """run idempotent: (scalar mod p, gens)"""
    sc = 1
    gens = []
    for (c, p0, ln) in runs(s):
        if ln < 2:
            continue
        sc = sc * pow(inv_mod(par.r[c]), ln * (ln - 1) // 2, PR) % PR
        for i in range(ln - 1):
            gens += [("x", p0 + i)] * (ln - 1 - i)
        rev = list(range(len(s)))
        for i in range(ln):
            rev[p0 + i] = p0 + ln - 1 - i
        gens += [("psi", j) for j in bubble_word(rev)]
    return sc, gens


def pushpull_mod(s, t, d, par, word_d=None, left_g=True, right_g=True, omit_w=False):
    sc = 1
    gens = []
    if left_g:
        a, g = idem_mod(s, par)
        sc = sc * a % PR
        gens += g
    wd = bubble_word(d) if word_d is None else word_d
    assert word_perm(len(s), wd) == tuple(d)
    assert apply_word(s, wd) == t
    gens += [("psi", j) for j in wd]
    if not omit_w:
        gens += [("psi", j) for j in bubble_word(block_reversal(s, t, d))]
    if right_g:
        a, g = idem_mod(t, par)
        sc = sc * a % PR
        gens += g
    return sc, gens


def top_mod(s, d, P, par, flip_same=False):
    n = len(s)
    out = 1
    for p in range(n):
        for q in range(p + 1, n):
            if d[p] > d[q]:
                a, b = s[p], s[q]
                if a > 0 and a == b:
                    out = out * par.r[a] % PR * inv_mod(P[d[p]] - P[d[q]]) % PR
                    if flip_same:
                        out = (-out) % PR
                elif key(a) > key(b):
                    out = out * par.Q(b, a, P[d[q]], P[d[p]]) % PR
    return out


def eK_rf_mod(s, t, d, P, par):
    rid = runid(s)
    dinv = {q: p for p, q in enumerate(d)}
    e, rf = 1, 1
    for (c, q0, ln) in runs(t):
        for p in range(q0, q0 + ln):
            for q in range(p + 1, q0 + ln):
                if rid[dinv[p]] != rid[dinv[q]]:
                    e = e * (P[p] - P[q]) % PR
                    rf = rf * par.r[c] % PR
    return e, rf


def coset_min_of(s, t, pi):
    """run-minimal representative of the double coset of pi (by sorting)"""
    return run_minimal_of(s, t, pi)
