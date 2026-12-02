"""
R32 (referee of 32) -- own library.  Imports nothing from 32_* / 31_* / 26_* / 23_* (only klrw through alg.py where a
script says so).  Everything here is written from the definitions:

  * 01 Def. A.2 (polynomial representation, RIGHT action, colours ordered 1 < 2 < ... < n < W):
        f.x_p = y_p f;   f.psi_i = r_c (f - s_i f)/(y_i - y_{i+1})          (s_i = s_{i+1} = c black)
                         f.psi_i = s_i f                                    (key(s_i) < key(s_{i+1}))
                         f.psi_i = Q_{t_i t_{i+1}}(y_i, y_{i+1}) s_i f      (key(s_i) > key(s_{i+1}), t = target state)
    Q_{ab}(u, v) = t_ab u + t_ba v (a ~ b black), u_k u for (k, W_k), u_k v for (W_k, k), 1 otherwise.
  * an OPERATOR is a dict {pi: c}: f |-> sum_pi c * f^pi,  f^pi(y) = f(y_{pi(0)}, ..., y_{pi(L-1)}), c rational.
    (f^pi)^sigma = f^{sigma o pi}.  "first A then B" = {sigma o pi : (a_pi)^sigma * b_sigma}.
  * klrw elements (json terms / product keys): coefficient * dots of the LEFT state (x_c_n = n-th strand of colour c from
    the left) placed before the braid word (letters 1-based, first letter first).

States are tuples of ints: black colour c > 0, red strand W_k = -k.
"""
import os
import sys
import json
import gzip
import pickle
import itertools
from collections import defaultdict
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = "/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad"
MYPARTS = os.path.join(SCRATCH, "R32_parts")

PARTS = {"A3_w2": ("31_parts", 1), "A4_w2": ("31_parts", 1), "A5_w2": ("31_parts", 2), "D5_w1": ("31_parts", 2),
         "D4_w1": ("koszul4_parts", 2), "A5_w3": ("koszul4_parts", 3), "D5_w5": ("koszul4_parts", 6)}
CT = {"A3_w2": ("A", 3), "A4_w2": ("A", 4), "A5_w2": ("A", 5), "A5_w3": ("A", 5), "D4_w1": ("D", 4), "D5_w1": ("D", 5),
      "D5_w5": ("D", 5)}
KOSZ = {"A3_w2": "kosz26_A3_w2.json", "A4_w2": "kosz26_A4_w2.json", "D4_w1": "kosz26L_D4_w1.json.gz",
        "D5_w1": "kosz26_D5_w1.json", "A5_w2": "kosz26_A5_w2.json", "A5_w3": "kosz26L_A5_w3.json.gz",
        "D5_w5": "kosz26L_D5_w5.json.gz"}
R26B = {"A3_w2": ("kosz26_A3_w2", 4), "A4_w2": ("kosz26_A4_w2", 4), "D4_w1": ("kosz26L_D4_w1", 4),
        "D5_w1": ("kosz26_D5_w1", 8), "A5_w2": ("kosz26_A5_w2", 8), "A5_w3": ("kosz26L_A5_w3", 20),
        "D5_w5": ("kosz26L_D5_w5", 40)}


def jload(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return json.load(f)


def parse_state(text):
    out = []
    for tok in text.replace("V", "").split():
        out.append(-int(tok[1:]) if tok[0] == "W" else int(tok))
    return tuple(out)


def state_text(s):
    return " ".join(("W%d" % -a) if a < 0 else str(a) for a in s)


def edges(ct):
    typ, n = ct
    E = set()
    if typ == "A":
        for i in range(1, n):
            E.add((i, i + 1))
    elif typ == "D":
        for i in range(1, n - 1):
            E.add((i, i + 1))
        E.add((n - 2, n))
    else:
        raise ValueError(ct)
    return E | set((b, a) for (a, b) in E)


# --------------------------------------------------------------------------------------------- combinatorics
def runs(s):
    """list of (colour, first position, length) of the maximal blocks of equal black letters (reds break runs)"""
    out = []
    i = 0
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


def run_id(s):
    rid = {}
    for k, (c, p0, ln) in enumerate(runs(s)):
        for p in range(p0, p0 + ln):
            rid[p] = k
    return rid


def Nruns(s):
    return sum(ln * (ln - 1) // 2 for (_, _, ln) in runs(s))


def cross_deg(adj, a, b):
    """crossing degree of a pair of strands of colours a, b (README / 26 §1): -2 equal black, 1 adjacent black or
    (k, W_k), 0 otherwise"""
    if a > 0 and b > 0:
        if a == b:
            return -2
        return 1 if (a, b) in adj else 0
    if a > 0 and b < 0:
        return 1 if a == -b else 0
    if a < 0 and b > 0:
        return 1 if b == -a else 0
    return 0


def deg_perm(adj, s, w):
    """deg psi_w for the bijection w (strand at position p goes to w[p])"""
    L = len(s)
    return sum(cross_deg(adj, s[p], s[q]) for p in range(L) for q in range(p + 1, L) if w[p] > w[q])


def all_bijections(s, t):
    """all colour-preserving bijections s -> t with the reds in order (lists w, w[p] = target position)"""
    cols = sorted(set(a for a in s))
    posS = {c: [p for p, a in enumerate(s) if a == c] for c in cols}
    posT = {c: [p for p, a in enumerate(t) if a == c] for c in cols}
    reds = [c for c in cols if c < 0]
    blacks = [c for c in cols if c > 0]
    base = [None] * len(s)
    redS = [p for p, a in enumerate(s) if a < 0]
    redT = [p for p, a in enumerate(t) if a < 0]
    for a, b in zip(redS, redT):
        base[a] = b
    for combo in itertools.product(*[itertools.permutations(posT[c]) for c in blacks]):
        w = list(base)
        for c, img in zip(blacks, combo):
            for p, q in zip(posS[c], img):
                w[p] = q
        yield w


def double_cosets(adj, s, t):
    """all S_t x S_s double cosets of bijections s -> t: list of dicts with the run-minimal representative d, delta,
    pieces (source position -> (source run, target run)), N_d.  delta(D) = deg psi_d - N_s - N_t + 2 N_d (26 Lemma 26.2);
    d is computed from the contingency matrices, and checked to be the maximal-degree element of its coset when
    `check` (brute force) is requested by the caller."""
    rs, rt = runs(s), runs(t)
    cols = sorted(set(a for a in s if a > 0))
    Rs = {c: [k for k, r in enumerate(rs) if r[0] == c] for c in cols}
    Rt = {c: [k for k, r in enumerate(rt) if r[0] == c] for c in cols}

    def matrices(rows, colsums):
        res = []

        def rec(i, rem, acc):
            if i == len(rows):
                if all(x == 0 for x in rem):
                    res.append(tuple(acc))
                return
            for row in compositions_bounded(rows[i], rem):
                rec(i + 1, [a - b for a, b in zip(rem, row)], acc + [row])
        rec(0, list(colsums), [])
        return res
    choice = [matrices([rs[k][2] for k in Rs[c]], [rt[k][2] for k in Rt[c]]) for c in cols]
    redS = [p for p, a in enumerate(s) if a < 0]
    redT = [p for p, a in enumerate(t) if a < 0]
    Ns, Nt = Nruns(s), Nruns(t)
    out = []
    for combo in itertools.product(*choice):
        d = [None] * len(s)
        for a, b in zip(redS, redT):
            d[a] = b
        piece = {}
        Nd = 0
        for c, m in zip(cols, combo):
            for i, ks in enumerate(Rs[c]):
                _, p0, ln = rs[ks]
                src = list(range(p0, p0 + ln))
                k = 0
                for j, kt in enumerate(Rt[c]):
                    off = sum(m[i2][j] for i2 in range(i))
                    for x in range(m[i][j]):
                        d[src[k]] = rt[kt][1] + off + x
                        piece[src[k]] = (ks, kt)
                        k += 1
                    Nd += m[i][j] * (m[i][j] - 1) // 2
        delta = deg_perm(adj, s, d) - Ns - Nt + 2 * Nd
        out.append(dict(d=d, delta=delta, piece=piece, Nd=Nd, mat=combo))
    return out


def compositions_bounded(n, bounds):
    """all tuples (x_j) with sum n, 0 <= x_j <= bounds[j]"""
    if not bounds:
        if n == 0:
            yield ()
        return
    for x in range(min(n, bounds[0]) + 1):
        for rest in compositions_bounded(n - x, bounds[1:]):
            yield (x,) + rest


def bubble(w):
    """a reduced word (1-based letters, first letter first) of the bijection w (strand at p goes to w[p]): bubble sort"""
    arr = list(range(len(w)))
    word = []
    done = False
    while not done:
        done = True
        for i in range(len(arr) - 1):
            if w[arr[i]] > w[arr[i + 1]]:
                arr[i], arr[i + 1] = arr[i + 1], arr[i]
                word.append(i + 1)
                done = False
    return word


def other_reduced_word(w):
    """a different reduced word of w: move the strands one at a time, the strand with the largest target first, to the
    right ("insertion" order); used to test independence of the reduced word"""
    L = len(w)
    arr = list(range(L))
    word = []
    for target in range(L - 1, -1, -1):
        p = arr.index(next(x for x in range(L) if w[x] == target))
        while p < target:
            arr[p], arr[p + 1] = arr[p + 1], arr[p]
            word.append(p + 1)
            p += 1
    assert all(w[arr[q]] == q for q in range(L))
    return word


def apply_word_state(s, word):
    s = list(s)
    for i in word:
        s[i - 1], s[i] = s[i], s[i - 1]
    return tuple(s)


def block_reversal(t, d, s):
    """w^U on the positions of t: inside every run of t, reverse the order of the blocks of strands that d brings from
    the same run of s (keep the order inside a block).  Returns w (strand at q goes to w[q])"""
    rid_s = run_id(s)
    dinv = {q: p for p, q in enumerate(d)}
    w = list(range(len(t)))
    for (c, p0, ln) in runs(t):
        blocks = []
        for q in range(p0, p0 + ln):
            r = rid_s[dinv[q]]
            if blocks and blocks[-1][0] == r:
                blocks[-1][1].append(q)
            else:
                blocks.append([r, [q]])
        assert len(set(b[0] for b in blocks)) == len(blocks)
        newpos = p0
        for _, b in reversed(blocks):
            for q in b:
                w[q] = newpos
                newpos += 1
    return w


# --------------------------------------------------------------------------------------------- the representation
class Rep:
    def __init__(self, case, L, keep=False):
        from sage.all import QQ, PolynomialRing
        self.case = case
        self.ct = CT[case]
        self.adj = edges(self.ct)
        self.L = L
        self.keep = keep
        n = self.ct[1]
        self.pn = ["r_%d" % c for c in range(1, n + 1)] + ["u_%d" % c for c in range(1, n + 1)] + \
                  sorted("t_%d_%d" % e for e in self.adj)
        names = ["y%d" % p for p in range(L)] + (self.pn if keep else [])
        self.R = PolynomialRing(QQ, names)
        self.F = self.R.fraction_field()
        self.y = [self.F(self.R.gen(p)) for p in range(L)]
        self.par = {nm: (self.F(self.R(nm)) if keep else self.F(1)) for nm in self.pn}
        self.one = self.F(1)
        self.zero = self.F(0)
        self.ident = tuple(range(L))

    def r(self, c):
        return self.par["r_%d" % c]

    def u(self, c):
        return self.par["u_%d" % c]

    def t(self, a, b):
        return self.par["t_%d_%d" % (a, b)]

    def Q(self, a, b, yl, yr):
        """bigon of the pair (a, b) (left, right) at the variables yl, yr (black variable of each strand)"""
        if a > 0 and b > 0:
            if a != b and (a, b) in self.adj:
                return self.t(a, b) * yl + self.t(b, a) * yr
            return self.one
        if a > 0 and b < 0:
            return self.u(a) * yl if a == -b else self.one
        if a < 0 and b > 0:
            return self.u(b) * yr if b == -a else self.one
        return self.one

    @staticmethod
    def key(a):
        return 10 ** 9 if a < 0 else a

    # ----- substitutions
    def sub(self, c, pi):
        """c^pi: y_q -> y_{pi(q)}"""
        if pi == self.ident or c in (self.zero,):
            return c
        R = self.R
        imgs = [R.gen(pi[q]) for q in range(self.L)] + list(R.gens()[self.L:])
        return self.F(c.numerator()(imgs)) / self.F(c.denominator()(imgs))

    def comp(self, A, B):
        """first A then B"""
        out = defaultdict(lambda: self.zero)
        for pi, a in A.items():
            for sg, b in B.items():
                k = tuple(sg[pi[p]] for p in range(self.L))
                out[k] += self.sub(a, sg) * b
        return {k: v for k, v in out.items() if v}

    def lin(self, *pairs):
        out = defaultdict(lambda: self.zero)
        for c, A in pairs:
            for k, v in A.items():
                out[k] += c * v
        return {k: v for k, v in out.items() if v}

    def letter(self, s, i):
        """psi_i (1-based) at the state s: (operator, target state)"""
        j = i - 1
        a, b = s[j], s[j + 1]
        t = list(s)
        t[j], t[j + 1] = b, a
        t = tuple(t)
        sw = list(range(self.L))
        sw[j], sw[j + 1] = j + 1, j
        sw = tuple(sw)
        if a > 0 and a == b:
            den = self.y[j] - self.y[j + 1]
            return {self.ident: self.r(a) / den, sw: -self.r(a) / den}, t
        if self.key(a) < self.key(b):
            return {sw: self.one}, t
        return {sw: self.Q(b, a, self.y[j], self.y[j + 1])}, t

    def word(self, s, w):
        op = {self.ident: self.one}
        for i in w:
            l, s = self.letter(s, i)
            op = self.comp(op, l)
        return op, s

    def dotpos(self, s):
        cnt = defaultdict(int)
        out = {}
        for p, a in enumerate(s):
            if a > 0:
                cnt[a] += 1
                out["x_%d_%d" % (a, cnt[a])] = p
        return out

    def from_json(self, s, terms):
        """klrw json terms (dots of the LEFT state s, then the word) -> operator; asserts the right states"""
        dp = self.dotpos(s)
        out = {}
        for tm in terms:
            op, t = self.word(s, tm["word"])
            assert state_text(t) == tm["right_state"].replace("V", ""), (t, tm["right_state"])
            c = self.F(Fraction(tm["coeff"]).numerator) / self.F(Fraction(tm["coeff"]).denominator)
            for nm, e in tm["dots"].items():
                c *= self.y[dp[nm]] ** int(e)
            if self.keep:
                for nm, e in tm["laurent"].items():
                    c *= self.par[nm] ** int(e)
            out = self.lin((1, out), (1, self.comp({self.ident: c}, op)))
        return out

    def from_r26b(self, s, terms, DN, PN):
        """R26b product terms [((right_state, word, dexp), pexp, coeff)] -> operator (dots of the LEFT state s)"""
        dp = self.dotpos(s)
        out = defaultdict(lambda: self.zero)
        cache = {}
        for (rs, w, de), pe, cc in terms:
            if w not in cache:
                op, t = self.word(s, w)
                assert state_text(t) == rs.replace("V", "").replace("(", "").replace(")", "").replace(",", ""), (t, rs)
                cache[w] = op
            c = self.F(Fraction(cc).numerator) / self.F(Fraction(cc).denominator)
            for nm, e in zip(DN, de):
                if e:
                    c *= self.y[dp[nm]] ** int(e)
            if self.keep:
                for nm, e in zip(PN, pe):
                    if e:
                        c *= self.par[nm] ** int(e)
            for k, v in cache[w].items():
                out[k] += self.sub(c, k) * v       # dots first (left state), then the word: c^pi * w_pi
        return {k: v for k, v in out.items() if v}

    # ----- restriction to run-symmetric inputs
    def sym(self, op, s):
        """the operator on M_s (inputs symmetric in every run of s): components summed over sigma S_s; representative:
        inside every run the images sorted"""
        rr = [list(range(p0, p0 + ln)) for (_, p0, ln) in runs(s) if ln > 1]
        if not rr:
            return dict(op)
        out = defaultdict(lambda: self.zero)
        for sg, c in op.items():
            rep = list(sg)
            for R in rr:
                for p, q in zip(R, sorted(sg[p] for p in R)):
                    rep[p] = q
            out[tuple(rep)] += c
        return {k: v for k, v in out.items() if v}

    def ratio_const(self, A, B):
        """A = k B with a constant k?  -> k ; 0 if both zero; None otherwise"""
        if not A and not B:
            return 0
        if set(A) != set(B):
            return None
        k = None
        ys = set(self.R.gens()[:self.L])
        for key in A:
            rr = A[key] / B[key]
            if set(rr.numerator().variables()) & ys or set(rr.denominator().variables()) & ys:
                return None
            if k is None:
                k = rr
            elif rr != k:
                return None
        return k

    def equal(self, A, B):
        return self.lin((1, A), (-1, B)) == {}


# --------------------------------------------------------------------------------------------- the push-pull formulas
class Move:
    """the unique delta = 1 coset of an arrow pair of whole states, and the closed formulas of 32 Prop. 32.4"""

    def __init__(self, rep, s, t):
        self.rep, self.s, self.t = rep, s, t
        cos = double_cosets(rep.adj, s, t)
        self.deltas = sorted(c["delta"] for c in cos)
        one = [c for c in cos if c["delta"] == 1]
        self.ok = (len(one) == 1 and self.deltas[0] >= 1)
        if not one:
            return
        c = one[0]
        self.d, self.piece = c["d"], c["piece"]
        L = len(s)
        d = self.d
        self.dinv = [None] * L
        for p, q in enumerate(d):
            self.dinv[q] = p
        self.ncc = sum(1 for p in range(L) for q in range(p + 1, L) if s[p] > 0 and s[p] == s[q] and d[p] > d[q])
        rid = run_id(s)
        self.fT = sum(1 for p in range(L) for q in range(p + 1, L)
                      if s[p] > 0 and s[p] == s[q] and rid[p] == rid[q] and self.piece[p] != self.piece[q])
        self.fU = sum(1 for p in range(L) for q in range(p + 1, L)
                      if s[p] > 0 and s[p] == s[q] and self.piece[p][1] == self.piece[q][1] and self.piece[p] != self.piece[q])
        self.wU = block_reversal(t, d, s)

    # A_d in the variables of the target of the move x (from state a to state b)
    def A(self, a, b, x):
        R = self.rep
        y = R.y
        L = len(a)
        out = R.one
        for p in range(L):
            for q in range(p + 1, L):
                if x[p] > x[q]:
                    ca, cb = a[p], a[q]
                    if ca > 0 and ca == cb:
                        raise ValueError("same-colour inversion")
                    if R.key(ca) > R.key(cb):
                        # letter at the crossing: target pair (cb, ca); strand q ends at x[q] (left), p at x[p]
                        yq = y[x[q]] if cb > 0 else None
                        yp = y[x[p]] if ca > 0 else None
                        out *= R.Q(cb, ca, yq, yp)
        return out

    def E(self):
        """E_TU = prod over pairs p < q inverted by d of Q_{s_p s_q}(y_p, y_q)  (variables of s)"""
        R = self.rep
        y, s, d = R.y, self.s, self.d
        out = R.one
        L = len(s)
        for p in range(L):
            for q in range(p + 1, L):
                if d[p] > d[q] and not (s[p] > 0 and s[p] == s[q]):
                    out *= R.Q(s[p], s[q], y[p] if s[p] > 0 else None, y[q] if s[q] > 0 else None)
        return out

    def eK(self, state, blocks_of):
        """Euler class prod_{p<q in one run of `state`, different blocks} (y_p - y_q); blocks_of: position -> label"""
        R = self.rep
        out = R.one
        for (c, p0, ln) in runs(state):
            for p in range(p0, p0 + ln):
                for q in range(p + 1, p0 + ln):
                    if blocks_of[p] != blocks_of[q]:
                        out *= (R.y[p] - R.y[q])
        return out

    def cosets(self, state, blocks_of):
        """representatives v of S_state / S_K as substitutions (tuples): for every run, the distinct arrangements of the
        block labels; v sends the variables of each block (in order) to the slots of its label (in order)"""
        L = len(state)
        per_run = []
        for (c, p0, ln) in runs(state):
            pos = list(range(p0, p0 + ln))
            labels = [blocks_of[p] for p in pos]
            if len(set(labels)) == 1:
                continue
            arrs = sorted(set(itertools.permutations(labels)))
            opts = []
            for arr in arrs:
                slots = defaultdict(list)
                for j, lb in enumerate(arr):
                    slots[lb].append(pos[j])
                it = {lb: iter(v) for lb, v in slots.items()}
                opts.append([(p, next(it[lb])) for p, lb in zip(pos, labels)])
            per_run.append(opts)
        out = []
        for combo in itertools.product(*per_run):
            v = list(range(L))
            for part in combo:
                for p, q in part:
                    v[p] = q
            out.append(tuple(v))
        return out

    def push(self, state, blocks_of, op):
        """pi_*: Gysin push-forward applied to an operator (dict) whose coefficients are K-symmetric:
        g |-> sum_v v(g / e_K)  ,  on the operator level: {v o pi: (c/e_K)^v}"""
        R = self.rep
        e = self.eK(state, blocks_of)
        out = defaultdict(lambda: R.zero)
        for v in self.cosets(state, blocks_of):
            for pi, c in op.items():
                k = tuple(v[pi[p]] for p in range(R.L))
                out[k] += R.sub(c / e, v)
        return {k: x for k, x in out.items() if x}

    def rpow(self, which):
        R = self.rep
        s = self.s
        L = len(s)
        rid = run_id(s)
        out = R.one
        for p in range(L):
            for q in range(p + 1, L):
                if s[p] > 0 and s[p] == s[q] and self.piece[p] != self.piece[q]:
                    if which in ("T", "TU") and rid[p] == rid[q]:
                        out *= R.r(s[p])
                    if which in ("U", "TU") and self.piece[p][1] == self.piece[q][1]:
                        out *= R.r(s[p])
        return out

    def blocks_t(self):
        """labels of the positions of t: the source run of the strand"""
        rid = run_id(self.s)
        return {q: rid[self.dinv[q]] for q in range(len(self.t)) if self.t[q] > 0}

    def blocks_s(self):
        """labels of the positions of s: the target run of the strand"""
        return {p: self.piece[p][1] for p in range(len(self.s)) if self.s[p] > 0}

    def phi_formula(self):
        """Prop. 32.4(a): operator of Phi_TU on M_s:  f |-> r^{f_U} pi^t_*(A_d f o tau_d)"""
        R = self.rep
        Ad = self.A(self.s, self.t, self.d)
        op = {tuple(self.d): Ad}
        return {k: v * self.rpow("U") for k, v in self.push(self.t, self.blocks_t(), op).items()}

    def cycle_formula(self):
        """Prop. 32.4(b) without lambda lambda': the operator of Phi_TU Phi_UT on M_s"""
        R = self.rep
        opTU = self.phi_formula()
        Ainv = self.A(self.t, self.s, self.dinv)
        back = R.comp(opTU, {tuple(self.dinv): Ainv})
        out = self.push(self.s, self.blocks_s(), back)
        return {k: v * self.rpow("T") for k, v in out.items()}

    def id_formula(self):
        """Prop. 32.4(c) without lambda lambda': r^{f_T+f_U} pi^s_*(E_TU / e^U_K)"""
        R = self.rep
        s, d = self.s, self.d
        eU = R.one
        L = len(s)
        for p in range(L):
            for q in range(p + 1, L):
                if s[p] > 0 and s[p] == s[q] and self.piece[p][1] == self.piece[q][1] and self.piece[p] != self.piece[q]:
                    eU *= (R.y[p] - R.y[q]) if d[p] < d[q] else (R.y[q] - R.y[p])
        out = self.push(s, self.blocks_s(), {R.ident: self.E() / eU})
        tot = R.zero
        for k, v in out.items():
            if R.sym({k: R.one}, s).get(R.ident) is not None:
                tot += v
        return tot * self.rpow("TU")


def qev(f, p):
    """exact value of the rational function f at the integer point p, as a Fraction (numerator and denominator of a
    fraction-field element may have NON-integral rational coefficients: never truncate with int())"""
    if not f:
        return Fraction(0)
    v = f.numerator()(p) / f.denominator()(p)
    return Fraction(int(v.numerator()), int(v.denominator()))


def load_case(case):
    """P0 (states, arrows, arrow_json, g_json, PN) of the stored part files (31 / 26_koszul4, read-only), the number of
    whole types and the list of whole flags"""
    dname, M = PARTS[case]
    P0 = pickle.load(open(os.path.join(SCRATCH, dname, "%s_part_0_of_%d.pkl" % (case, M)), "rb"))
    P0.pop("products", None)
    terms = jload(os.path.join(HERE, "26_data", "terms_%s.json" % case))
    whole = [bool(t["member"]) for t in terms["types"]]
    return P0, whole
