"""
R36 (referee of 36) -- own library.  Imports NOTHING from 36_*, R32_*, 34_*, 26_* code (only reads data files).
Written from the definitions in CONVENTIONS.md §§1-5, 26 Def. 26.1 / Lemma 26.1 / Lemma 26.2, 32 (P32.4: the push-pull
arrow Phi_TU = g_T psi_d psi_{w^U} g_U), 01 Thm A.5.

States: tuples of ints, black colour c > 0, red strand W_k = -k.  Positions 0-based; letters psi_i 1-based (positions
i-1, i).  Products "first a, then b".  Parameters r = t = u = 1 throughout.

Polynomial representation (CONVENTIONS §5, RIGHT action), my own implementation on sparse integer polynomials:
  a polynomial is a dict {packed monomial: int}; the monomial packs the exponents of the 12 (or L) position variables,
  5 bits each (asserted < 32).  Letter psi_i at the state s (a = s[i-1], b = s[i]):
     a == b black:           f -> (f - s_i f) / (y_i - y_{i+1})          (r = 1)
     key(a) < key(b):         f -> s_i f                                  (key: colour, red = infinity)
     otherwise:               f -> Q(y_i, y_{i+1}) s_i f,   Q of the TARGET pair (b, a): black adjacent: y_i + y_{i+1};
                              (k, W_k): y_i;  (W_k, k): y_{i+1};  otherwise 1     (t = u = 1)
  dot x_p: f -> y_p f.

Exact zero test (no probability): an element X in e_s A e_t is 0 iff X acts by 0 on V_s (faithfulness: the proof of 01
Thm A.5(ii),(v) works verbatim over Q at a point with non-zero parameters).  X commutes with the polynomials that are
symmetric in each colour class (they are central: (x_1 + x_2) psi = psi (x_1 + x_2) also for equal colours, and dots slide
through other crossings), so X is determined by its values on a basis of Q[y_s] over the colour-symmetric polynomials:
for every colour with two strands at positions p < q the factor {1, y_p} (colours with one strand: {1}); 2^m polynomials.
"""
import os
import sys
import json
import gzip
import itertools
from fractions import Fraction
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
DATA36 = os.path.join(HERE, "36_data")
MYDATA = os.path.join(HERE, "R36_data")
SCRATCH = "/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad"
PARTS = os.path.join(SCRATCH, "R36_parts")

CT = {"D6_w1": ("D", 6), "D5_w1": ("D", 5), "D4_w1": ("D", 4), "A3_w2": ("A", 3), "A5_w2": ("A", 5)}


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


def adjacency(ct):
    typ, n = ct
    if typ == "A":
        E = {(i, i + 1) for i in range(1, n)}
    elif typ == "D":
        E = {(i, i + 1) for i in range(1, n - 1)} | {(n - 2, n)}
    else:
        raise ValueError(ct)
    return E | {(b, a) for (a, b) in E}


def cdeg(adj, a, b):
    """q-degree of a crossing of strands of colours a, b (CONVENTIONS §4)"""
    if a > 0 and b > 0:
        return -2 if a == b else (1 if (a, b) in adj else 0)
    if a > 0 > b:
        return 1 if a == -b else 0
    if b > 0 > a:
        return 1 if b == -a else 0
    return 0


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


def Nruns(s):
    return sum(k * (k - 1) // 2 for (_, _, k) in runs(s))


def labels(s):
    """position -> label (colour, k-th occurrence from the left); reds labelled (colour, k) with colour < 0"""
    cnt = defaultdict(int)
    out = []
    for a in s:
        out.append((a, cnt[a]))
        cnt[a] += 1
    return out


def bijections(s, t):
    """all colour-preserving bijections s -> t keeping the reds in order: lists w with w[p] = target position"""
    cols = sorted(set(s))
    ps = {c: [p for p, a in enumerate(s) if a == c] for c in cols}
    pt = {c: [p for p, a in enumerate(t) if a == c] for c in cols}
    assert all(len(ps[c]) == len(pt.get(c, [])) for c in cols)
    black = [c for c in cols if c > 0]
    base = [None] * len(s)
    for c in cols:
        if c < 0:
            for a, b in zip(ps[c], pt[c]):
                base[a] = b
    for combo in itertools.product(*[itertools.permutations(pt[c]) for c in black]):
        w = list(base)
        for c, img in zip(black, combo):
            for a, b in zip(ps[c], img):
                w[a] = b
        yield w


def deg_perm(adj, s, w):
    L = len(s)
    return sum(cdeg(adj, s[p], s[q]) for p in range(L) for q in range(p + 1, L) if w[p] > w[q])


def ninv(w):
    L = len(w)
    return sum(1 for p in range(L) for q in range(p + 1, L) if w[p] > w[q])


def run_index(s):
    rid = {}
    for k, (c, p0, ln) in enumerate(runs(s)):
        for p in range(p0, p0 + ln):
            rid[p] = k
    return rid


def double_cosets(adj, s, t):
    """S_t x S_s double cosets of bijections s -> t, by brute force: key = the contingency data (source run -> target
    run counts per strand), representative = the element of minimal length (run-minimal, Lemma 26.2), delta(D) =
    deg psi_d - N_s - N_t + 2 N_d"""
    rs, rt = run_index(s), run_index(t)
    groups = defaultdict(list)
    for w in bijections(s, t):
        key = tuple(sorted(defaultdict(int, {}).items()))
        cnt = defaultdict(int)
        for p in range(len(s)):
            if s[p] > 0:
                cnt[(rs[p], rt[w[p]])] += 1
        key = tuple(sorted(cnt.items()))
        groups[key].append(w)
    out = []
    Ns, Nt = Nruns(s), Nruns(t)
    for key, ws in groups.items():
        lens = [ninv(w) for w in ws]
        m = min(lens)
        reps = [w for w, l in zip(ws, lens) if l == m]
        assert len(reps) == 1, "run-minimal representative not unique"
        d = reps[0]
        Nd = sum(v * (v - 1) // 2 for _, v in key)
        out.append(dict(d=d, delta=deg_perm(adj, s, d) - Ns - Nt + 2 * Nd, key=key, size=len(ws)))
    return out


def block_reversal(s, t, d):
    """w^U on the positions of t: inside every run of t reverse the order of the blocks of strands that d brings from
    one run of s (order inside a block kept).  Returns w with w[q] = new position."""
    rs = run_index(s)
    dinv = {q: p for p, q in enumerate(d)}
    w = list(range(len(t)))
    for (c, p0, ln) in runs(t):
        blocks = []
        for q in range(p0, p0 + ln):
            r = rs[dinv[q]]
            if blocks and blocks[-1][0] == r:
                blocks[-1][1].append(q)
            else:
                blocks.append([r, [q]])
        assert len(set(b[0] for b in blocks)) == len(blocks), "blocks of one source run not contiguous"
        pos = p0
        for _, b in reversed(blocks):
            for q in b:
                w[q] = pos
                pos += 1
    return w


def word_bubble(w):
    """reduced word (1-based letters, first letter first) of w by left-to-right bubble passes"""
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


def word_rightmost_first(w):
    """another reduced word: repeatedly swap the RIGHTMOST adjacent inverted pair"""
    arr = list(range(len(w)))
    word = []
    while True:
        k = None
        for i in range(len(arr) - 2, -1, -1):
            if w[arr[i]] > w[arr[i + 1]]:
                k = i
                break
        if k is None:
            break
        arr[k], arr[k + 1] = arr[k + 1], arr[k]
        word.append(k + 1)
    assert len(word) == ninv(w)
    return word


def apply_word_state(s, word):
    s = list(s)
    for i in word:
        s[i - 1], s[i] = s[i], s[i - 1]
    return tuple(s)


class Move:
    """the arrow data of an arrow pair (s, t) of whole states"""

    def __init__(self, adj, s, t, wordfun=word_bubble):
        cos = double_cosets(adj, s, t)
        self.deltas = sorted(c["delta"] for c in cos)
        one = [c for c in cos if c["delta"] == 1]
        self.ok = len(one) == 1 and self.deltas[0] >= 1
        if not one:
            return
        self.d = one[0]["d"]
        self.wU = block_reversal(s, t, self.d)
        self.wd = wordfun(self.d)
        self.ww = wordfun(self.wU)
        assert apply_word_state(s, self.wd) == t and apply_word_state(t, self.ww) == t
        L = len(s)
        self.ncc = sum(1 for p in range(L) for q in range(p + 1, L)
                       if s[p] > 0 and s[p] == s[q] and self.d[p] > self.d[q])
        self.deg = deg_perm(adj, s, self.d) + deg_perm(adj, t, self.wU)
        self.want = 1 + Nruns(s) - Nruns(t)


# ------------------------------------------------------------------------------------------------- polynomials
BITS = 5
MASK = (1 << BITS) - 1


def mono_exps(m, L):
    return [(m >> (BITS * p)) & MASK for p in range(L)]


def var(p):
    return 1 << (BITS * p)


class Poly:
    """namespace of operations on dict polynomials {packed monomial: int or Fraction}"""

    @staticmethod
    def add_into(acc, f, c=1):
        for m, v in f.items():
            x = acc.get(m, 0) + c * v
            if x:
                acc[m] = x
            else:
                acc.pop(m, None)
        return acc

    @staticmethod
    def swap(f, j):
        sh = BITS * j
        out = {}
        for m, v in f.items():
            a = (m >> sh) & MASK
            b = (m >> (sh + BITS)) & MASK
            m2 = m - (a << sh) - (b << (sh + BITS)) + (b << sh) + (a << (sh + BITS))
            out[m2] = v
        return out

    @staticmethod
    def mul_var(f, p):
        inc = var(p)
        out = {}
        for m, v in f.items():
            assert ((m >> (BITS * p)) & MASK) < MASK, "exponent overflow"
            out[m + inc] = v
        return out

    @staticmethod
    def divdiff(f, j):
        """(f - s_j f) / (y_j - y_{j+1}) exactly, monomial by monomial"""
        sh = BITS * j
        out = {}
        for m, v in f.items():
            a = (m >> sh) & MASK
            b = (m >> (sh + BITS)) & MASK
            if a == b:
                continue
            rest = m - (a << sh) - (b << (sh + BITS))
            lo, hi = (b, a) if a > b else (a, b)
            sgn = 1 if a > b else -1
            # (y_j^hi y_{j+1}^lo - y_j^lo y_{j+1}^hi)/(y_j - y_{j+1}) = (y_j y_{j+1})^lo * sum_{k=0}^{hi-lo-1} y_j^{hi-lo-1-k} y_{j+1}^k
            n = hi - lo
            for k in range(n):
                e1 = lo + (n - 1 - k)
                e2 = lo + k
                m2 = rest + (e1 << sh) + (e2 << (sh + BITS))
                x = out.get(m2, 0) + sgn * v
                if x:
                    out[m2] = x
                else:
                    out.pop(m2, None)
        return out


def letter(f, s, i, adj):
    """f . psi_i at the state s; returns (polynomial on the target state, target state)"""
    j = i - 1
    a, b = s[j], s[j + 1]
    t = list(s)
    t[j], t[j + 1] = b, a
    t = tuple(t)
    if a > 0 and a == b:
        return Poly.divdiff(f, j), t
    ka = 10 ** 9 if a < 0 else a
    kb = 10 ** 9 if b < 0 else b
    g = Poly.swap(f, j)
    if ka < kb:
        return g, t
    # Q of the target pair (b, a) at (y_j, y_{j+1})
    if b > 0 and a > 0:
        if (b, a) in adj:
            out = Poly.mul_var(g, j)
            Poly.add_into(out, Poly.mul_var(g, j + 1))
            return out, t
        return g, t
    if b > 0 and a < 0:           # (k, W_k) in the target: u y_j
        return (Poly.mul_var(g, j) if b == -a else g), t
    if b < 0 and a > 0:           # (W_k, k): u y_{j+1}
        return (Poly.mul_var(g, j + 1) if a == -b else g), t
    raise ValueError("two red strands crossed")


def apply_word(f, s, word, adj):
    for i in word:
        f, s = letter(f, s, i, adj)
    return f, s


def apply_g(f, s, adj):
    """the divided-power idempotent g_s = prod over runs of length 2 of r^{-1} x_p psi_{p+1} (dot on the LEFT strand of
    the run, then the crossing) -- 26 Def. 26.1, r = 1; runs of length > 2 not implemented"""
    for (c, p0, ln) in runs(s):
        if ln == 1:
            continue
        assert ln == 2, "run of length > 2"
        f = Poly.mul_var(f, p0)
        f, s2 = letter(f, s, p0 + 1, adj)
        assert s2 == s
    return f


def test_polys(s):
    """basis of Q[y_s] over the colour-symmetric polynomials (only colours occurring at most twice implemented)"""
    cols = sorted(set(a for a in s if a > 0))
    factors = []
    for c in cols:
        ps = [p for p, a in enumerate(s) if a == c]
        if len(ps) == 1:
            factors.append([None])
        elif len(ps) == 2:
            factors.append([None, ps[0]])
        else:
            raise NotImplementedError("colour with > 2 strands")
    out = []
    for combo in itertools.product(*factors):
        m = 0
        for p in combo:
            if p is not None:
                m += var(p)
        out.append({m: 1})
    return out


class Arrows:
    """Phi_TU = g_T psi_d psi_{w^U} g_U acting on polynomials (my own representation)"""

    def __init__(self, case, states, wordfun=word_bubble):
        self.adj = adjacency(CT[case])
        self.st = states
        self.wordfun = wordfun
        self.mv = {}

    def move(self, T, U):
        if (T, U) not in self.mv:
            self.mv[(T, U)] = Move(self.adj, self.st[T], self.st[U], self.wordfun)
        return self.mv[(T, U)]

    def act(self, f, T, U):
        """f . Phi_TU (f a polynomial on the state of T)"""
        M = self.move(T, U)
        s = self.st[T]
        f = apply_g(f, s, self.adj)
        f, s1 = apply_word(f, s, M.wd, self.adj)
        f, s2 = apply_word(f, s1, M.ww, self.adj)
        assert s2 == self.st[U]
        return apply_g(f, s2, self.adj)

    def act_json(self, f, s, terms):
        """f . (klrw json element at the left state s; parameters 1; dots of the LEFT state before the word)"""
        lab = labels(s)
        pos = {"x_%d_%d" % (a, k + 1): p for p, (a, k) in enumerate(lab) if a > 0}
        out = {}
        for tm in terms:
            g = dict(f)
            for nm, e in tm["dots"].items():
                for _ in range(int(e)):
                    g = Poly.mul_var(g, pos[nm])
            g, t = apply_word(g, s, tm["word"], self.adj)
            assert state_text(t) == tm["right_state"].replace("V", ""), (t, tm["right_state"])
            c = Fraction(tm["coeff"])
            Poly.add_into(out, g, c)
        return out


# ------------------------------------------------------------------------------------------------- series
def series_inv_factor(nblack, m, M):
    """coefficients up to q^M of 1 / ((1-q^2)^nblack (1+q^2)^m)"""
    c = [0] * (M + 1)
    c[0] = 1
    for _ in range(nblack):                 # multiply by 1/(1-q^2)
        for k in range(2, M + 1):
            c[k] += c[k - 2]
    for _ in range(m):                      # multiply by 1/(1+q^2)
        for k in range(2, M + 1):
            c[k] -= c[k - 2]
    return c
