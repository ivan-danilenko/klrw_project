#!/usr/bin/env python3
"""
26 -- whole states, combinatorially (pure python3 + numpy; no KLRW product).

Library + CLI.  A STATE is a tuple of tokens: a black strand of colour c is the int c >= 1, a red strand W_k is the int -k.
Crossing degrees (q-degree of the crossing of two strands, PROOFS.md section 1, F21c_positivity.Block): black/black of the
same colour -2, of adjacent colours +1, otherwise 0; red W_k / black c: +1 if c = k, else 0; red/red never cross.

For a state s let its RUNS be the maximal blocks of equal adjacent black letters (lengths k), N_s = sum k(k-1)/2,
R_s(u) = prod_runs prod_{j<=k} (1-u^j)/(1-u) (u = q^2), F_s(q) = q^{-N_s} R_s(q^2) = prod_runs [k]! (balanced), and
    G_{ss'}(q) := dim_q(e_s A e_s') / (F_s(q) F_s'(q))
              = q^{N_s+N_s'} (sum_{w: s -> s'} q^{deg psi_w}) / ((1-q^2)^n R_s R_s')            (basis theorem F1)
(w over the colour-preserving bijections, reds in order; n = number of black strands).  If g_s is the product over the
runs of the divided-power idempotents, A e_s = A g_s (x) F_s, so G_{ss'} = dim_q g_s A g_s'.
s is WHOLE iff [q^0] G_ss = 1 (Prop. 26.2: then A g_s is indecomposable; conversely, given positivity).
Two whole states s, s' are ISOMORPHIC (A g_s = A g_s', no shift) iff [q^0] G_ss' != 0 (Prop. 26.3).

    python3 26_whole.py validate CASE        CASE in A3_w2, D4_w1, A4_w2, A5_w2, D5_w1: all block states, compare with
                                             round 5 (23_data/wholebig_CASE.json)
"""
import sys
import os
import json
import time
import itertools
from collections import defaultdict, Counter
from math import comb

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


# ------------------------------------------------------------------------------------------------ root data
def cartan(t, n):
    C = [[0] * n for _ in range(n)]
    for i in range(n):
        C[i][i] = 2
    if t == "A":
        E = [(i, i + 1) for i in range(1, n)]
    elif t == "D":
        E = [(i, i + 1) for i in range(1, n - 1)] + [(n - 2, n)]
    elif t == "E":
        E = [(1, 3), (3, 4), (4, 5), (5, 6), (2, 4)] + ([(6, 7)] if n >= 7 else []) + ([(7, 8)] if n >= 8 else [])
    else:
        raise ValueError(t)
    for a, b in E:
        C[a - 1][b - 1] = C[b - 1][a - 1] = -1
    return C, set(frozenset(e) for e in E)


def minuscule_weights(C, k):
    """weights of V(omega_k) (k 1-based) as omega_k - beta, beta in Q+ (simple-root coordinates of beta)"""
    n = len(C)
    out = {tuple([0] * n)}
    fr = [tuple([0] * n)]
    while fr:
        new = []
        for b in fr:
            for i in range(n):
                pair = (1 if i == k - 1 else 0) - sum(b[j] * C[j][i] for j in range(n))
                if pair > 0:
                    nb = tuple(b[j] + (1 if j == i else 0) for j in range(n))
                    if nb not in out:
                        out.add(nb)
                        new.append(nb)
        fr = new
    return sorted(out)


CASES = {
    # name: (type, rank, k (red W_k on the left), k* (red on the right))
    "A3_w2": ("A", 3, 2, 2), "A4_w2": ("A", 4, 2, 3), "A5_w2": ("A", 5, 2, 4), "A6_w2": ("A", 6, 2, 5),
    "D4_w1": ("D", 4, 1, 1), "D5_w1": ("D", 5, 1, 1), "D6_w1": ("D", 6, 1, 1),
    "A5_w3": ("A", 5, 3, 3), "A6_w3": ("A", 6, 3, 4), "A7_w4": ("A", 7, 4, 4),
    "D5_w5": ("D", 5, 5, 4), "D6_w6": ("D", 6, 6, 6), "E6_w1": ("E", 6, 1, 6), "E7_w7": ("E", 7, 7, 7),
    "A2_w1": ("A", 2, 1, 2), "A3_w1": ("A", 3, 1, 3), "A4_w1": ("A", 4, 1, 4),
}
PREDICTED_TYPES = {"A3_w2": 34, "A4_w2": 143, "A5_w2": 561, "D4_w1": 124, "D5_w1": 449, "A6_w2": 2122,
                   "A5_w3": 1120, "D5_w5": 1630, "D6_w1": 1624, "A6_w3": 7914, "D6_w6": 32948, "E6_w1": 50604,
                   "A7_w4": 97301, "A2_w1": 7, "A3_w1": 15, "A4_w1": 31, "E7_w7": 15302509}


class Case:
    def __init__(self, name):
        self.name = name
        t, n, k, ks = CASES[name]
        self.t, self.n, self.k, self.ks = t, n, k, ks
        self.C, self.adj = cartan(t, n)
        W1 = minuscule_weights(self.C, k)
        self.content = max(W1, key=sum)          # omega_k + omega_k^* = omega_k - w0 omega_k in simple roots
        W2 = minuscule_weights(self.C, ks)
        assert max(W2, key=sum) == self.content, "k* is not the dual of k"
        self.ncol = {c + 1: m for c, m in enumerate(self.content) if m}
        self.nblack = sum(self.content)
        self.reds = (-k, -ks)

    def d(self, a, b):
        """crossing degree of the strands a, b (tokens)"""
        if a < 0 and b < 0:
            return 0
        if a < 0 or b < 0:
            r, c = (a, b) if a < 0 else (b, a)
            return 1 if c == -r else 0
        if a == b:
            return -2
        return 1 if frozenset((a, b)) in self.adj else 0

    def fmt(self, s):
        return " ".join(("W%d" % -x) if x < 0 else str(x) for x in s)

    def parse(self, text):
        return tuple(-int(x[1:]) if x[0] == "W" else int(x) for x in text.split())

    def block_states(self):
        blacks = sorted(c for c, m in self.ncol.items() for _ in range(m))
        L = self.nblack + 2
        words = sorted(set(itertools.permutations(blacks)))
        for rp in itertools.combinations(range(L), 2):
            for w in words:
                s, wi = [], 0
                for p in range(L):
                    if p == rp[0]:
                        s.append(self.reds[0])
                    elif p == rp[1]:
                        s.append(self.reds[1])
                    else:
                        s.append(w[wi])
                        wi += 1
                yield tuple(s)


# ------------------------------------------------------------------------------------------------ series in u = q^2
def runs(s):
    out, i = [], 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i] and s[i] > 0:
            j += 1
        out.append((s[i], j - i + 1))
        i = j + 1
    return out


def pmul(a, b, M):
    out = [0] * (M + 1)
    for i, x in enumerate(a[:M + 1]):
        if x:
            for j, y in enumerate(b[:M + 1 - i]):
                out[i + j] += x * y
    return out


def pinv(a, M):
    """1/a as a power series (a[0] = 1) up to u^M"""
    assert a[0] == 1
    out = [0] * (M + 1)
    out[0] = 1
    for m in range(1, M + 1):
        out[m] = -sum(a[j] * out[m - j] for j in range(1, min(m, len(a) - 1) + 1))
    return out


def Rpoly(kk):
    """prod_{j<=k} (1-u^j)/(1-u) = [k]!_u (unbalanced)"""
    p = [1]
    for j in range(1, kk + 1):
        p = pmul(p, [1] * j, 10 ** 6)[:len(p) + j - 1]
    return p


_SER = {}


def Sseries(n, rs1, rs2, M):
    """1/((1-u)^n R_1 R_2) up to u^M; rs = sorted tuple of run lengths > 1"""
    key = (n, rs1, rs2, M)
    if key not in _SER:
        den = [1]
        for _ in range(n):
            den = pmul(den, [1, -1], M)
        for kk in rs1 + rs2:
            den = pmul(den, Rpoly(kk), M)
        _SER[key] = pinv(den + [0] * (M + 1 - len(den)), M)
    return _SER[key]


def Nruns(s):
    return sum(k * (k - 1) // 2 for (_, k) in runs(s))


def runlens(s):
    return tuple(sorted(k for (x, k) in runs(s) if k > 1))


# ------------------------------------------------------------------------------------------------ bijections, brute force
def bijections(case, s, t):
    """all colour-preserving bijections s -> t (reds in order) as lists target_position[source_position]"""
    pos_t = defaultdict(list)
    for p, x in enumerate(t):
        pos_t[x if x > 0 else ("r", p)].append(p)
    rt = [p for p, x in enumerate(t) if x < 0]
    rs = [p for p, x in enumerate(s) if x < 0]
    assert [s[p] for p in rs] == [t[p] for p in rt]
    src = defaultdict(list)
    for p, x in enumerate(s):
        if x > 0:
            src[x].append(p)
    cols = sorted(src)
    assert all(len(src[c]) == len(pos_t[c]) for c in cols)
    for combo in itertools.product(*[itertools.permutations(pos_t[c]) for c in cols]):
        w = [None] * len(s)
        for c, im in zip(cols, combo):
            for a, b in zip(src[c], im):
                w[a] = b
        for a, b in zip(rs, rt):
            w[a] = b
        yield w


def deg_of(case, s, w):
    L = len(s)
    return sum(case.d(s[x], s[y]) for x in range(L) for y in range(x + 1, L) if w[x] > w[y])


def G_series(case, s, t, M):
    """G_{st}(q) as {q-exponent: coeff} for q-exponents <= 2M - (N_s + N_t) (brute force over all bijections)"""
    n = case.nblack
    S = Sseries(n, runlens(s), runlens(t), M)
    shift = Nruns(s) + Nruns(t)
    out = Counter()
    for w in bijections(case, s, t):
        dg = deg_of(case, s, w) + shift
        for j in range(M + 1):
            if S[j]:
                out[dg + 2 * j] += S[j]
    lim = 2 * M - shift
    return {e: c for e, c in out.items() if c and e <= lim}


def g0(case, s, t=None):
    """[q^0] G_{st} (exact, brute force)"""
    t = s if t is None else t
    shift = Nruns(s) + Nruns(t)
    degs = [deg_of(case, s, w) + shift for w in bijections(case, s, t)]
    lo = min(degs)
    if lo > 0:
        return 0, lo
    M = max(0, -lo // 2)
    S = Sseries(case.nblack, runlens(s), runlens(t), M)
    tot = sum(S[-dg // 2] for dg in degs if dg <= 0 and dg % 2 == 0)
    return tot, lo


# ------------------------------------------------------------------------------------------------ vectorised over a block
class VBlock:
    """all degrees of self-bijections, vectorised (F21c_positivity.Block style)"""

    def __init__(self, case, states):
        self.case = case
        s0 = states[0]
        cols = sorted(case.ncol)
        labels = [("b", c, i) for c in cols for i in range(case.ncol[c])] + [("r", 0), ("r", 1)]
        lid = {l: i for i, l in enumerate(labels)}
        L = len(labels)
        S = len(states)
        pos = np.zeros((S, L), dtype=np.int16)
        for si, s in enumerate(states):
            cnt = Counter()
            rj = 0
            for p, x in enumerate(s):
                if x > 0:
                    pos[si, lid[("b", x, cnt[x])]] = p
                    cnt[x] += 1
                else:
                    pos[si, lid[("r", rj)]] = p
                    rj += 1
        self.pos = pos
        tok = [l[1] if l[0] == "b" else case.reds[l[1]] for l in labels]
        cd = np.array([[0 if i == j else case.d(tok[i], tok[j]) for j in range(L)] for i in range(L)], dtype=np.int64)
        self.cd = cd
        perms = []
        blocks = [[lid[("b", c, i)] for i in range(case.ncol[c])] for c in cols]
        for combo in itertools.product(*[itertools.permutations(b) for b in blocks]):
            w = list(range(L))
            for b, im in zip(blocks, combo):
                for x, y in zip(b, im):
                    w[x] = y
            perms.append(np.array(w))
        self.perms = perms
        self.L = L

    def self_degrees(self, I):
        """(|I|, #perms) degrees of the self-bijections w of s_i (label l -> label w(l))"""
        P = self.pos[I].astype(np.int64)
        U = np.sign(P[:, None, :] - P[:, :, None])          # U[x, y] = sign(pos y - pos x)
        C0 = int(np.triu(self.cd, 1).sum())
        F = self.cd[None] * U
        out = np.zeros((len(I), len(self.perms)), dtype=np.int64)
        for k, w in enumerate(self.perms):
            Uw = U[:, w][:, :, w]
            tot = 2 * C0 - (F * Uw).sum(axis=(1, 2))
            out[:, k] = tot // 4
        return out


def whole_flags(case, states, chunk=20000):
    """for each state: (q0 coefficient of G_ss, lowest exponent)"""
    VB = VBlock(case, states)
    res = []
    for c0 in range(0, len(states), chunk):
        I = list(range(c0, min(len(states), c0 + chunk)))
        D = VB.self_degrees(I)
        for i, si in enumerate(I):
            s = states[si]
            shift = 2 * Nruns(s)
            dg = D[i] + shift
            lo = int(dg.min())
            if lo > 0:
                res.append((0, lo))
                continue
            M = -lo // 2
            S = Sseries(case.nblack, runlens(s), runlens(s), M)
            res.append((int(sum(S[-x // 2] for x in dg if x <= 0 and x % 2 == 0)), lo))
    return res


def validate(name):
    case = Case(name)
    states = list(case.block_states())
    log("%s: content %s, %d black strands, %d block states" % (name, case.content, case.nblack, len(states)))
    fl = whole_flags(case, states)
    whole = [s for s, (c, lo) in zip(states, fl) if c == 1]
    neg = Counter(lo for (c, lo) in fl if c == 1)
    log("whole states (q^0 coefficient of G_ss = 1): %d; lowest exponent of G_ss among them: %s" % (len(whole), dict(neg)))
    d = json.load(open(os.path.join(HERE, "23_data", "wholebig_%s.json" % name)))
    r5 = set()
    for kind in ("ordinary", "divided"):
        for nm, lst in d[kind].items():
            for x in lst:
                r5.add(case.parse(x))
    W = set(whole)
    log("round 5 whole + divided-whole states: %d; mine: %d; common %d; only round 5 %d; only mine %d" % (
        len(r5), len(W), len(W & r5), len(r5 - W), len(W - r5)))
    for x in list(r5 - W)[:5]:
        log("   only round 5:", case.fmt(x))
    for x in list(W - r5)[:5]:
        log("   only mine:", case.fmt(x))
    return case, states, fl, d




# ------------------------------------------------------------------------------------------------ commutation classes
def commutes(case, a, b):
    """adjacent strands a, b can be swapped by an invertible crossing (psi^2 = 1): different, non-interacting"""
    if a < 0 and b < 0:
        return False                      # reds never cross
    return a != b and case.d(a, b) == 0


def lexnf(case, s):
    """lexicographic normal form of the commutation class (trace) of s (greedy: smallest letter that can move first)"""
    rest = list(s)
    out = []
    while rest:
        best = None
        for i, x in enumerate(rest):
            if all(commutes(case, y, x) for y in rest[:i]):
                if best is None or x < rest[best]:
                    best = i
        out.append(rest.pop(best))
    return tuple(out)


def pair_q0(case, pairs):
    """[q^0] G_{st} for a list of pairs (exact; vectorised over the bijections of each pair via numpy)"""
    out = []
    for s, t in pairs:
        out.append(g0(case, s, t)[0])
    return out


class PairDeg:
    """degrees of all bijections s_i -> t_j for lists of states (vectorised)"""

    def __init__(self, case, states):
        self.VB = VBlock(case, states)
        P = self.VB.pos.astype(np.int64)
        self.U = np.sign(P[:, None, :] - P[:, :, None])
        self.C0 = int(np.triu(self.VB.cd, 1).sum())
        self.F = (self.VB.cd[None] * self.U).reshape(len(states), -1)
        self.states = states

    def degrees(self, I, J):
        L = self.VB.L
        out = np.zeros((len(I), len(J), len(self.VB.perms)), dtype=np.int64)
        Fi = self.F[I]
        for k, w in enumerate(self.VB.perms):
            G = self.U[J][:, w][:, :, w].reshape(len(J), L * L)
            out[:, :, k] = (2 * self.C0 - Fi @ G.T) // 4
        return out

    def q0(self, I, J):
        """[q^0] G_{s_i t_j} (exact) as an int array"""
        case = self.VB.case
        D = self.degrees(I, J)
        NI = np.array([Nruns(self.states[i]) for i in I])
        NJ = np.array([Nruns(self.states[j]) for j in J])
        D = D + NI[:, None, None] + NJ[None, :, None]
        res = np.zeros((len(I), len(J)), dtype=np.int64)
        lo = D.min(axis=2)
        for a, b in np.argwhere(lo <= 0):
            s, t = self.states[I[a]], self.states[J[b]]
            M = int(-lo[a, b] // 2)
            S = Sseries(case.nblack, runlens(s), runlens(t), M)
            res[a, b] = sum(S[-int(x) // 2] for x in D[a, b] if x <= 0 and x % 2 == 0)
        return res, lo


def classes_validate(name):
    case, states, fl, d = validate(name)
    whole = [s for s, (c, lo) in zip(states, fl) if c == 1]
    lab = {}
    for kind in ("ordinary", "divided"):
        for nm, lst in d[kind].items():
            for x in lst:
                lab[case.parse(x)] = nm
    # commutation classes
    cc = defaultdict(list)
    for s in whole:
        cc[lexnf(case, s)].append(s)
    bad_cc = sum(1 for v in cc.values() if len(set(lab[s] for s in v)) > 1)
    log("commutation classes of whole states: %d; classes containing two round-5 types: %d" % (len(cc), bad_cc))
    reps = [v[0] for v in cc.values()]
    PD = PairDeg(case, reps)
    # star test inside each round-5 type and all pairs of type representatives
    bytype = defaultdict(list)
    for i, s in enumerate(reps):
        bytype[lab[s]].append(i)
    star_bad = 0
    star_n = 0
    for nm, idx in bytype.items():
        r, _ = PD.q0([idx[0]], idx)
        star_n += len(idx)
        star_bad += int((r[0] != 1).sum())
    first = [idx[0] for nm, idx in sorted(bytype.items())]
    r, lo = PD.q0(first, first)
    offd = r - np.diag(np.diag(r))
    log("iso test [q^0]G_st: within round-5 types (star from the first class): %d of %d pairs not = 1; between the %d "
        "type representatives: diagonal all 1: %s, off-diagonal non-zero: %d; lowest exponent off-diagonal >= 1: %s" % (
            star_bad, star_n, len(first), bool((np.diag(r) == 1).all()), int((offd != 0).sum()),
            bool((lo + np.eye(len(first), dtype=np.int64) * 10 ** 6 >= 1).all())))
    log("commutation classes per type: %s" % dict(Counter(len(v) for v in bytype.values())))
    return case, whole, cc, lab



# ------------------------------------------------------------------------------------------------ whole block runs (new cases)
def multiset_words(content):
    """all words with the given letter multiplicities {c: m}, as an int8 array (lexicographic)"""
    cols = sorted(content)
    n = sum(content.values())
    out = []
    cur = [0] * n
    left = dict(content)

    def rec(i):
        if i == n:
            out.append(list(cur))
            return
        for c in cols:
            if left[c]:
                left[c] -= 1
                cur[i] = c
                rec(i + 1)
                left[c] += 1
    rec(0)
    return np.array(out, dtype=np.int8)


class Labels:
    def __init__(self, case):
        self.case = case
        cols = sorted(case.ncol)
        self.labels = [("b", c, i) for c in cols for i in range(case.ncol[c])] + [("r", 0), ("r", 1)]
        self.lid = {l: i for i, l in enumerate(self.labels)}
        self.L = len(self.labels)
        tok = [l[1] if l[0] == "b" else case.reds[l[1]] for l in self.labels]
        self.tok = tok
        self.cd = np.array([[0 if i == j else case.d(tok[i], tok[j]) for j in range(self.L)] for i in range(self.L)],
                           dtype=np.int64)
        perms = []
        blocks = [[self.lid[("b", c, i)] for i in range(case.ncol[c])] for c in cols]
        for combo in itertools.product(*[itertools.permutations(b) for b in blocks]):
            w = list(range(self.L))
            for b, im in zip(blocks, combo):
                for x, y in zip(b, im):
                    w[x] = y
            perms.append(np.array(w))
        self.perms = perms
        self.C0 = int(np.triu(self.cd, 1).sum())

    def pos_of_words(self, words, r1, r2):
        """label positions (nw x L) for black words with reds at state positions r1 < r2"""
        nw, nb = words.shape
        pos = np.zeros((nw, self.L), dtype=np.int16)
        cnt = {c: np.zeros(nw, dtype=np.int64) for c in self.case.ncol}
        for p in range(nb):
            sp = p + (1 if p >= r1 else 0) + (1 if p >= r2 - 1 else 0)
            col = words[:, p]
            for c in self.case.ncol:
                m = col == c
                if m.any():
                    for i in range(self.case.ncol[c]):
                        mm = m & (cnt[c] == i)
                        pos[mm, self.lid[("b", c, i)]] = sp
                    cnt[c][m] += 1
        pos[:, self.lid[("r", 0)]] = r1
        pos[:, self.lid[("r", 1)]] = r2
        return pos

    def self_degrees(self, pos):
        P = pos.astype(np.int64)
        U = np.sign(P[:, None, :] - P[:, :, None]).astype(np.int8)
        F = (self.cd[None] * U).astype(np.int8)
        out = np.zeros((len(pos), len(self.perms)), dtype=np.int64)
        for k, w in enumerate(self.perms):
            if (w == np.arange(self.L)).all():
                continue
            Uw = U[:, w][:, :, w]
            tot = 2 * self.C0 - np.einsum("sxy,sxy->s", F.astype(np.int32), Uw.astype(np.int32))
            out[:, k] = tot // 4
        return out


def state_tuple(case, word, r1, r2):
    s, wi = [], 0
    for p in range(len(word) + 2):
        if p == r1:
            s.append(case.reds[0])
        elif p == r2:
            s.append(case.reds[1])
        else:
            s.append(int(word[wi]))
            wi += 1
    return tuple(s)


def whole_in_block(case, chunk=50000, keep=True):
    """all whole states of the block.  By Lemma 26.4, [q^0] G_ss = 1 iff deg psi_w + 2 N_s > 0 for every colour-preserving
    self-bijection w of s outside the run group S_runs(s) (w in S_runs iff it maps every strand into its own run).
    Vectorised over the block (chunks of black words x red positions)."""
    Lb = Labels(case)
    words = multiset_words(case.ncol)
    nb = case.nblack
    whole = []
    nstates = 0
    stats = Counter()
    lab_is_black = np.array([l[0] == "b" for l in Lb.labels])
    for r1 in range(nb + 2):
        for r2 in range(r1 + 1, nb + 2):
            for c0 in range(0, len(words), chunk):
                Wc = words[c0:c0 + chunk]
                ns = len(Wc)
                pos = Lb.pos_of_words(Wc, r1, r2)
                D = Lb.self_degrees(pos)
                nstates += ns
                # state words
                st = np.zeros((ns, nb + 2), dtype=np.int16)
                bcols = [p for p in range(nb + 2) if p not in (r1, r2)]
                st[:, bcols] = Wc
                st[:, r1] = case.reds[0]
                st[:, r2] = case.reds[1]
                start = np.ones((ns, nb + 2), dtype=bool)
                start[:, 1:] = (st[:, 1:] != st[:, :-1]) | (st[:, 1:] < 0)
                rid = np.cumsum(start, axis=1)                          # run id per position
                lrid = np.take_along_axis(rid, pos.astype(np.int64), axis=1)   # run id per label
                # N_s = sum over runs k(k-1)/2 = number of pairs of positions in the same run
                same = (rid[:, :, None] == rid[:, None, :]) & (st[:, :, None] > 0)
                N = (same.sum(axis=(1, 2)) - (st > 0).sum(axis=1)) // 2
                ok = np.ones(ns, dtype=bool)
                for k, w in enumerate(Lb.perms):
                    inr = (lrid[:, w] == lrid).all(axis=1)
                    ok &= inr | (D[:, k] + 2 * N > 0)
                for i in np.nonzero(ok)[0]:
                    s = tuple(int(x) for x in st[i])
                    if keep:
                        whole.append(s)
                    stats[runlens(s)] += 1
    return whole, nstates, stats


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def min_pair_exponent(case, reps, chunk=400):
    """matrix lo[i, j] = min over bijections w: r_i -> r_j of deg psi_w + N_{r_i} + N_{r_j}  (float BLAS, exact for small
    integers).  By Lemma 26.4 / Prop. 26.3: for whole r_i, r_j, lo <= 0 iff A g_{r_i} = A g_{r_j} (then lo = 0)."""
    Lb = Labels(case)
    R = len(reps)
    L = Lb.L
    pos = np.zeros((R, L), dtype=np.int64)
    for si, s in enumerate(reps):
        cnt = Counter()
        rj = 0
        for p_, x in enumerate(s):
            if x > 0:
                pos[si, Lb.lid[("b", x, cnt[x])]] = p_
                cnt[x] += 1
            else:
                pos[si, Lb.lid[("r", rj)]] = p_
                rj += 1
    U = np.sign(pos[:, None, :] - pos[:, :, None]).astype(np.float64)
    F = (Lb.cd[None] * U).reshape(R, L * L)
    Nr = np.array([Nruns(s) for s in reps], dtype=np.int64)
    lo = np.full((R, R), 10 ** 9, dtype=np.int64)
    Uw = [U[:, w][:, :, w].reshape(R, L * L) for w in Lb.perms]
    for a0 in range(0, R, chunk):
        I = slice(a0, min(R, a0 + chunk))
        Fi = F[I]
        for G in Uw:
            dg = np.rint((2 * Lb.C0 - Fi @ G.T) / 4).astype(np.int64)
            np.minimum(lo[I], dg, out=lo[I])
    lo += Nr[:, None] + Nr[None, :]
    return lo


def classify(case, whole):
    """isomorphism classes of whole states: commutation classes (lexicographic normal form), then all pairs of class
    representatives with the minimum criterion"""
    cc = defaultdict(list)
    for s in whole:
        cc[lexnf(case, s)].append(s)
    keys = sorted(cc)
    reps = [cc[k][0] for k in keys]
    lo = min_pair_exponent(case, reps)
    R = len(reps)
    assert (np.diag(lo) == 0).all(), "diagonal: whole states have lo(s, s) = 0"
    neg = int((lo < 0).sum())
    uf = UF(R)
    for i, j in np.argwhere(lo <= 0):
        uf.union(int(i), int(j))
    cl = defaultdict(list)
    for i in range(R):
        cl[uf.find(i)].append(i)
    # transitivity check (positivity predicts: within a class all pairs lo = 0, between classes lo >= 1)
    lab = np.array([uf.find(i) for i in range(R)])
    samecl = lab[:, None] == lab[None, :]
    nontrans = int(((lo > 0) & samecl).sum())
    return dict(cc=cc, keys=keys, reps=reps, classes=[[keys[i] for i in v] for v in cl.values()], lo_neg=neg,
                nontransitive=nontrans, lo=lo, label=lab)

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "validate":
        classes_validate(a[1])
    elif a[0] == "run":
        name = a[1]
        case = Case(name)
        log("%s: content %s (%d black strands), colours %s, reds W%d W%d; predicted number of simples %s" % (
            name, case.content, case.nblack, case.ncol, -case.reds[0], -case.reds[1], PREDICTED_TYPES.get(name)))
        w, ns, st = whole_in_block(case)
        log("block: %d states; whole states %d; by run pattern %s" % (ns, len(w), dict(sorted(st.items()))))
        res = classify(case, w)
        ncl = len(res["classes"])
        log("commutation classes %d; isomorphism classes %d (pairs with lo < 0: %d; non-transitive pairs: %d)" % (
            len(res["cc"]), ncl, res["lo_neg"], res["nontransitive"]))
        log("RESULT %s: whole-state classes %d, predicted %s: %s" % (name, ncl, PREDICTED_TYPES.get(name),
                                                                     "EQUAL" if ncl == PREDICTED_TYPES.get(name) else "DIFFERENT"))
        cls = []
        for v in res["classes"]:
            mem = [s for k in v for s in res["cc"][k]]
            best = min(mem, key=lambda s: (len(runlens(s)), sum(runlens(s)), s))
            cls.append(dict(reps=[case.fmt(k) for k in v], member=case.fmt(best), nstates=len(mem),
                            maxrun=max(max((kk for (_, kk) in runs(s)), default=1) for s in mem),
                            ordinary=any(not runlens(s) for s in mem),
                            minruns=min(len(runlens(s)) for s in mem)))
        log("classes by number of commutation classes: %s; with an ordinary (run-free) whole state: %d; by maximal run "
            "length of a member: %s" % (dict(Counter(len(c["reps"]) for c in cls)), sum(c["ordinary"] for c in cls),
                                        dict(Counter(c["maxrun"] for c in cls))))
        json.dump(dict(case=name, content=case.content, nstates=ns, nwhole=len(w), classes=cls),
                  open(os.path.join(HERE, "26_data", "whole_%s.json" % name), "w"))
    elif a[0] == "fromiso":
        # whole_CASE.json from the scalable pipeline (26_dfs.py + 26_isocount.py: exactly whole normal forms, iso classes)
        import gzip
        name = a[1]
        case = Case(name)
        d = json.load(gzip.open(os.path.join(HERE, "26_data", "iso_%s.json.gz" % name), "rt"))
        cls = []
        for v in d["classes"]:
            mem = [case.parse(x) for x in v]
            best = min(mem, key=lambda s: (len(runlens(s)), sum(runlens(s)), s))
            cls.append(dict(reps=v, member=case.fmt(best), nstates=None, ordinary=any(not runlens(s) for s in mem)))
        json.dump(dict(case=name, content=case.content, source="26_isocount (normal forms)", classes=cls),
                  open(os.path.join(HERE, "26_data", "whole_%s.json" % name), "w"))
        log("%s: %d classes written" % (name, len(cls)))
    elif a[0] == "blockcheck":
        case = Case(a[1])
        w, ns, st = whole_in_block(case)
        states = list(case.block_states())
        fl = whole_flags(case, states)
        w0 = set(s for s, (c, lo) in zip(states, fl) if c == 1)
        log("%s: %d states; vectorised min-criterion whole %d; q0-criterion whole %d; equal sets: %s; run patterns %s" % (
            a[1], ns, len(w), len(w0), set(w) == w0, dict(st)))
