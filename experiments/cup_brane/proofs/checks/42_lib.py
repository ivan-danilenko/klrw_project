"""
42 (front 42: D_6 omega_6 preparation) -- shared library: a BASE-POINT ("walker") engine for the polynomial representation,
the run-4 divided-power idempotent, complement idempotents as expressions, case data for D_6 omega_6 and for front 39's
cases (so that 39's results can be reproduced).

Provenance (copied and rewritten, not imported; SHA-256 of the sources at the time of copying):
  * 39_lib.py  (front 39's engine; G ordering, value sets, letters, dots, divided powers of runs of length 2, 3,
    push-pull words, rep tables, modular helpers) -- SHA-256 printed by `python3 42_lib.py sha`;
  * 39_idem.py (decompose, the splitting formula of 35 Thm 35.2) -- idem.
Imported READ-ONLY (allowed): R32_lib (double cosets, bubble-sort words, block reversal, runs, state parsing).

THE WALKER (new).  An operator a: s -> t acts on V_s by f |-> sum_pi c_pi(y) f^pi (01 Def. A.2, right action); pi runs
over the colour-preserving bijections s -> t, identified with g in G = prod_c S_{n_c} as in 39 (39_lib docstring).  For
a product P = F_1 F_2 ... F_m ("first F_1"), with F_i: s_{i-1} -> s_i, the composition rule of 39 ("first A then B":
C[sigma o pi](g) = A[pi](g o sigma) B[sigma](g)) gives, at the base point e,
        P[sigma_m o ... o sigma_1](e) = prod_i F_i[sigma_i](sigma_m o ... o sigma_{i+1}),
so P at the base point is computed RIGHT TO LEFT with a state  h |-> value  (h in G is at the same time the partial key
and the point at which the next factor is evaluated):  S'[h o sigma] += S[h] * F[sigma](h).  The cost is
sum_i |S_i| * |supp F_i| vector operations of length Q -- no operator is ever stored on a full G-orbit.  Starting from
another state (e.g. {g: 1}) gives P at the point g (keys g^{-1} o h).  Exact modulo P = 2^31 - 1 (as 39's engine).
Classes on M_{s_0} (run-symmetric inputs): rep_table(s_0)[h].

Divided powers (26 Def. 26.1; r = 1): a run of length k at positions p0..p0+k-1 carries
        e_k = x_{p0}^{k-1} x_{p0+1}^{k-2} ... x_{p0+k-2} psi_{w_0}     (dots first, then a reduced word of w_0 in S_k),
for k = 2, 3 the elements of 39 / 35 / 26 (x_i psi_i; x_i^2 x_{i+1} psi_i psi_{i+1} psi_i) and for k = 4 NEW here
(x^3 x^2 x psi_1 psi_2 psi_1 psi_3 psi_2 psi_1, letters shifted to the run) -- 42 §1.
"""
import os
import sys
import json
import gzip
import time
import hashlib
import itertools
import random
import resource
from collections import defaultdict, Counter
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R32_lib as RL  # noqa: E402  (read-only)

DATA = os.path.join(HERE, "42_data")
LOGS = os.path.join(HERE, "42_logs")
SCRATCH = "/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad"
PARTS = os.path.join(SCRATCH, "42_parts")
P = 2147483647
CASES = {"A3_w2": ("A", 3), "A4_w2": ("A", 4), "A5_w2": ("A", 5), "A5_w3": ("A", 5), "D4_w1": ("D", 4),
         "D5_w1": ("D", 5), "D5_w5": ("D", 5), "D6_w1": ("D", 6), "A6_w3": ("A", 6), "D6_w6": ("D", 6)}
T0 = time.time()


def log(*a):
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print("[%7.1fs]" % (time.time() - T0), *a, "{%.2f GB}" % (r / 2 ** 30), flush=True)


def jload(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return json.load(f)


def jdump(obj, path):
    """ATOMIC write [after R42, repair 2]: the data go to a temporary file in the same directory (name
    '.<basename>.tmp<pid>'), which is flushed to disk and then renamed onto PATH (os.replace is atomic on one file
    system).  So PATH is either absent, the previous complete version, or the new complete version -- never a truncated
    file, also if the process is killed during the write."""
    op = gzip.open if path.endswith(".gz") else open
    d, b = os.path.split(os.path.abspath(path))
    tmp = os.path.join(d, ".%s.tmp%d" % (b, os.getpid()))
    try:
        with op(tmp, "wt") as f:
            json.dump(obj, f)
        with open(tmp, "rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def atomic_text(text, path):
    """atomic write of a small text file (same scheme as jdump)"""
    d, b = os.path.split(os.path.abspath(path))
    tmp = os.path.join(d, ".%s.tmp%d" % (b, os.getpid()))
    try:
        with open(tmp, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def print_pred(path):
    data = open(path, "rb").read()
    log("PREDICTION FILE %s  SHA-256 %s" % (path, hashlib.sha256(data).hexdigest()))
    for line in data.decode().splitlines():
        print("   | " + line)
    sys.stdout.flush()


parse_state = RL.parse_state
state_text = RL.state_text
runs = RL.runs
bubble = RL.bubble
block_reversal = RL.block_reversal
edges = RL.edges
Nruns = RL.Nruns


def inverse(d):
    dinv = [None] * len(d)
    for p, q in enumerate(d):
        dinv[q] = p
    return dinv


def ncc_of(s, d):
    L = len(s)
    return sum(1 for p in range(L) for q in range(p + 1, L) if s[p] > 0 and s[p] == s[q] and d[p] > d[q])


def cosets(adj, s, t):
    """all double cosets s -> t (R32_lib.double_cosets), sorted by (delta, d) (= 39 / 35_lib.cosets_upto order)"""
    out = RL.double_cosets(adj, s, t)
    out.sort(key=lambda c: (c["delta"], c["d"]))
    return out


def cosets_low(adj, s, t, dmax=2):
    """the double cosets s -> t with delta <= dmax, in the order (delta, d), as slim dicts {d, delta, Nd}, plus min delta
    over ALL cosets.  Same enumeration as R32_lib.double_cosets (contingency matrices per colour, the same run-minimal
    representative d), with deg psi_d vectorised over all cosets (numpy); validated against R32_lib in 42_selftest
    (`cosets`)."""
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
            for row in RL.compositions_bounded(rows[i], rem):
                rec(i + 1, [a - b for a, b in zip(rem, row)], acc + [row])
        rec(0, list(colsums), [])
        return res
    L_ = len(s)
    redS = [p for p, a in enumerate(s) if a < 0]
    redT = [p for p, a in enumerate(t) if a < 0]
    # per colour: the list of (partial d on the positions of that colour, N_d contribution)
    percol = []
    for c in cols:
        opts = []
        for m in matrices([rs[k][2] for k in Rs[c]], [rt[k][2] for k in Rt[c]]):
            dpart = {}
            Nd = 0
            for i, ks in enumerate(Rs[c]):
                _, p0, ln = rs[ks]
                k = 0
                for j, kt in enumerate(Rt[c]):
                    off = sum(m[i2][j] for i2 in range(i))
                    for x in range(m[i][j]):
                        dpart[p0 + k] = rt[kt][1] + off + x
                        k += 1
                    Nd += m[i][j] * (m[i][j] - 1) // 2
            opts.append((dpart, Nd))
        percol.append(opts)
    combos = list(itertools.product(*percol))
    n = len(combos)
    D = np.zeros((n, L_), dtype=np.int64)
    for a, b in zip(redS, redT):
        D[:, a] = b
    NdA = np.zeros(n, dtype=np.int64)
    for r, combo in enumerate(combos):
        for dpart, Nd in combo:
            for p, v in dpart.items():
                D[r, p] = v
            NdA[r] += Nd
    Wm = np.array([[RL.cross_deg(adj, s[p], s[q]) if q > p else 0 for q in range(L_)] for p in range(L_)],
                  dtype=np.int64)
    deg = np.zeros(n, dtype=np.int64)
    for p in range(L_):
        for q in range(p + 1, L_):
            if Wm[p, q]:
                deg += Wm[p, q] * (D[:, p] > D[:, q])
    delta = deg - RL.Nruns(s) - RL.Nruns(t) + 2 * NdA
    sel = np.nonzero(delta <= dmax)[0]
    out = [dict(d=[int(v) for v in D[r]], delta=int(delta[r]), Nd=int(NdA[r])) for r in sel]
    out.sort(key=lambda c: (c["delta"], c["d"]))
    return out, int(delta.min())


def swap(s, i):
    t = list(s)
    t[i - 1], t[i] = t[i], t[i - 1]
    return tuple(t)


W0WORD = {1: [], 2: [1], 3: [1, 2, 1], 4: [1, 2, 1, 3, 2, 1]}     # reduced words of w_0 in S_k (bubble sort of the reversal)


# ------------------------------------------------------------------------------------------------ modular helpers
def inv_mod_arr(a):
    a = a % P
    res = np.ones_like(a)
    base = a.copy()
    e = P - 2
    while e:
        if e & 1:
            res = (res * base) % P
        base = (base * base) % P
        e >>= 1
    return res


def fr_mod(c):
    c = Fraction(c)
    return (c.numerator % P) * pow(c.denominator % P, P - 2, P) % P


def ratrec(a):
    a = int(a) % P
    r0, r1 = P, a
    s0, s1 = 0, 1
    bound = int((P // 2) ** 0.5)
    while r1 > bound:
        qq = r0 // r1
        r0, r1 = r1, r0 - qq * r1
        s0, s1 = s1, s0 - qq * s1
    if s1 == 0 or abs(s1) > bound:
        return None
    return Fraction(r1, s1) if s1 > 0 else Fraction(-r1, -s1)


def rank_mod(rows):
    """rank mod P and the RREF basis of the LEFT kernel of the matrix with these rows (numpy, int64)"""
    k = len(rows)
    if k == 0:
        return 0, []
    A = np.array([[int(x) % P for x in r] for r in rows], dtype=object) if False else None
    M = [[int(x) % P for x in r] + [1 if j == i else 0 for j in range(k)] for i, r in enumerate(rows)]
    ncol = len(rows[0])
    r = 0
    for c in range(ncol):
        pr = None
        for i in range(r, k):
            if M[i][c]:
                pr = i
                break
        if pr is None:
            continue
        M[r], M[pr] = M[pr], M[r]
        iv = pow(M[r][c], P - 2, P)
        M[r] = [(x * iv) % P for x in M[r]]
        for i in range(k):
            if i != r and M[i][c]:
                f = M[i][c]
                Mr = M[r]
                M[i] = [(x - f * y) % P for x, y in zip(M[i], Mr)]
        r += 1
        if r == k:
            break
    ker = [M[i][ncol:] for i in range(r, k)]
    return r, rref_mod(ker)


def rref_mod(rows):
    M = [[int(x) % P for x in r] for r in rows]
    if not M:
        return []
    ncol = len(M[0])
    r = 0
    for c in range(ncol):
        pr = None
        for i in range(r, len(M)):
            if M[i][c]:
                pr = i
                break
        if pr is None:
            continue
        M[r], M[pr] = M[pr], M[r]
        iv = pow(M[r][c], P - 2, P)
        M[r] = [(x * iv) % P for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c]:
                f = M[i][c]
                Mr = M[r]
                M[i] = [(x - f * y) % P for x, y in zip(M[i], Mr)]
        r += 1
        if r == len(M):
            break
    return M[:r]


def solve_mod(N, rhs):
    """x with x N = rhs mod P (N square); None if singular"""
    b = len(N)
    M = [[N[j][i] % P for j in range(b)] + [rhs[i] % P] for i in range(b)]
    for c in range(b):
        pr = None
        for i in range(c, b):
            if M[i][c]:
                pr = i
                break
        if pr is None:
            return None
        M[c], M[pr] = M[pr], M[c]
        iv = pow(M[c][c], P - 2, P)
        M[c] = [(x * iv) % P for x in M[c]]
        for i in range(b):
            if i != c and M[i][c]:
                f = M[i][c]
                M[i] = [(x - f * y) % P for x, y in zip(M[i], M[c])]
    return [M[i][b] for i in range(b)]


def left_kernel_frac(Xm, k):
    if k == 0:
        return []
    b = len(Xm[0]) if Xm else 0
    M = [[Fraction(x) for x in Xm[i]] + [Fraction(int(i == j)) for j in range(k)] for i in range(k)]
    r = 0
    for c in range(b):
        pr = next((i for i in range(r, k) if M[i][c] != 0), None)
        if pr is None:
            continue
        M[r], M[pr] = M[pr], M[r]
        iv = 1 / M[r][c]
        M[r] = [x * iv for x in M[r]]
        for i in range(k):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [x - f * y for x, y in zip(M[i], M[r])]
        r += 1
    return rref_frac([row[b:] for row in M[r:]])


def rref_frac(rows):
    M = [[Fraction(x) for x in r] for r in rows]
    if not M:
        return []
    ncol = len(M[0])
    r = 0
    for c in range(ncol):
        pr = next((i for i in range(r, len(M)) if M[i][c] != 0), None)
        if pr is None:
            continue
        M[r], M[pr] = M[pr], M[r]
        iv = 1 / M[r][c]
        M[r] = [x * iv for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [x - f * y for x, y in zip(M[i], M[r])]
        r += 1
    return M[:r]


def frac_rows_mod(rows):
    return [[fr_mod(x) for x in r] for r in rows]


# ------------------------------------------------------------------------------------------------ the walker engine
class Eng:
    """G, its multiplication table, Q value sets (same ordering and same random values as 39_lib.Eng for the same seed,
    so that values can be compared with front 39's engine), and the right-to-left base-point walker."""

    def __init__(self, ct, colour_counts, Q=8, seed=39):
        self.ct = ct
        self.adj = edges(ct)
        self.cols = sorted(colour_counts)
        self.nc = dict(colour_counts)
        self.ci = {c: i for i, c in enumerate(self.cols)}
        perms = [list(itertools.permutations(range(self.nc[c]))) for c in self.cols]
        self.G = [tuple(x) for x in itertools.product(*perms)]
        self.nG = nG = len(self.G)
        self.gidx = {g: i for i, g in enumerate(self.G)}
        # multiplication table via per-colour composition tables (mixed radix; itertools.product order = last fastest)
        sizes = [len(p) for p in perms]
        strides = [int(np.prod(sizes[i + 1:])) for i in range(len(sizes))]
        digit = np.zeros((nG, len(sizes)), dtype=np.int64)
        for j, st in enumerate(strides):
            digit[:, j] = (np.arange(nG) // st) % sizes[j]
        self.mul = np.zeros((nG, nG), dtype=np.int32)
        for j, pl in enumerate(perms):
            pidx = {p: i for i, p in enumerate(pl)}
            comp = np.array([[pidx[tuple(a[bk] for bk in b)] for b in pl] for a in pl], dtype=np.int64)
            self.mul += (comp[digit[:, j][:, None], digit[:, j][None, :]] * strides[j]).astype(np.int32)
        self.e = self.gidx[tuple(tuple(range(self.nc[c])) for c in self.cols)]
        self.inv = np.argmax(self.mul == self.e, axis=1).astype(np.int64)
        self.Q = Q
        rnd = random.Random(seed)
        self.V = []
        for q in range(Q):
            vc = {}
            for c in self.cols:
                vals = []
                while len(vals) < self.nc[c]:
                    x = rnd.randrange(2, P - 1)
                    if x not in vals:
                        vals.append(x)
                vc[c] = vals
            self.V.append(vc)
        # VAL[(c, k)][g, q] = V[q][c][g_c(k)]
        Garr = [np.array([g[self.ci[c]] for g in self.G], dtype=np.int64) for c in self.cols]
        self.VAL = {}
        for c in self.cols:
            vq = np.array([self.V[q][c] for q in range(Q)], dtype=np.int64)        # (Q, n_c)
            for k in range(self.nc[c]):
                self.VAL[(c, k)] = vq[:, Garr[self.ci[c]][:, k]].T.copy()      # (nG, Q)
        self._iv = {}
        self._pk = {}
        self._rep = {}
        self._tau = {}
        self.nops = 0

    # ----- states
    def pk(self, s):
        if s not in self._pk:
            cnt = defaultdict(int)
            out = []
            for a in s:
                if a > 0:
                    out.append((a, cnt[a]))
                    cnt[a] += 1
                else:
                    out.append(None)
            self._pk[s] = out
        return self._pk[s]

    def invdiff(self, c, k1, k2):
        key = (c, k1, k2)
        if key not in self._iv:
            self._iv[key] = inv_mod_arr(self.VAL[(c, k1)] - self.VAL[(c, k2)])
        return self._iv[key]

    def tau(self, c, k1, k2):
        key = (c, k1, k2)
        if key not in self._tau:
            g = [list(range(self.nc[cc])) for cc in self.cols]
            g[self.ci[c]][k1], g[self.ci[c]][k2] = k2, k1
            self._tau[key] = self.gidx[tuple(tuple(x) for x in g)]
        return self._tau[key]

    def gindex(self, pi, s, t):
        ps, pt = self.pk(s), self.pk(t)
        g = [[None] * self.nc[c] for c in self.cols]
        for p, x in enumerate(ps):
            if x is None:
                continue
            c, k = x
            c2, k2 = pt[pi[p]]
            assert c2 == c
            g[self.ci[c]][k] = k2
        return self.gidx[tuple(tuple(x) for x in g)]

    def rep_table(self, s):
        ps = self.pk(s)
        sig = tuple((c, ps[p0][1], ln) for (c, p0, ln) in runs(s) if ln > 1)
        if sig not in self._rep:
            per = [[(c, k0, perm) for perm in itertools.permutations(range(ln))] for (c, k0, ln) in sig]
            sub = []
            for combo in itertools.product(*per):
                g = [list(range(self.nc[cc])) for cc in self.cols]
                for (c, k0, perm) in combo:
                    for i, j in enumerate(perm):
                        g[self.ci[c]][k0 + i] = k0 + j
                sub.append(self.gidx[tuple(tuple(x) for x in g)])
            sub = np.array(sub, dtype=np.int64)
            self._rep[sig] = self.mul[:, sub].min(axis=1).astype(np.int64)
        return self._rep[sig]

    # ----- walker states: (H int64 (n,), V int64 (n, Q)); H distinct
    def start(self, points=None):
        """walker state {e: 1} (base point), or {g: 1} for g in points (then the result at point g has keys g^-1 o h)"""
        if points is None:
            return (np.array([self.e], dtype=np.int64), np.ones((1, self.Q), dtype=np.int64))
        raise NotImplementedError

    @staticmethod
    def merge(H, V):
        if len(H) <= 1:
            return H, V
        u, inv = np.unique(H, return_inverse=True)
        if len(u) == len(H):
            return H, V
        out = np.zeros((len(u), V.shape[1]), dtype=np.int64)
        np.add.at(out, inv, V)
        return u, out % P

    @staticmethod
    def prune(S):
        H, V = S
        nz = V.any(axis=1)
        if nz.all():
            return S
        return H[nz], V[nz]

    def letter(self, S, src, i):
        """S (state AFTER the letter) -> state before: process psi_i (1-based) applied at the state src (src -> tgt)"""
        H, V = S
        j = i - 1
        a, b = src[j], src[j + 1]
        tgt = swap(src, i)
        self.nops += 1
        if a > 0 and a == b:
            c, k = self.pk(tgt)[j]
            iv = self.invdiff(c, k, k + 1)[H]
            W = (V * iv) % P
            tau = self.tau(c, k, k + 1)
            H2 = np.concatenate([H, self.mul[H, tau].astype(np.int64)])
            V2 = np.concatenate([W, (P - W) % P])
            return self.prune(self.merge(H2, V2))
        ka = 10 ** 9 if a < 0 else a
        kb = 10 ** 9 if b < 0 else b
        if ka < kb:
            return S
        pt = self.pk(tgt)
        qq = None
        if b > 0 and a > 0:
            if (b, a) in self.adj:
                qq = (self.VAL[pt[j]][H] + self.VAL[pt[j + 1]][H]) % P
        elif b > 0 and a < 0:
            if b == -a:
                qq = self.VAL[pt[j]][H]
        elif b < 0 and a > 0:
            if a == -b:
                qq = self.VAL[pt[j + 1]][H]
        if qq is None:
            return S
        return self.prune((H, (V * qq) % P))

    def word(self, S, s, w):
        """process the word w (letters at s, first letter first) right to left; returns (state, left state s)"""
        sts = [s]
        for i in w:
            sts.append(swap(sts[-1], i))
        for idx in range(len(w) - 1, -1, -1):
            S = self.letter(S, sts[idx], w[idx])
        return S

    def dot(self, S, s, p, e=1):
        """the dot x_p^e on the state s (a factor s -> s)"""
        H, V = S
        f = self.VAL[self.pk(s)[p]][H]
        for _ in range(e):
            V = (V * f) % P
        return (H, V)

    def gdiv(self, S, s):
        """the divided-power idempotent g_s of the runs of s (a factor s -> s): per run of length k
        x_{p0}^{k-1} ... x_{p0+k-2} psi_{w_0} (dots first); k <= 4"""
        for (c, p0, ln) in runs(s):
            if ln == 1:
                continue
            if ln > 4:
                raise NotImplementedError("run of length %d" % ln)
            S = self.word(S, s, [p0 + x for x in W0WORD[ln]])
            for m in range(ln - 1):
                S = self.dot(S, s, p0 + m, ln - 1 - m)
        return S

    def pp(self, S, s, t, d):
        """the push-pull Phi_D = (g_s) psi_d psi_{w^t} g_t (bubble-sort words, block reversal; 32 §2) as a factor
        s -> t, on run-symmetric inputs (g_s omitted)"""
        S = self.gdiv(S, t)
        S = self.word(S, t, bubble(block_reversal(t, d, s)))
        S = self.word(S, s, bubble(d))
        return S

    def lin(self, *pairs):
        """sum of c_i * S_i (c_i ints mod P)"""
        Hs, Vs = [], []
        for c, (H, V) in pairs:
            if len(H):
                Hs.append(H)
                Vs.append((V * (c % P)) % P)
        if not Hs:
            return (np.zeros(0, dtype=np.int64), np.zeros((0, self.Q), dtype=np.int64))
        return self.prune(self.merge(np.concatenate(Hs), np.concatenate(Vs)))

    def classes(self, S, s):
        """final state -> {class rep (smallest g-index of h S_s): array (Q,)} (operator on M_s at the base point)"""
        H, V = S
        rep = self.rep_table(s)[H]
        out = {}
        for r, v in zip(rep.tolist(), V):
            if r in out:
                out[r] = (out[r] + v) % P
            else:
                out[r] = v.copy()
        return {k: v for k, v in out.items() if v.any()}


# ------------------------------------------------------------------------------------------------ case data
class Case:
    """types, states, combinations, arrows.
    D6_w6: 29_data/types_D6_w6.json.gz (whole, new = integral complements, new_laurent; state of a complement = its
    'source'), 29_data/arrows_D6_w6.json.gz.  Other cases: front 39's conventions (26_data/terms_CASE.json; complement
    state = first state of the combination; arrows from 39's / 34's / 36's cartan file)."""

    def __init__(self, case, Q=8, seed=39):
        self.case = case
        self.ct = CASES[case]
        if case == "D6_w6":
            ty = jload(os.path.join(HERE, "29_data", "types_D6_w6.json.gz"))
            self.nW = len(ty["whole"])
            self.st = [parse_state(s) for s in ty["whole"]]
            self.combo = [{s: 1} for s in self.st]
            self.laurent = [False] * self.nW
            for e in ty["new"]:
                self.st.append(parse_state(e["source"]))
                self.combo.append({parse_state(s): int(c) for s, c in e["combination"]})
                self.laurent.append(False)
            for e in ty["new_laurent"]:
                self.st.append(parse_state(e["source"]))
                self.combo.append({parse_state(s): {int(k): int(v) for k, v in p.items()}
                                   for s, p in e["combination"]})
                self.laurent.append(True)
            self.n = len(self.st)
            self.whole = [T < self.nW for T in range(self.n)]
            self.cover = 32805
            ar = jload(os.path.join(HERE, "29_data", "arrows_D6_w6.json.gz"))
            arrows = set()
            for T, U, c in ar["arrows"]:
                arrows.add((T, U))
                arrows.add((U, T))
            self.arrows = sorted(arrows)
            self.arrows_src = "29_data/arrows_D6_w6.json.gz"
            self.c2 = None
        else:
            tl = jload(os.path.join(HERE, "26_data", "terms_%s.json" % case))
            ty = tl["types"]
            self.n = len(ty)
            self.whole = [bool(t["member"]) for t in ty]
            self.nW = sum(self.whole)
            self.st = [parse_state(t["member"] or t["combination"][0][0]) for t in ty]
            self.combo = [{parse_state(s): int(c) for s, c in t["combination"]} for t in ty]
            self.laurent = [False] * self.n
            self.cover = tl["cover_type"]
            self.arrows = self._arrows39()
        self.aset = set(self.arrows)
        self.out = defaultdict(list)
        self.inn = defaultdict(list)
        for (a, b) in self.arrows:
            self.out[a].append(b)
            self.inn[b].append(a)
        cc = Counter(a for a in self.st[0] if a > 0)
        self.E = Eng(self.ct, cc, Q=Q, seed=seed)
        self.adj = self.E.adj

    def _arrows39(self):
        c = self.case
        for p in (os.path.join(HERE, "34_data", "cartan_%s.json.gz" % c), os.path.join(HERE, "36_data", "cartan_%s.json.gz" % c),
                  os.path.join(HERE, "39_data", "cartan_%s.json.gz" % c)):
            if os.path.exists(p):
                d = jload(p)
                self.c2 = {tuple(int(x) for x in k.split(",")): v for k, v in d["c2"].items()}
                self.arrows_src = p
                return sorted(tuple(a) for a in d["arrows"])
        d = jload(os.path.join(HERE, "26_data", "arrows_%s.json.gz" % c))
        self.c2 = None
        self.arrows_src = "26_data/arrows_%s.json.gz" % c
        return sorted(tuple(a) for a in d["arrows"])


def short_key(c):
    return len(bubble(c["d"])) - c["Nd"]


if __name__ == "__main__":
    if sys.argv[1:] == ["sha"]:
        for f in ("39_lib.py", "39_idem.py", "39_rel.py", "39_arrows.py", "39_cartan.py", "R32_lib.py"):
            print(f, sha(os.path.join(HERE, f)))
