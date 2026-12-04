"""
39 (front 39: sl_7 omega_3, a fully local pipeline for the relations) -- shared library.

Provenance (code copied and rewritten, not imported; SHA-256 of the sources at the time of copying):
  * 36_lib.py   2dc2ebad8a5274ac994e61e2c9edec9dcfd35f9af604ddc0e7ba5100336a3bb4  (EvalRep: the modular orbit evaluation of
    the polynomial representation; rewritten SPARSE here: an operator is a dict {key: array}, not a dense nG x nG array)
  * 35_lib.py   2459ef6459fb2e854d348f613a0b1cb504ac65b0716e5fad59ee70c772abe1d1  (gdiv: divided-power idempotents of runs
    of length 2 and 3; make_move; cosets_upto order)
  * 35_idem.py  0bdc41619f113201e769125a6e85a9dda1b96e61f520cca3cae7d2ad313d077f  (split_summand / split_multi / build:
    the splitting formula of 35 Thm 35.2)
  * 35_arrowrule.py f8b2a3691effb461381ca9b496951044b2d7c1d804797e652a502e30b7a16392 (Rule SHORT: shortest delta = 1 coset
    with non-zero sandwich, key l(d) - N_d, ties by the order of cosets_upto; kappa = 1)
  * 37_lib.py   62c380454435c19a7c9ce5b6a3d6738dee49e70a9fb14e0e0e6846ad1f087c3e  (norm_key, contingency)
Imported READ-ONLY (allowed): R32_lib (double cosets, bubble-sort words, block reversal, runs, state parsing).

The representation (CONVENTIONS §5, 01 Def. A.2; right action; parameters r = t = u = 1).
  * Colours c with n_c black strands; G = prod_c S_{n_c}.  A colour-preserving bijection pi: s -> t (reds in order) is
    identified with g in G: g_c(k) = rank (among the colour-c strands of t) of the image of the k-th colour-c strand of s.
    Crossings of different colours are the identity of G; a same-colour crossing of the ranks k, k+1 is a transposition.
  * Q value sets: V[q][c] = n_c distinct random residues mod the prime P.  The POINT g of a state t gives the k-th strand
    of colour c the value V[q][c][g_c(k)].  An operator s -> t, f |-> sum_pi c_pi(y) f^pi, is stored as
    {g_index(pi): array[q, point g] = c_pi(point g of t) mod P}.
  * Composition "first A (s -> t) then B (t -> u)":  (AB)_{sigma o pi}(y) = c^A_pi(y o sigma) c^B_sigma(y), and y o sigma
    at the point g of u is the point g o sigma of t; so  C[mul(sigma, pi)][:, g] += A[pi][:, mul(g, sigma)] * B[sigma][:, g].
  * M_s (run-symmetric inputs): keys are the right cosets pi S_s (S_s = permutations of ranks inside the runs of s),
    represented by their smallest g-index; on M_s the operator is sum over the classes (36/37/R32 'sym').
  * Exactness: everything is exact modulo P.  A non-zero value proves that the rational function is non-zero (the point
    is an integer point at which no denominator vanishes mod P).  A zero value at all Q x nG points proves vanishing only
    with high probability (Schwartz-Zippel).  Constants (coordinates, splitting scalars) are recovered by rational
    reconstruction and must agree at all Q value sets.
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

DATA = os.path.join(HERE, "39_data")
LOGS = os.path.join(HERE, "39_logs")
SCRATCH = "/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad"
PARTS = os.path.join(SCRATCH, "39_parts")
P = 2147483647            # 2^31 - 1
CASES = {"A3_w2": ("A", 3), "A4_w2": ("A", 4), "A5_w2": ("A", 5), "A5_w3": ("A", 5), "D4_w1": ("D", 4),
         "D5_w1": ("D", 5), "D5_w5": ("D", 5), "D6_w1": ("D", 6), "A6_w3": ("A", 6)}
T0 = time.time()


def log(*a):
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print("[%7.1fs]" % (time.time() - T0), *a, "{%.2f GB}" % (r / 2 ** 30 if sys.platform == "darwin" else r / 2 ** 20),
          flush=True)


def jload(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return json.load(f)


def jdump(obj, path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "wt") as f:
        json.dump(obj, f)


def print_pred(path):
    """SHA-256 and contents of a prediction file, printed at the top of a decisive log"""
    data = open(path, "rb").read()
    log("PREDICTION FILE %s  SHA-256 %s" % (path, hashlib.sha256(data).hexdigest()))
    for line in data.decode().splitlines():
        print("   | " + line)
    sys.stdout.flush()


parse_state = RL.parse_state
state_text = RL.state_text
runs = RL.runs
run_id = RL.run_id
Nruns = RL.Nruns
bubble = RL.bubble
block_reversal = RL.block_reversal
edges = RL.edges


def inverse(d):
    dinv = [None] * len(d)
    for p, q in enumerate(d):
        dinv[q] = p
    return dinv


def ncc_of(s, d):
    L = len(s)
    return sum(1 for p in range(L) for q in range(p + 1, L) if s[p] > 0 and s[p] == s[q] and d[p] > d[q])


def cosets(adj, s, t):
    """all double cosets s -> t (R32_lib.double_cosets), sorted by (delta, d) (35_lib.cosets_upto order)"""
    out = RL.double_cosets(adj, s, t)
    out.sort(key=lambda c: (c["delta"], c["d"]))
    return out


# ------------------------------------------------------------------------------------------------ modular helpers
def inv_mod_arr(a):
    """elementwise inverse mod P of an int64 array (Fermat, vectorised square-and-multiply)"""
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
    """rational reconstruction of a residue mod P (numerator, denominator below sqrt(P/2)); None if none"""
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
    """rank mod P and a basis of the LEFT kernel of the matrix whose rows are `rows` (lists of ints mod P).
    Returns (rank, kernel rows as lists of ints mod P, in reduced form)."""
    k = len(rows)
    if k == 0:
        return 0, []
    ncol = len(rows[0])
    M = [[int(x) % P for x in r] + [1 if j == i else 0 for j in range(k)] for i, r in enumerate(rows)]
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
    """reduced row echelon form mod P (rows: lists of ints mod P); zero rows dropped"""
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


def same_rowspace_mod(A, B):
    return rref_mod(A) == rref_mod(B)


def solve_mod(N, rhs):
    """x with x N = rhs mod P (N square, list of lists; rhs list).  None if singular."""
    b = len(N)
    # transpose: N^T x^T = rhs^T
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


# ------------------------------------------------------------------------------------------------ the engine
class Eng:
    def __init__(self, case, colour_counts, Q=16, seed=39):
        self.case = case
        self.ct = CASES[case]
        self.adj = edges(self.ct)
        self.cols = sorted(colour_counts)
        self.nc = dict(colour_counts)
        self.ci = {c: i for i, c in enumerate(self.cols)}
        perms = [list(itertools.permutations(range(self.nc[c]))) for c in self.cols]
        self.G = [tuple(x) for x in itertools.product(*perms)]
        self.nG = len(self.G)
        self.gidx = {g: i for i, g in enumerate(self.G)}

        def compose(a, b):           # (a o b)_c(k) = a_c(b_c(k))
            return tuple(tuple(ac[bk] for bk in bc) for ac, bc in zip(a, b))
        nG = self.nG
        self.mul = np.zeros((nG, nG), dtype=np.int64)          # mul[a, b] = index of a o b
        for i, a in enumerate(self.G):
            for j, b in enumerate(self.G):
                self.mul[i, j] = self.gidx[compose(a, b)]
        self.e = self.gidx[tuple(tuple(range(self.nc[c])) for c in self.cols)]
        self.inv = np.zeros(nG, dtype=np.int64)
        for i in range(nG):
            self.inv[i] = int(np.nonzero(self.mul[i] == self.e)[0][0])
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
        # vals[(c, k)][q, g] = V[q][c][g_c(k)]
        self.vals = {}
        for c in self.cols:
            for k in range(self.nc[c]):
                arr = np.zeros((Q, nG), dtype=np.int64)
                for gi, g in enumerate(self.G):
                    v = g[self.ci[c]][k]
                    for q in range(Q):
                        arr[q, gi] = self.V[q][c][v]
                self.vals[(c, k)] = arr
        # inverse differences of two ranks of one colour
        self.invdiff = {}
        for c in self.cols:
            for k1 in range(self.nc[c]):
                for k2 in range(self.nc[c]):
                    if k1 != k2:
                        self.invdiff[(c, k1, k2)] = inv_mod_arr(self.vals[(c, k1)] - self.vals[(c, k2)])
        self._pk = {}
        self._rep = {}
        self._tau = {}
        self.ONE = np.ones((Q, nG), dtype=np.int64)

    # ----- states
    def pk(self, s):
        """position -> (colour, rank) for black positions, None for reds"""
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

    def tau(self, c, k1, k2):
        """the transposition of the ranks k1, k2 of colour c (as a g-index)"""
        key = (c, k1, k2)
        if key not in self._tau:
            g = [list(range(self.nc[cc])) for cc in self.cols]
            g[self.ci[c]][k1], g[self.ci[c]][k2] = k2, k1
            self._tau[key] = self.gidx[tuple(tuple(x) for x in g)]
        return self._tau[key]

    def gindex(self, pi, s, t):
        """g-index of the colour-preserving bijection pi: s -> t (pi[p] = target position)"""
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
        """rep[g] = smallest g-index of the right coset g S_s (S_s = rank permutations inside the runs of s)"""
        ps = self.pk(s)
        sig = []
        for (c, p0, ln) in runs(s):
            if ln > 1:
                sig.append((c, ps[p0][1], ln))
        sig = tuple(sig)
        if sig not in self._rep:
            sub = []
            per = []
            for (c, k0, ln) in sig:
                per.append([(c, k0, perm) for perm in itertools.permutations(range(ln))])
            for combo in itertools.product(*per):
                g = [list(range(self.nc[cc])) for cc in self.cols]
                for (c, k0, perm) in combo:
                    for i, j in enumerate(perm):
                        g[self.ci[c]][k0 + i] = k0 + j
                sub.append(self.gidx[tuple(tuple(x) for x in g)])
            sub = np.array(sub, dtype=np.int64)
            rep = self.mul[:, sub].min(axis=1)
            self._rep[sig] = rep
        return self._rep[sig]

    # ----- operators
    def one(self):
        return {self.e: self.ONE.copy()}

    def scal(self, A, c):
        cm = c % P if isinstance(c, (int, np.integer)) else c
        return {k: (v * cm) % P for k, v in A.items()}

    def add(self, *pairs):
        """sum of c_i * A_i, c_i ints mod P or arrays (Q, 1)"""
        out = {}
        for c, A in pairs:
            for k, v in A.items():
                w = (v * c) % P
                if k in out:
                    out[k] = (out[k] + w) % P
                else:
                    out[k] = w
        return {k: v for k, v in out.items() if v.any()}

    def comp(self, A, B):
        """first A (s -> t) then B (t -> u)"""
        out = {}
        mul = self.mul
        for sg, b in B.items():
            col = mul[:, sg]
            for pi, a in A.items():
                k = int(mul[sg, pi])
                w = (a[:, col] * b) % P
                if k in out:
                    out[k] += w
                else:
                    out[k] = w
        return {k: v % P for k, v in out.items() if (v % P).any()}

    def sym(self, A, s):
        rep = self.rep_table(s)
        out = {}
        for k, v in A.items():
            r = int(rep[k])
            if r in out:
                out[r] = out[r] + v
            else:
                out[r] = v.copy()
        return {k: v % P for k, v in out.items() if (v % P).any()}

    def letter(self, A, s, i):
        """A (ending at the state s) followed by psi_i (1-based) at s: (operator, new state)"""
        j = i - 1
        a, b = s[j], s[j + 1]
        t = list(s)
        t[j], t[j + 1] = b, a
        t = tuple(t)
        if a > 0 and a == b:
            ps = self.pk(s)
            c, k = ps[j]
            iv = self.invdiff[(c, k, k + 1)]          # 1/(y_j - y_{j+1}) at the target (= the same state)
            tau = self.tau(c, k, k + 1)
            out = {}
            colt = self.mul[:, tau]
            for pi, v in A.items():
                w1 = (v * iv) % P
                k2 = int(self.mul[tau, pi])
                w2 = (P - (v[:, colt] * iv) % P) % P
                for kk, ww in ((pi, w1), (k2, w2)):
                    if kk in out:
                        out[kk] = (out[kk] + ww) % P
                    else:
                        out[kk] = ww
            return {k_: v for k_, v in out.items() if v.any()}, t
        ka = 10 ** 9 if a < 0 else a
        kb = 10 ** 9 if b < 0 else b
        if ka < kb:
            return A, t
        # going down: coefficient Q of the target pair (b, a) at the positions j, j+1 of t
        pt = self.pk(t)
        qq = None
        if b > 0 and a > 0:
            if (b, a) in self.adj:
                qq = (self.vals[pt[j]] + self.vals[pt[j + 1]]) % P
        elif b > 0 and a < 0:
            if b == -a:
                qq = self.vals[pt[j]]
        elif b < 0 and a > 0:
            if a == -b:
                qq = self.vals[pt[j + 1]]
        if qq is None:
            return A, t
        return {k_: (v * qq) % P for k_, v in A.items()}, t

    def word(self, s, w, A=None):
        if A is None:
            A = self.one()
        for i in w:
            A, s = self.letter(A, s, i)
        return A, s

    def dot_left(self, A, s, p, e=1):
        """x_p^e (a dot at position p of the LEFT state s of A) followed by A"""
        c, k = self.pk(s)[p]
        out = {}
        for pi, v in A.items():
            g = self.G[pi]
            kk = g[self.ci[c]][k]
            f = self.vals[(c, kk)]
            w = v
            for _ in range(e):
                w = (w * f) % P
            out[pi] = w
        return out

    def gdiv(self, s):
        """the divided-power idempotent of the runs of s (r = 1): per run of length 2 x_i psi_i, of length 3
        x_i^2 x_{i+1} psi_i psi_{i+1} psi_i (dots at the left; 26 Def. 26.1 / 35_lib.Ops.gdiv), on all of V_s"""
        A = self.one()
        for (c, p0, ln) in runs(s):
            if ln == 1:
                continue
            if ln == 2:
                B = self.dot_left(self.one(), s, p0, 1)
                B, t = self.word(s, [p0 + 1], B)
            elif ln == 3:
                B = self.dot_left(self.one(), s, p0, 2)
                B = self.dot_left(B, s, p0 + 1, 1)
                B, t = self.word(s, [p0 + 1, p0 + 2, p0 + 1], B)
            else:
                raise NotImplementedError("run of length %d" % ln)
            assert t == s
            A = self.comp(A, B)
        return A

    def pp(self, s, t, d, sym=True):
        """push-pull Phi_D = g_s psi_d psi_{w^t} g_t (bubble-sort words; 32 §2, 35 §1) on M_s (g_s = 1 there)"""
        A, t1 = self.word(s, bubble(d))
        assert t1 == t, (s, t, d, t1)
        A, t2 = self.word(t, bubble(block_reversal(t, d, s)), A)
        assert t2 == t
        A = self.comp(A, self.gdiv(t))
        return self.sym(A, s) if sym else A

    def base(self, A):
        """base-point values {key: array (Q,)} (point g = e of every value set)"""
        return {k: v[:, self.e].copy() for k, v in A.items()}

    def is_zero(self, A):
        return not any(v.any() for v in A.values())

    def const_of(self, A, s):
        """if A (on M_s, ending at s) is a constant multiple of the identity: that constant (int mod P); else None"""
        As = self.sym(A, s)
        if not As:
            return 0
        if set(As) != {self.e}:
            return None
        v = As[self.e]
        x = int(v[0, 0])
        if (v == x).all():
            return x
        return None

    def ratio(self, A, B):
        """A = k B for a constant k (both on the same space, same keys)?  -> k (int mod P) or None; 0 if A = 0"""
        if not A:
            return 0
        if set(A) != set(B):
            return None
        k = None
        for key in A:
            a, b = A[key], B[key]
            if not b.all():
                return None
            r = (a * inv_mod_arr(b)) % P
            x = int(r[0, 0])
            if not (r == x).all():
                return None
            if k is None:
                k = x
            elif k != x:
                return None
        return k

    # ----- compositions at the base point (second factor known at the base point only)
    def comp_base(self, A, Bb, s, wanted=None):
        """'first A (on M_s, full orbit) then B' with B given at the base point only ({sigma: array (Q,)}), on M_s:
        the class coefficients at the base point, for the class representatives `wanted` (all classes if None)"""
        rep = self.rep_table(s)
        mul, inv = self.mul, self.inv
        out = {}
        if wanted is None:
            for sg, b in Bb.items():
                for pi, a in A.items():
                    k = int(rep[mul[sg, pi]])
                    w = (a[:, sg] * b) % P
                    if k in out:
                        out[k] += w
                    else:
                        out[k] = w
            return {k: v % P for k, v in out.items()}
        for kap in wanted:
            acc = np.zeros(self.Q, dtype=np.int64)
            for sg, b in Bb.items():
                a = A.get(int(rep[mul[inv[sg], kap]]))
                if a is not None:
                    acc += (a[:, sg] * b) % P
            out[kap] = acc % P
        return out

    def from_json(self, s, terms):
        """klrw json element (dots of the LEFT state s, then the word; coefficient; Laurent monomials in the parameters,
        which are 1 here) -> operator on V_s"""
        out = {}
        dp = {}
        cnt = defaultdict(int)
        for p, a in enumerate(s):
            if a > 0:
                cnt[a] += 1
                dp["x_%d_%d" % (a, cnt[a])] = p
        for tm in terms:
            A = self.one()
            for nm, e in tm["dots"].items():
                A = self.dot_left(A, s, dp[nm], int(e))
            A, t = self.word(s, tm["word"], A)
            assert state_text(t) == tm["right_state"].replace("V", ""), (t, tm["right_state"])
            out = self.add((1, out), (fr_mod(tm["coeff"]), A))
        return out


# ------------------------------------------------------------------------------------------------ the case data
class Case:
    """types, states, arrows of a case.  States: whole types -> 26's whole member; complement types -> the first state of
    26's combination (= the stored canon source for sl_6 w3, D_5 w5, the 'source' of 26_thresh for sl_7 w3)."""

    def __init__(self, case, Q=8, seed=39):
        self.case = case
        tl = jload(os.path.join(HERE, "26_data", "terms_%s.json" % case))
        self.tl = tl
        ty = tl["types"]
        self.n = len(ty)
        self.whole = [bool(t["member"]) for t in ty]
        self.nW = sum(self.whole)
        self.st = [parse_state(t["member"] or t["combination"][0][0]) for t in ty]
        self.combo = [{parse_state(s): int(c) for s, c in t["combination"]} for t in ty]
        self.cover = tl["cover_type"]
        self.ext = [t["ext"] for t in ty]
        self.arrows = self._arrows()
        self.aset = set(self.arrows)
        self.out = defaultdict(list)
        self.inn = defaultdict(list)
        for (a, b) in self.arrows:
            self.out[a].append(b)
            self.inn[b].append(a)
        cc = Counter(a for a in self.st[0] if a > 0)
        self.E = Eng(case, cc, Q=Q, seed=seed)
        self.adj = self.E.adj

    def _arrows(self):
        c = self.case
        p34 = os.path.join(HERE, "34_data", "cartan_%s.json.gz" % c)
        p36 = os.path.join(HERE, "36_data", "cartan_%s.json.gz" % c)
        p26 = os.path.join(HERE, "26_data", "arrows_%s.json.gz" % c)
        p39 = os.path.join(DATA, "cartan_%s.json.gz" % c)
        for p in (p34, p36, p39):
            if os.path.exists(p):
                d = jload(p)
                self.c2 = {tuple(int(x) for x in k.split(",")): v for k, v in d["c2"].items()}
                self.arrows_src = p
                return sorted(tuple(a) for a in d["arrows"])
        d = jload(p26)
        self.c2 = None
        self.arrows_src = p26
        return sorted(tuple(a) for a in d["arrows"])

    def pairs(self):
        """{(T, V): sorted middles} over all 2-paths T -> U -> V (T = V included)"""
        Pp = defaultdict(list)
        for T in range(self.n):
            for U in self.out[T]:
                for V in self.out[U]:
                    Pp[(T, V)].append(U)
        return {k: sorted(v) for k, v in Pp.items()}


def arrow_op(C, T, U, d, Gget):
    """the arrow element Z_TU = G_T Phi_D G_U on M_{x_T} (full orbit), D the coset of the run-minimal bijection d:
    x_T -> x_U; G = 1 on M_x for whole types (g_x acts as the identity there), the formula idempotent for complements"""
    E = C.E
    x1, x2 = C.st[T], C.st[U]
    Z = E.pp(x1, x2, d)
    if not C.whole[T]:
        Z = E.sym(E.comp(Gget(T), Z), x1)
    if not C.whole[U]:
        Z = E.sym(E.comp(Z, Gget(U)), x1)
    return Z


def short_key(c):
    """Rule SHORT order (35_arrowrule): the length of the shortest dot-free braid of the coset in the arrow degree,
    l(d) - N_d (26 Lemma 26.2)"""
    return len(bubble(c["d"])) - c["Nd"]


def comp_class_full(E, A, B, s, kap):
    """'first A (on M_s, full) then B (full)': the coefficient of the class kap at every point, array (Q, nG)"""
    rep = E.rep_table(s)
    acc = np.zeros((E.Q, E.nG), dtype=np.int64)
    for sg, b in B.items():
        a = A.get(int(rep[E.mul[E.inv[sg], kap]]))
        if a is not None:
            acc += (a[:, E.mul[:, sg]] * b) % P
    return acc % P


def left_kernel_frac(Xm, k):
    """basis (RREF) of {mu in Q^k : mu X = 0} for a k x b matrix of Fractions"""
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
    ker = [row[b:] for row in M[r:]]
    return rref_frac(ker)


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
