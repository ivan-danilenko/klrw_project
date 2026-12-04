"""
41 (front 41: an exact certificate for the relations by evaluation at finitely many integer points) -- shared library.

THE EXACT ENGINE.  A port of front 39's evaluation engine (39_lib.Eng) from arithmetic modulo P = 2^31 - 1 at random
points to EXACT integer arithmetic at chosen INTEGER points (no modulus anywhere; Python integers in numpy object arrays).

Provenance (code copied and rewritten, not imported; SHA-256 of the sources at the time of copying, 2026-12-03 23:55):
  * 39_lib.py  9c7fcf84c4ed444e82bbe4b372bbcd008c57a2c543d78e2b02d076bf5030af42  (Eng: group G, multiplication table,
    letters, dots, divided powers gdiv, push-pull pp, sym, comp, comp_base, base; Case; arrow_op; cosets; ncc_of)
  * 39_idem.py 41230efb7fe7f3fc88c7dea8f3471d595f509697322cba755f676a2178bffb34  (decompose: the decomposition (H1) of a
    complement's source read from 26's combinations; the splitting formula of 35 Thm 35.2' -- here with the RECORDED
    cosets and scalars of 39_data/idem_CASE.json.gz, and the scalars CHECKED exactly, see 41_idem.py)
  * 39_rel.py  fe374dc08b82ff789be2bd47033a921393e7e0b69db54cd44f18527a73aae70d  (load_arrow_table, LRU)
Imported READ-ONLY (as 39 did): R32_lib (double cosets, bubble-sort words, block reversal, runs, state parsing; refereed in
R32).

Representation (CONVENTIONS §5, 01 Def. A.2 / Prop. A.3; right action; parameters r = t = u = 1).
  * Colours c with n_c black strands; G = prod_c S_{n_c}.  A colour-preserving bijection pi: s -> t is identified with
    g in G (g_c(k) = rank among the colour-c strands of t of the image of the k-th colour-c strand of s).
  * Q value sets V[q][c] = n_c DISTINCT INTEGERS.  The point g of a state t gives the k-th strand of colour c the value
    V[q][c][g_c(k)]; these are integer points of the orbit of the base point g = e.
  * An operator s -> t, f |-> sum_pi c_pi(y) f^pi, is stored as Op(d, den): d = {g_index(pi): object array (Q, nG) of
    Python ints}, and c_pi(point g of value set q) = d[pi][q, g] / den EXACTLY (den a positive integer).
  * The coefficients c_pi lie in Z[y][Delta^-1], Delta = product of the differences of same-colour variables (induction
    on words: the only division is the Demazure letter, by y_j - y_{j+1} of two same-colour strands; composition
    substitutes y -> y o sigma, which permutes the same-colour differences up to sign).  At an integer point with
    distinct values inside every colour every coefficient is therefore a well-defined rational number, and the engine
    computes it exactly: with L = lcm of all |same-colour differences| at all points used, a Demazure letter multiplies
    the numerators by L / (y_j - y_{j+1}) (an integer) and den by L.
  * Composition "first A (s -> t) then B (t -> u)": C[sigma o pi][:, g] += A[pi][:, g o sigma] * B[sigma][:, g],
    den_C = den_A den_B (exact; the orbits are closed under the substitutions).
  * M_s (run-symmetric inputs): keys = right cosets pi S_s (smallest index); class sums (sym).
"""
import os
import sys
import json
import gzip
import time
import math
import hashlib
import itertools
import random
import resource
from fractions import Fraction
from collections import defaultdict, Counter, OrderedDict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R32_lib as RL  # noqa: E402  (read-only)

DATA39 = os.path.join(HERE, "39_data")
DATA = os.path.join(HERE, "41_data")
LOGS = os.path.join(HERE, "41_logs")
SCRATCH = "/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad"
PARTS = os.path.join(SCRATCH, "41_parts")
CASES = {"A3_w2": ("A", 3), "A4_w2": ("A", 4), "A5_w2": ("A", 5), "A5_w3": ("A", 5), "D4_w1": ("D", 4),
         "D5_w1": ("D", 5), "D5_w5": ("D", 5), "D6_w1": ("D", 6), "A6_w3": ("A", 6)}
PRANK = 2 ** 61 - 1          # prime for rank lower bounds (Mersenne); P31 for the int64 projections
P31 = 2 ** 31 - 1
T0 = time.time()

parse_state = RL.parse_state
state_text = RL.state_text
runs = RL.runs
bubble = RL.bubble
block_reversal = RL.block_reversal
edges = RL.edges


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


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def print_pred(path):
    data = open(path, "rb").read()
    log("PREDICTION FILE %s  SHA-256 %s" % (path, hashlib.sha256(data).hexdigest()))
    for line in data.decode().splitlines():
        print("   | " + line)
    sys.stdout.flush()


def inverse(d):
    dinv = [None] * len(d)
    for p, q in enumerate(d):
        dinv[q] = p
    return dinv


def ncc_of(s, d):
    L = len(s)
    return sum(1 for p in range(L) for q in range(p + 1, L) if s[p] > 0 and s[p] == s[q] and d[p] > d[q])


def cosets(adj, s, t):
    """all double cosets s -> t (R32_lib.double_cosets), sorted by (delta, d) (35_lib.cosets_upto order; = 39_lib)"""
    out = RL.double_cosets(adj, s, t)
    out.sort(key=lambda c: (c["delta"], c["d"]))
    return out


def nz(v):
    """is an object/int array non-zero (exactly)?"""
    return bool(np.any(v != 0))


def lcm(a, b):
    return a * b // math.gcd(a, b)


# ------------------------------------------------------------------------------------------------ points
def make_points(cols, nc, Q, scheme="A", shift=0):
    """Q value sets: V[q][c] = n_c distinct positive integers, consecutive inside a colour (so that every same-colour
    difference is +-1 or +-2 and L = 2), with offsets that differ between colours and value sets.
    scheme A: colour index i (0-based), value set q: base = 1 + 3*i + 5*q + shift, order permuted with q."""
    perms3 = [(0, 1, 2), (2, 0, 1), (1, 2, 0), (0, 2, 1), (2, 1, 0), (1, 0, 2)]
    V = []
    for q in range(Q):
        vc = {}
        for i, c in enumerate(cols):
            n = nc[c]
            if scheme == "A":
                base = 1 + 3 * i + 5 * q + shift
            elif scheme == "B":
                base = 1 + 4 * ((i * 7 + q * 3) % 11) + 2 * q + shift
            else:
                raise ValueError(scheme)
            if n == 1:
                vals = [base]
            elif n == 2:
                vals = [base, base + 1] if (q + i) % 2 == 0 else [base + 1, base]
            elif n == 3:
                pm = perms3[(q + i) % 6]
                vals = [base + pm[0], base + pm[1], base + pm[2]]
            else:
                pm = list(range(n))
                random.Random(1000 * q + i).shuffle(pm)
                vals = [base + x for x in pm]
            vc[c] = vals
        V.append(vc)
    return V


# ------------------------------------------------------------------------------------------------ operators
class Op:
    """an operator: d = {key: object array}, value = d[key] / den exactly"""
    __slots__ = ("d", "den")

    def __init__(self, d, den=1):
        self.d = d
        self.den = den

    def __bool__(self):
        return bool(self.d)

    def keys(self):
        return self.d.keys()


def normalize(A):
    """divide numerators and den by their common gcd (exact; keeps the integers small)"""
    if not A.d:
        return Op({}, 1)
    g = A.den
    for v in A.d.values():
        for x in v.flat:
            if x:
                g = math.gcd(g, int(x))
                if g == 1:
                    return A
    if g == 1:
        return A
    return Op({k: v // g for k, v in A.d.items()}, A.den // g)


class XEng:
    def __init__(self, case, colour_counts, V):
        """V: list of Q value sets {colour: [n_c distinct ints]}"""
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
        self.V = V
        self.Q = Q = len(V)
        for vc in V:
            for c in self.cols:
                assert len(vc[c]) == self.nc[c] and len(set(vc[c])) == self.nc[c], "values of a colour not distinct"
        # vals[(c, k)][q, g] = V[q][c][g_c(k)]  (Python ints)
        self.vals = {}
        for c in self.cols:
            for k in range(self.nc[c]):
                arr = np.empty((Q, nG), dtype=object)
                for gi, g in enumerate(self.G):
                    v = g[self.ci[c]][k]
                    for q in range(Q):
                        arr[q, gi] = int(V[q][c][v])
                self.vals[(c, k)] = arr
        L = 1
        for vc in V:
            for c in self.cols:
                for a_, b_ in itertools.combinations(vc[c], 2):
                    L = lcm(L, abs(a_ - b_))
        self.L = L
        # ivL[(c, k1, k2)] = L / (y_{k1} - y_{k2}) at every point (an integer)
        self.ivL = {}
        for c in self.cols:
            for k1 in range(self.nc[c]):
                for k2 in range(self.nc[c]):
                    if k1 != k2:
                        diff = self.vals[(c, k1)] - self.vals[(c, k2)]
                        out = np.empty((Q, nG), dtype=object)
                        for q in range(Q):
                            for g in range(nG):
                                dd = int(diff[q, g])
                                assert dd != 0 and L % dd == 0
                                out[q, g] = L // dd
                        self.ivL[(c, k1, k2)] = out
        self._pk = {}
        self._rep = {}
        self._tau = {}
        self.ONE = np.ones((Q, nG), dtype=object)

    def zeros(self):
        return np.zeros((self.Q, self.nG), dtype=object)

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
        sig = []
        for (c, p0, ln) in runs(s):
            if ln > 1:
                sig.append((c, ps[p0][1], ln))
        sig = tuple(sig)
        if sig not in self._rep:
            per = []
            for (c, k0, ln) in sig:
                per.append([(c, k0, perm) for perm in itertools.permutations(range(ln))])
            sub = []
            for combo in itertools.product(*per):
                g = [list(range(self.nc[cc])) for cc in self.cols]
                for (c, k0, perm) in combo:
                    for i, j in enumerate(perm):
                        g[self.ci[c]][k0 + i] = k0 + j
                sub.append(self.gidx[tuple(tuple(x) for x in g)])
            sub = np.array(sub, dtype=np.int64)
            self._rep[sig] = self.mul[:, sub].min(axis=1)
        return self._rep[sig]

    # ----- operators
    def one(self):
        return Op({self.e: self.ONE.copy()}, 1)

    def add(self, *pairs):
        """sum of c_i * A_i, c_i int or Fraction (exact)"""
        D = 1
        for c, A in pairs:
            c = Fraction(c)
            D = lcm(D, A.den * c.denominator)
        out = {}
        for c, A in pairs:
            c = Fraction(c)
            f = c.numerator * (D // (A.den * c.denominator))
            if f == 0:
                continue
            for k, v in A.d.items():
                w = v * f
                if k in out:
                    out[k] = out[k] + w
                else:
                    out[k] = w
        return Op({k: v for k, v in out.items() if nz(v)}, D)

    def comp(self, A, B):
        """first A (s -> t) then B (t -> u)"""
        out = {}
        mul = self.mul
        for sg, b in B.d.items():
            col = mul[:, sg]
            for pi, a in A.d.items():
                k = int(mul[sg, pi])
                w = a[:, col] * b
                if k in out:
                    out[k] = out[k] + w
                else:
                    out[k] = w
        return Op({k: v for k, v in out.items() if nz(v)}, A.den * B.den)

    def sym(self, A, s):
        rep = self.rep_table(s)
        out = {}
        for k, v in A.d.items():
            r = int(rep[k])
            if r in out:
                out[r] = out[r] + v
            else:
                out[r] = v.copy()
        return Op({k: v for k, v in out.items() if nz(v)}, A.den)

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
            iv = self.ivL[(c, k, k + 1)]          # L/(y_j - y_{j+1}) at the target (= the same state)
            tau = self.tau(c, k, k + 1)
            out = {}
            colt = self.mul[:, tau]
            for pi, v in A.d.items():
                w1 = v * iv
                k2 = int(self.mul[tau, pi])
                w2 = -(v[:, colt] * iv)
                for kk, ww in ((pi, w1), (k2, w2)):
                    if kk in out:
                        out[kk] = out[kk] + ww
                    else:
                        out[kk] = ww
            return Op({k_: v for k_, v in out.items() if nz(v)}, A.den * self.L), t
        ka = 10 ** 9 if a < 0 else a
        kb = 10 ** 9 if b < 0 else b
        if ka < kb:
            return A, t
        pt = self.pk(t)
        qq = None
        if b > 0 and a > 0:
            if (b, a) in self.adj:
                qq = self.vals[pt[j]] + self.vals[pt[j + 1]]
        elif b > 0 and a < 0:
            if b == -a:
                qq = self.vals[pt[j]]
        elif b < 0 and a > 0:
            if a == -b:
                qq = self.vals[pt[j + 1]]
        if qq is None:
            return A, t
        return Op({k_: v * qq for k_, v in A.d.items()}, A.den), t

    def word(self, s, w, A=None):
        if A is None:
            A = self.one()
        for i in w:
            A, s = self.letter(A, s, i)
        return A, s

    def dot_left(self, A, s, p, e=1):
        c, k = self.pk(s)[p]
        out = {}
        for pi, v in A.d.items():
            g = self.G[pi]
            kk = g[self.ci[c]][k]
            f = self.vals[(c, kk)]
            w = v
            for _ in range(e):
                w = w * f
            out[pi] = w
        return Op(out, A.den)

    def gdiv(self, s):
        """divided-power idempotent of the runs of s (r = 1): x_i psi_i (run of 2), x_i^2 x_{i+1} psi_i psi_{i+1} psi_i
        (run of 3); dots at the left; on all of V_s"""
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
        """push-pull Phi_D = g_s psi_d psi_{w^t} g_t (bubble-sort words; 32 §2) on M_s (g_s = 1 there)"""
        A, t1 = self.word(s, bubble(d))
        assert t1 == t, (s, t, d, t1)
        A, t2 = self.word(t, bubble(block_reversal(t, d, s)), A)
        assert t2 == t
        A = self.comp(A, self.gdiv(t))
        return self.sym(A, s) if sym else A

    def base(self, A):
        """base-point values: {key: array (Q,)} (point g = e of every value set)"""
        return Op({k: v[:, self.e].copy() for k, v in A.d.items()}, A.den)

    def comp_base(self, A, Bb, s):
        """'first A (on M_s, full orbit) then B' with B at the base point only, on M_s: all class coefficients at the
        base point (numerators; den = den_A den_B)"""
        rep = self.rep_table(s)
        mul = self.mul
        out = {}
        for sg, b in Bb.d.items():
            for pi, a in A.d.items():
                k = int(rep[mul[sg, pi]])
                w = a[:, sg] * b
                if k in out:
                    out[k] = out[k] + w
                else:
                    out[k] = w
        return Op({k: v for k, v in out.items() if nz(v)}, A.den * Bb.den)

    def equal(self, A, B):
        """exact equality of two operators (same points)"""
        ks = set(A.d) | set(B.d)
        for k in ks:
            a = A.d.get(k)
            b = B.d.get(k)
            if a is None:
                a = 0
            if b is None:
                b = 0
            if nz(a * B.den - b * A.den):
                return False
        return True

    def scalar_multiple(self, A, B):
        """if A = lam * B at every class and point (B != 0): lam (Fraction); else None"""
        if not B.d:
            return None
        k0 = next(iter(B.d))
        b0 = B.d[k0]
        idx = next(i for i, x in enumerate(b0.flat) if x != 0)
        a0 = A.d.get(k0)
        a0v = int(a0.flat[idx]) if a0 is not None else 0
        lam = Fraction(a0v * B.den, int(b0.flat[idx]) * A.den)
        if self.equal(A, self.add((lam, B))):
            return lam
        return None

    def from_json(self, s, terms):
        """klrw json element (dots of the LEFT state s, then the word; coefficient; parameters 1) -> operator on V_s"""
        out = Op({}, 1)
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
            out = self.add((1, out), (Fraction(tm["coeff"]), A))
        return out


def mod_array(v, p):
    """object array of ints -> int64 array of residues mod p (p < 2^62)"""
    return np.array([int(x) % p for x in v.flat], dtype=np.int64).reshape(v.shape)


# ------------------------------------------------------------------------------------------------ linear algebra mod p
def rank_mod(rows, p=PRANK):
    """rank mod p of a matrix given by rows (lists of ints)"""
    M = [[int(x) % p for x in r] for r in rows]
    M = [r for r in M if any(r)]
    if not M:
        return 0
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
        iv = pow(M[r][c], p - 2, p)
        M[r] = [(x * iv) % p for x in M[r]]
        for i in range(r + 1, len(M)):
            if M[i][c]:
                f = M[i][c]
                Mr = M[r]
                M[i] = [(x - f * y) % p for x, y in zip(M[i], Mr)]
        r += 1
        if r == len(M):
            break
    return r


def rank_frac(rows):
    """exact rank over Q of rows of Fractions"""
    M = [[Fraction(x) for x in r] for r in rows]
    M = [r for r in M if any(x != 0 for x in r)]
    if not M:
        return 0
    ncol = len(M[0])
    r = 0
    for c in range(ncol):
        pr = next((i for i in range(r, len(M)) if M[i][c] != 0), None)
        if pr is None:
            continue
        M[r], M[pr] = M[pr], M[r]
        iv = 1 / M[r][c]
        M[r] = [x * iv for x in M[r]]
        for i in range(r + 1, len(M)):
            if M[i][c] != 0:
                f = M[i][c]
                M[i] = [x - f * y for x, y in zip(M[i], M[r])]
        r += 1
        if r == len(M):
            break
    return r


def rank_lower(rows, b, rnd):
    """a lower bound of rank_Q of an integer matrix given by rows: the rank mod 2^61 - 1 if it has at most 400
    columns, else the rank mod 2^31 - 1 of a random projection to b + 8 columns (if that falls short of b: the full rank
    mod 2^61 - 1).  Every value returned is <= rank_Q."""
    if not rows or not rows[0]:
        return 0
    ncol = len(rows[0])
    if ncol <= 400:
        return rank_mod(rows, PRANK)
    Mm = np.array([[x % P31 for x in r] for r in rows], dtype=np.int64)
    rk = rank_mod(project_mod(Mm, b + 8, rnd, P31), P31)
    if rk < b:
        rk = max(rk, rank_mod(rows, PRANK))
    return rk


def project_mod(rows_mod, m, rnd, p=P31):
    """rows_mod: int64 matrix (n x N) with entries in [0, p), p < 2^31; a random projection to m columns (coefficients
    < 2^20), mod p.  rank(M R) <= rank(M): a lower bound stays a lower bound."""
    M = np.asarray(rows_mod, dtype=np.int64)
    if M.shape[1] <= m:
        return [list(map(int, r)) for r in M]
    out = np.zeros((M.shape[0], m), dtype=np.int64)
    for c0 in range(0, M.shape[1], 1024):
        Rm = np.array([[rnd.randrange(1, 2 ** 20) for _ in range(m)] for _ in range(min(1024, M.shape[1] - c0))],
                      dtype=np.int64)
        out = (out + (M[:, c0:c0 + 1024] @ Rm) % p) % p
    return [list(map(int, r)) for r in out]


# ------------------------------------------------------------------------------------------------ case data
class CaseData:
    """types, states, arrows, [q^2]C' of a case (copied from 39_lib.Case without the engine).  States: whole types ->
    26's whole member; complement types -> the first state of 26's combination."""

    def __init__(self, case):
        self.case = case
        tl = jload(os.path.join(HERE, "26_data", "terms_%s.json" % case))
        ty = tl["types"]
        self.n = len(ty)
        self.whole = [bool(t["member"]) for t in ty]
        self.nW = sum(self.whole)
        self.st = [parse_state(t["member"] or t["combination"][0][0]) for t in ty]
        self.combo = [{parse_state(s): int(c) for s, c in t["combination"]} for t in ty]
        self.cover = tl["cover_type"]
        p39 = os.path.join(DATA39, "cartan_%s.json.gz" % case)
        p34 = os.path.join(HERE, "34_data", "cartan_%s.json.gz" % case)
        p36 = os.path.join(HERE, "36_data", "cartan_%s.json.gz" % case)
        src = next(p for p in (p39, p34, p36) if os.path.exists(p))
        d = jload(src)
        self.cartan_src = src
        self.c2 = {tuple(int(x) for x in k.split(",")): v for k, v in d["c2"].items()}
        self.arrows = sorted(tuple(a) for a in d["arrows"])
        self.aset = set(self.arrows)
        self.out = defaultdict(list)
        self.inn = defaultdict(list)
        for (a, b) in self.arrows:
            self.out[a].append(b)
            self.inn[b].append(a)
        for k in self.out:
            self.out[k].sort()
        for k in self.inn:
            self.inn[k].sort()
        self.cc = Counter(a for a in self.st[0] if a > 0)


def load_arrow_table(case):
    p = os.path.join(DATA39, "arrows_%s.json.gz" % case)
    d = {}
    if os.path.exists(p):
        d = jload(p)
    else:
        for f in sorted(os.listdir(DATA39)):
            if f.startswith("arrows_%s_p" % case):
                d.update(jload(os.path.join(DATA39, f)))
    return {tuple(int(x) for x in k.split(",")): v for k, v in d.items()}


class LRU(OrderedDict):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def get2(self, k):
        if k in self:
            self.move_to_end(k)
            return self[k]
        return None

    def put(self, k, v):
        self[k] = v
        if len(self) > self.n:
            self.popitem(last=False)


def arrow_op(E, C, T, U, d, Gget):
    """Z_TU = G_T Phi_D G_U on M_{x_T} (full orbits), D the coset of the recorded run-minimal bijection d (39's arrow
    table); G = 1 on M_x for whole types (g_x acts as the identity there), the formula idempotent for complements"""
    x1, x2 = C.st[T], C.st[U]
    Z = E.pp(x1, x2, d)
    if not C.whole[T]:
        Z = E.sym(E.comp(Gget(T), Z), x1)
    if not C.whole[U]:
        Z = E.sym(E.comp(Z, Gget(U)), x1)
    return normalize(Z)


# ------------------------------------------------------------------------------------------------ complement idempotents
def decompose(C, T):
    """{W: c_W} with e_x - combo(T) = sum_W c_W combo(W) (exact, non-negative integers), x = C.st[T]
    (copy of 39_idem.decompose)"""
    x = C.st[T]
    r = defaultdict(Fraction)
    r[x] += 1
    for s, c in C.combo[T].items():
        r[s] -= c
    r = {s: v for s, v in r.items() if v}
    if not r:
        return {}
    if not hasattr(C, "_bystate"):
        C._bystate = defaultdict(list)
        for W in range(C.n):
            C._bystate[C.st[W]].append(W)
    bystate = C._bystate
    cand = set()
    rows = set(r)
    for _ in range(6):
        for s in list(rows):
            for W in bystate.get(s, []):
                if W != T:
                    cand.add(W)
        cl = sorted(cand)
        for W in cl:
            rows |= set(C.combo[W])
        rl = sorted(rows)
        ridx = {s: i for i, s in enumerate(rl)}
        M = [[Fraction(0)] * len(cl) + [r.get(s, Fraction(0))] for s in rl]
        for j, W in enumerate(cl):
            for s, c in C.combo[W].items():
                M[ridx[s]][j] += c
        sol = gauss_solve(M, len(cl))
        if sol is not None:
            out = {W: c for W, c in zip(cl, sol) if c}
            chk = defaultdict(Fraction)
            for W, c in out.items():
                for s, cc in C.combo[W].items():
                    chk[s] += c * cc
            chk = {s: v for s, v in chk.items() if v}
            if chk == r and all(c.denominator == 1 and c > 0 for c in out.values()):
                return {W: int(c) for W, c in out.items()}
    raise ValueError("no decomposition found for type %d" % T)


def gauss_solve(M, n):
    M = [row[:] for row in M]
    piv = []
    r = 0
    for c in range(n):
        pr = None
        for i in range(r, len(M)):
            if M[i][c] != 0:
                pr = i
                break
        if pr is None:
            continue
        M[r], M[pr] = M[pr], M[r]
        iv = 1 / M[r][c]
        M[r] = [x * iv for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [x - f * y for x, y in zip(M[i], M[r])]
        piv.append(c)
        r += 1
    for i in range(r, len(M)):
        if M[i][n] != 0:
            return None
    sol = [Fraction(0)] * n
    for i, c in enumerate(piv):
        sol[c] = M[i][n]
    return sol


def op_rows(E, ops, p=PRANK):
    """the evaluations (all classes, all points) of several operators (numerators), as rows over the union of their
    keys: exact integers if p is None, else residues mod p"""
    keys = sorted(set(k for A in ops for k in A.d))
    size = next((v.size for A in ops for v in A.d.values()), 0)
    rows = []
    for A in ops:
        r = []
        for k in keys:
            v = A.d.get(k)
            if v is None:
                r.extend([0] * size)
            else:
                r.extend((int(x) % p) if p else int(x) for x in v.flat)
        rows.append(r)
    return rows


def build_G(E, C, T, Gget, dec, info, control=None):
    """the formula idempotent of 35 Thm 35.2' at the source x of the complement T, EXACTLY, with the cosets and scalars
    recorded by 39_idem.py (39_data/idem_CASE.json.gz):  G_T = 1 - sum_W a_W b_W / lambda_W  on M_x.
    Exact checks returned in `chk`:
      * whole W: exactly one delta = 0 coset x -> t_W and none with delta < 0 (asserted); a_W, b_W != 0;
        b_W a_W = lambda_rec * 1 on M_t at every class and point (exact).  Since (g_tAg_t)_0 = k g_t ([q^0]G_tt = 1, t
        whole; 26 Lemma 26.1/26.4) and b_W a_W lies there, b_W a_W = lambda' g_t, and the identity class of g_t on M_t is
        1 at every point: so lambda' = lambda_rec EXACTLY;
      * complement W: a_W = Phi_D G_W, b_W = G_W Phi_D' (recorded coset indices) non-zero (exact values);
        b_W a_W = lambda_rec G_W at every class and point (exact), with G_W != 0 there.  b_W a_W lies in (g_WAg_W)_0 = k g_W
        (35 Lemma 35.2''(i), positivity), so lambda' = lambda_rec EXACTLY;
      * the span of {1} u {a_W b_W} in (g_xAg_x)_0: its evaluation rank (mod PRANK, a lower bound) is compared with
        dim (g_xAg_x)_0 = [q^0]G_xx = #{delta = 0 self cosets of x} (26 Lemma 26.2; no delta < 0 asserted); if equal,
        the evaluation is injective on (g_xAg_x)_0 and G_T^2 = G_T, G_T != 0 hold EXACTLY when their evaluations do.
    control: ("lam", W) negates the recorded lambda of W (must be detected)."""
    x = C.st[T]
    eps_list = []
    abs_ = []
    chk = {}
    for W in sorted(dec):
        m = dec[W]
        assert m == 1, "multiplicity > 1 not implemented (sl_7 w3 has none)"
        lam = Fraction(info[str(W)]["lam"])
        if control == ("lam", W):
            lam = -lam
        t = C.st[W]
        if C.whole[W]:
            cos = cosets(E.adj, x, t)
            c0 = [c for c in cos if c["delta"] == 0]
            assert len(c0) == 1 and all(c["delta"] >= 0 for c in cos), ("(H1)/(a) fails", x, t)
            d = c0[0]["d"]
            a = E.pp(x, t, d)
            b = E.pp(t, x, inverse(d))
            ba = E.sym(E.comp(b, a), t)
            chk["lam %d exact" % W] = bool(a) and bool(b) and E.equal(ba, E.add((lam, E.one())))
        else:
            ca = [c for c in cosets(E.adj, x, t) if c["delta"] <= 0]
            cb = [c for c in cosets(E.adj, t, x) if c["delta"] <= 0]
            assert all(c["delta"] == 0 for c in ca + cb), "negative delta between x and a complement source"
            GW = Gget(W)
            a = E.sym(E.comp(E.pp(x, t, ca[info[str(W)]["a_coset"]]["d"]), GW), x)
            b = E.sym(E.comp(GW, E.pp(t, x, cb[info[str(W)]["b_coset"]]["d"])), t)
            ba = E.sym(E.comp(b, a), t)
            chk["lam %d exact" % W] = bool(a) and bool(b) and bool(GW) and E.equal(ba, E.add((lam, GW)))
        ab = E.sym(E.comp(a, b), x)
        abs_.append(ab)
        eps_list.append((-1 / lam, ab))
    G = E.sym(E.add((1, E.one()), *eps_list), x)
    G = normalize(G)
    # degree-0 certificate on (g_xAg_x)_0
    cos_xx = cosets(E.adj, x, x)
    assert all(c["delta"] >= 0 for c in cos_xx)
    dim0 = sum(1 for c in cos_xx if c["delta"] == 0)
    rk = rank_lower(op_rows(E, [E.one()] + abs_, None), dim0, random.Random(4100 + len(abs_)))
    chk["dim (g_x A g_x)_0 = 1 + #summands"] = (dim0 == 1 + len(dec))
    chk["evaluation injective on (g_x A g_x)_0 (rank = dim)"] = (rk == dim0)
    GG = E.sym(E.comp(G, G), x)
    chk["G_T^2 = G_T (exact evaluation)"] = E.equal(GG, G)
    chk["G_T != 0"] = bool(G)
    return G, chk
