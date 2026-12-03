"""
36 (front 36, end-to-end) -- shared library.

Contents
  * cases, paths, logging, prediction files (SHA-256 + contents printed at the top of a log);
  * the type list of a case from 26's combinatorics (26_data/terms_CASE.json: a whole state per type; no product);
  * the divided-power idempotents g_T of whole states as klrw-json terms (runs of length 2: r_c^{-1} x_i psi_i, 26 Def. 26.1);
  * the push-pull arrows Phi_TU = g_T psi_d psi_{w^U} g_U (32 Prop. 32.4; d = run-minimal representative of the unique
    delta = 1 double coset, w^U = block reversal), with the combinatorics of R32_lib (imported READ-ONLY; it is the
    referee's own library, validated against klrw in R32 §2.0);
  * EvalRep: my own modular EVALUATION form of the faithful polynomial representation (CONVENTIONS §5, 01 Def. A.2),
    used to multiply the explicit elements quickly:
      an operator s -> t is  f |-> sum_pi c_pi(y) f^pi  with pi a colour-preserving bijection of the strands of s onto
      those of t ("the k-th strand of colour c of s goes to the pi_c(k)-th of t") and c_pi a rational function of the
      variables of t.  All bijections of a block are indexed by the group G = prod_c S_{n_c}.  For every colour c we fix
      n_c random values V_c (mod a prime); a POINT of a state t is an assignment of V_c to the strands of colour c of t,
      also indexed by G (the k-th strand of colour c gets V_c[g_c(k)]).  An operator is stored as the array
      A[pi, q, g] = c_pi(point g) mod p_q  (q runs over several primes x independent random value sets).
      First A (s -> t) then B (t -> u):  (AB)_{sigma o pi}(y) = c^A_pi(y o sigma) c^B_sigma(y), and y o sigma for the point
      g of u is the point g o sigma of t; so the arrays compose exactly (mod p), with no loss:
            C[kappa, q, g] = sum_sigma A[sigma^{-1} kappa, q, g o sigma] * B[sigma, q, g].
      Faithfulness (01 Thm A.5) + independence of distinct substitutions over the field of rational functions: an element
      is 0 iff every c_pi is 0.  A NON-ZERO value mod p proves c_pi != 0 (exactly).  A zero array proves c_pi = 0 only
      with high probability (Schwartz-Zippel: a non-zero rational function of numerator degree D vanishes at a random
      point mod p with probability <= D/p; here 2 primes ~ 2^31 x 3 independent value sets).
Parameters r, t, u are set to 1 throughout (a non-zero parameter point; 26 Thm 26.12 and Lemma 26.15 hold there).
"""
import os
import sys
import json
import gzip
import time
import hashlib
import itertools
import random
from collections import defaultdict
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DATA = os.path.join(HERE, "36_data")
LOGS = os.path.join(HERE, "36_logs")
SCRATCH = "/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad"
PARTS = os.path.join(SCRATCH, "36_parts")

CASES = {"A3_w2": ("A", 3), "A4_w2": ("A", 4), "A5_w2": ("A", 5), "A5_w3": ("A", 5), "D4_w1": ("D", 4),
         "D5_w1": ("D", 5), "D5_w5": ("D", 5), "D6_w1": ("D", 6), "A6_w3": ("A", 6)}
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def jload(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return json.load(f)


def jdump(obj, path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "wt") as f:
        json.dump(obj, f)


def print_pred(name):
    """print SHA-256 and contents of 36_data/pred_<name>.txt (at the top of a decisive run's log)"""
    pf = os.path.join(DATA, "pred_%s.txt" % name)
    data = open(pf, "rb").read()
    log("PREDICTION FILE %s  SHA-256 %s" % (pf, hashlib.sha256(data).hexdigest()))
    for line in data.decode().splitlines():
        log("   | " + line)


def rss_gb():
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r / 1e6


# ------------------------------------------------------------------------------------------------ R32 combinatorics
def r32():
    import R32_lib as RL          # read-only import (the referee's library of R32)
    for k, v in CASES.items():
        RL.CT.setdefault(k, v)    # in-memory only: R32_lib's table lacks the new cases
    return RL


def edges(ct):
    typ, n = ct
    E = set()
    if typ == "A":
        E = {(i, i + 1) for i in range(1, n)}
    elif typ == "D":
        E = {(i, i + 1) for i in range(1, n - 1)} | {(n - 2, n)}
    return E | {(b, a) for (a, b) in E}


def parse_state(text):
    out = []
    for tok in text.replace("V", "").split():
        out.append(-int(tok[1:]) if tok[0] == "W" else int(tok))
    return tuple(out)


def state_text(s):
    return " ".join(("W%d" % -a) if a < 0 else str(a) for a in s)


def runs(s):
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


def Nruns(s):
    return sum(ln * (ln - 1) // 2 for (_, _, ln) in runs(s))


def load_types(case):
    """26's type list (combinatorics only): one whole state per type (complement types: combinations, flagged)"""
    terms = jload(os.path.join(HERE, "26_data", "terms_%s.json" % case))
    types = terms["types"]
    st = [parse_state(t["member"]) if t["member"] else None for t in types]
    whole = [bool(t["member"]) for t in types]
    return dict(n=len(types), states=st, whole=whole, cover=terms["cover_type"], ext=[t["ext"] for t in types],
                combos=[t["combination"] for t in types], terms=terms)


def dotnames(s):
    k = defaultdict(int)
    out = {}
    for p, a in enumerate(s):
        if a > 0:
            k[a] += 1
            out[p] = "x_%d_%d" % (a, k[a])
    return out


def gjson_whole(s):
    """divided-power idempotent of the runs of s as klrw-json terms (dots of the LEFT state, then the word).
    Length 2: r_c^{-1} x_i psi_i (26 Def. 26.1).  Different runs commute (disjoint strands), so the product is one term."""
    dn = dotnames(s)
    word, dots, lau = [], {}, defaultdict(int)
    for (c, p0, ln) in runs(s):
        if ln == 1:
            continue
        if ln == 2:
            word.append(p0 + 1)
            dots[dn[p0]] = dots.get(dn[p0], 0) + 1
            lau["r_%d" % c] -= 1
        else:
            raise NotImplementedError("run of length %d (NH_%d idempotent) not implemented" % (ln, ln))
    return [dict(right_state=state_text(s), word=word, dots=dots, coeff="1", laurent={k: v for k, v in lau.items() if v})]


def crossing_degree(adj, a, b):
    if a > 0 and b > 0:
        if a == b:
            return -2
        return 1 if (a, b) in adj else 0
    if a > 0 and b < 0:
        return 1 if a == -b else 0
    if a < 0 and b > 0:
        return 1 if b == -a else 0
    return 0


def word_degree(adj, s, word):
    """q-degree of psi_word starting at the state s (dots not included)"""
    s = list(s)
    deg = 0
    for i in word:
        deg += crossing_degree(adj, s[i - 1], s[i])
        s[i - 1], s[i] = s[i], s[i - 1]
    return deg, tuple(s)


class PhiData:
    """the push-pull arrow Phi_TU = g_T psi_d psi_{w^U} g_U for an arrow pair of whole states (32 §1, R32_lib.Move)"""

    def __init__(self, RL, rep, adj, sT, sU):
        M = RL.Move(rep, sT, sU)
        if not M.ok:
            raise ValueError("no unique delta = 1 double coset")
        self.wd = RL.bubble(M.d)
        self.ww = RL.bubble(M.wU)
        self.ncc = M.ncc
        dg1, t1 = word_degree(adj, sT, self.wd)
        dg2, t2 = word_degree(adj, t1, self.ww)
        assert t1 == sU and t2 == sU
        self.deg = dg1 + dg2                     # g_T, g_U have degree 0; dots none
        self.want = 1 + Nruns(sT) - Nruns(sU)    # 26 §4: arrow degree 1 + o_T - o_U


# ------------------------------------------------------------------------------------------------ evaluation representation
PRIMES = (2147483647, 2147483629)


class EvalRep:
    def __init__(self, case, s0, nsets=3, seed=36, primes=PRIMES, params=None):
        self.case = case
        self.ct = CASES[case]
        self.adj = edges(self.ct)
        self.L = len(s0)
        cols = sorted(set(a for a in s0 if a > 0))
        self.cols = cols
        self.nc = {c: sum(1 for a in s0 if a == c) for c in cols}
        perms = [list(itertools.permutations(range(self.nc[c]))) for c in cols]
        self.G = [tuple(x) for x in itertools.product(*perms)]
        self.nG = len(self.G)
        self.gidx = {g: i for i, g in enumerate(self.G)}

        def compose(a, b):          # (a o b)_c(k) = a_c(b_c(k))
            return tuple(tuple(ac[bk] for bk in bc) for ac, bc in zip(a, b))

        def inv(a):
            out = []
            for ac in a:
                r = [0] * len(ac)
                for k, v in enumerate(ac):
                    r[v] = k
                out.append(tuple(r))
            return tuple(out)
        nG = self.nG
        self.e = self.gidx[tuple(tuple(range(self.nc[c])) for c in cols)]
        self.comp = np.zeros((nG, nG), dtype=np.int64)      # comp[g, sigma] = index of g o sigma
        self.idxpi = np.zeros((nG, nG), dtype=np.int64)     # idxpi[kappa, sigma] = index of sigma^{-1} o kappa
        for i, g in enumerate(self.G):
            for j, sg in enumerate(self.G):
                self.comp[i, j] = self.gidx[compose(g, sg)]
                self.idxpi[i, j] = self.gidx[compose(inv(sg), g)]
        self.primes = primes
        self.nsets = nsets
        self.mods = np.array([p for p in primes for _ in range(nsets)], dtype=np.int64)
        self.Q = len(self.mods)
        rnd = random.Random(seed)
        # V[q][c] = n_c distinct random non-zero values mod p_q
        self.V = []
        for q in range(self.Q):
            p = int(self.mods[q])
            vc = {}
            for c in cols:
                vals = set()
                while len(vals) < self.nc[c]:
                    vals.add(rnd.randrange(1, p))
                vc[c] = list(vals)
            self.V.append(vc)
        self.par = params or {}          # parameter values (default 1)
        self._Y = {}
        self._mq = self.mods[None, :, None]
        self.colpos = None

    # ----- parameters (all 1 by default)
    def pval(self, name):
        return self.par.get(name, 1)

    # ----- points
    def Y(self, s):
        """Y[p, q, g] = value of the variable of position p of the state s at the point g (0 at red positions)"""
        if s not in self._Y:
            Yv = np.zeros((self.L, self.Q, self.nG), dtype=np.int64)
            cnt = defaultdict(int)
            ci = {c: i for i, c in enumerate(self.cols)}
            for p, a in enumerate(s):
                if a <= 0:
                    continue
                k = cnt[a]
                cnt[a] += 1
                for gi, g in enumerate(self.G):
                    v = g[ci[a]][k]
                    for q in range(self.Q):
                        Yv[p, q, gi] = self.V[q][a][v]
            self._Y[s] = Yv
            if len(self._Y) > 200000:
                self._Y.clear()
        return self._Y[s]

    def zero(self):
        return np.zeros((self.nG, self.Q, self.nG), dtype=np.int64)

    def scalar(self, s, arr):
        """the operator {e: arr} (multiplication by a function of the state s), arr shape (Q, nG)"""
        A = self.zero()
        A[self.e] = arr % self.mods[:, None]
        return A

    def one(self):
        A = self.zero()
        A[self.e] = 1
        return A

    def inv_mod(self, arr):
        out = np.zeros_like(arr)
        for q in range(self.Q):
            p = int(self.mods[q])
            out[q] = [pow(int(x), p - 2, p) for x in arr[q]]
        return out

    def Qbig(self, a, b, yl, yr):
        """bigon polynomial of the pair (a, b) (left, right) evaluated (parameters as set; default 1)"""
        if a > 0 and b > 0:
            if a != b and (a, b) in self.adj:
                return self.pval("t_%d_%d" % (a, b)) * yl + self.pval("t_%d_%d" % (b, a)) * yr
            return None
        if a > 0 and b < 0:
            return self.pval("u_%d" % a) * yl if a == -b else None
        if a < 0 and b > 0:
            return self.pval("u_%d" % b) * yr if b == -a else None
        return None

    @staticmethod
    def key(a):
        return 10 ** 9 if a < 0 else a

    def letter(self, s, i):
        """psi_i (1-based) at the state s: (operator, target state)"""
        j = i - 1
        a, b = s[j], s[j + 1]
        t = list(s)
        t[j], t[j + 1] = b, a
        t = tuple(t)
        A = self.zero()
        if a > 0 and a == b:
            Yv = self.Y(t)
            den = (Yv[j] - Yv[j + 1]) % self.mods[:, None]
            r = self.pval("r_%d" % a)
            iv = self.inv_mod(den)
            # the swap of the k-th and (k+1)-th strands of colour a
            k = sum(1 for p in range(j) if s[p] == a)
            ci = self.cols.index(a)
            sw = [tuple(range(self.nc[c])) for c in self.cols]
            lst = list(sw[ci])
            lst[k], lst[k + 1] = lst[k + 1], lst[k]
            sw[ci] = tuple(lst)
            A[self.e] = (r * iv) % self.mods[:, None]
            A[self.gidx[tuple(sw)]] = (-r * iv) % self.mods[:, None]
            return A, t
        if self.key(a) < self.key(b):
            A[self.e] = 1
            return A, t
        Yv = self.Y(t)
        qq = self.Qbig(b, a, Yv[j] if b > 0 else None, Yv[j + 1] if a > 0 else None)
        A[self.e] = 1 if qq is None else qq % self.mods[:, None]
        return A, t

    def word(self, s, w):
        A = self.one()
        for i in w:
            l, s = self.letter(s, i)
            A = self.comp_ops(A, l)
        return A, s

    def comp_ops(self, A, B):
        """first A then B"""
        # T1[kappa, q, g, sigma] = A[sigma^{-1} kappa, q, g o sigma]
        nG = self.nG
        Ag = A[:, :, self.comp]                                   # [pi, q, g, sigma]
        T1 = Ag[self.idxpi[:, None, None, :], np.arange(self.Q)[None, :, None, None],
                np.arange(nG)[None, None, :, None], np.arange(nG)[None, None, None, :]]
        Bt = B.transpose(1, 2, 0)[None, :, :, :]                   # [1, q, g, sigma]
        prod = (T1 * Bt) % self.mods[None, :, None, None]
        return prod.sum(axis=3) % self._mq

    def from_json(self, s, terms):
        """klrw-json element (dots at the LEFT state s, then the word; coefficient at parameters 1) -> operator"""
        dn = dotnames(s)
        pos = {v: k for k, v in dn.items()}
        out = self.zero()
        for tm in terms:
            Wd, t = self.word(s, tm["word"])
            assert state_text(t) == tm["right_state"].replace("V", ""), (t, tm["right_state"])
            c = Fraction(tm["coeff"])
            Yv = self.Y(s)
            f = np.ones((self.Q, self.nG), dtype=np.int64)
            for q in range(self.Q):
                p = int(self.mods[q])
                f[q] = (c.numerator % p) * pow(c.denominator % p, p - 2, p) % p
            for nm, e in tm["dots"].items():
                for _ in range(int(e)):
                    f = (f * Yv[pos[nm]]) % self.mods[:, None]
            for nm, e in tm.get("laurent", {}).items():
                v = self.pval(nm)
                if v != 1:
                    for q in range(self.Q):
                        p = int(self.mods[q])
                        f[q] = f[q] * pow(v % p, int(e) % (p - 1), p) % p
            out = (out + self.comp_ops(self.scalar(s, f), Wd)) % self._mq
        return out

    def is_zero(self, A):
        return not A.any()

    def lin(self, pairs):
        """sum c_i A_i for integer / Fraction coefficients"""
        out = self.zero()
        for c, A in pairs:
            c = Fraction(c)
            cm = np.array([(c.numerator % int(p)) * pow(c.denominator % int(p), int(p) - 2, int(p)) % int(p)
                           for p in self.mods], dtype=np.int64)
            out = (out + (A % self._mq) * cm[None, :, None]) % self._mq
        return out


def modrank_kernel(vecs, p):
    """vecs: list of 1-d int64 arrays mod p (rows).  Returns (rank, basis of the left kernel as lists mod p)"""
    k = len(vecs)
    if k == 0:
        return 0, []
    M = np.array([v % p for v in vecs], dtype=object)
    # augment with identity to track combinations
    aug = [list(M[i]) + [1 if j == i else 0 for j in range(k)] for i in range(k)]
    ncol = len(vecs[0])
    r = 0
    piv_rows = []
    rows = aug
    for c in range(ncol):
        pr = None
        for i in range(r, k):
            if rows[i][c] % p:
                pr = i
                break
        if pr is None:
            continue
        rows[r], rows[pr] = rows[pr], rows[r]
        iv = pow(int(rows[r][c]), p - 2, p)
        rows[r] = [(x * iv) % p for x in rows[r]]
        for i in range(k):
            if i != r and rows[i][c] % p:
                f = rows[i][c]
                rows[i] = [(x - f * y) % p for x, y in zip(rows[i], rows[r])]
        r += 1
        if r == k:
            break
    ker = [rows[i][ncol:] for i in range(r, k)]
    return r, ker


def ratrec(a, p):
    """rational reconstruction of a mod p (small numerator / denominator)"""
    a %= p
    r0, r1 = p, a
    s0, s1 = 0, 1
    bound = int((p // 2) ** 0.5)
    while r1 > bound:
        qq = r0 // r1
        r0, r1 = r1, r0 - qq * r1
        s0, s1 = s1, s0 - qq * s1
    if s1 == 0 or abs(s1) > bound:
        return None
    return Fraction(r1, s1) if s1 > 0 else Fraction(-r1, -s1)
