"""
R41 (referee of 41) -- OWN exact evaluation engine and case data.  Nothing is imported from 39_* or 41_*.

Engine: POINT PULL-BACKS, written from 01 Def. A.2 / CONVENTIONS.md §5 (right action, parameters r = t = u = 1,
colour order 1 < 2 < ... < W).  For a ∈ e(s)Ae(t) and a point z of t (a value for every black position of t; None at
red positions), the linear functional  f |-> (f·a)(z)  on V_s is a finite combination  sum_z' w_z' f(z')  of point
evaluations at points z' of s.  It is computed from the generators, LAST generator first:
    dot x_p (state s):                    (f·x_p)(z)  = z_p f(z)
    psi_i, both strands colour c:         (f·psi_i)(z) = (f(z) - f(z^s))/(z_j - z_{j+1})          (j = i - 1)
    psi_i, key(s_j) < key(s_{j+1}):       (f·psi_i)(z) = f(z^s)
    psi_i, key(s_j) > key(s_{j+1}):       (f·psi_i)(z) = Q_{t_j t_{j+1}}(z_j, z_{j+1}) f(z^s),  t = target state
where z^s is z with the entries j, j+1 exchanged (a point of s), and Q at parameters 1 is: y_j + y_{j+1} for adjacent
black colours, y_black for a black strand of colour k next to the red strand W_k, 1 otherwise.  Products "first a then
b": pull back through b, then through a.  All weights are fractions.Fraction (exact; no modulus, no float).
The weights at z of the pull-back of a are the coefficients c_pi(a)(z) of 41 Lemma 41.0, one per colour-preserving
bijection pi (distinct pi give distinct points z' when the same-colour values of z are distinct).

Elements (39 §1.1-1.3, 26 Def. 26.1, 32 §2, 35 Thm 35.2'; read from the write-ups, not from 39's or 41's code):
    g_s  = product over the runs of s: run of 2 at p, p+1: x_p psi_{p+1}; run of 3: x_p^2 x_{p+1} psi_{p+1} psi_{p+2}
           psi_{p+1} (dots first, letters 1-based);
    Phi_D(s -> t) = g_s psi_{bubble(d)} psi_{bubble(w^t)} g_t, d = the run-minimal representative, w^t = block reversal;
    G_T  = g_x (whole) or g_x - sum_W a_W b_W / lambda_W (complement; summands, lambda and coset indices from
           39_data/idem_CASE.json.gz; whole W: the unique delta = 0 coset d, a = Phi_d, b = Phi_{d^-1};
           complement W: the recorded delta <= 0 cosets in the order (delta, d), a = Phi G_W, b = G_W Phi);
    Z_TU = G_T Phi_D G_U, D the recorded coset of 39_data/arrows_CASE*.json.gz (whole-whole: Phi_D).
Combinatorics (runs, double cosets with run-minimal representatives, bubble-sort words, block reversal) come from R32_lib
(an earlier referee's library, refereed in R32): they DEFINE the elements, so they must be the same as 39's.
"""
import os
import sys
import json
import gzip
import time
import resource
import hashlib
from fractions import Fraction
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R32_lib as RL  # noqa: E402  (read-only)

SCRATCH = "/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad"
MYPARTS = os.path.join(SCRATCH, "R41_parts")
BIG = 10 ** 9
T0 = time.time()
CT = {"A5_w3": ("A", 5), "A6_w3": ("A", 6), "D5_w5": ("D", 5)}


def log(*a):
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30
    print("[%7.1fs]" % (time.time() - T0), *a, "{%.2f GB}" % r, flush=True)


def jload(p):
    op = gzip.open if p.endswith(".gz") else open
    with op(p, "rt") as f:
        return json.load(f)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ------------------------------------------------------------------------------------------------ pull-backs
def _swap(z, j):
    z = list(z)
    z[j], z[j + 1] = z[j + 1], z[j]
    return tuple(z)


class Eng:
    def __init__(self, ct):
        self.adj = RL.edges(ct)
        self.nlet = 0
        self.cache = {}
        self.cache_max = 0          # 0: no memo (the default; behaviour of the first version)
        self.nhit = 0
        self.nmiss = 0

    def qval(self, tj, tk, u, v):
        """Q_{t_j t_{j+1}}(y_j, y_{j+1}) at parameters 1 (01 Def. A.2 / CONVENTIONS §3 table)"""
        if tj > 0 and tk > 0:
            if tj == tk:
                return 0
            return u + v if (tj, tk) in self.adj else 1
        if tj > 0 and tk < 0:
            return u if tj == -tk else 1
        if tj < 0 and tk > 0:
            return v if tk == -tj else 1
        raise ValueError("two red strands cross")

    def pb_gen(self, s, gen, D):
        """pull back the distribution D (points of the target of gen) through the generator gen at the state s"""
        out = defaultdict(Fraction)
        self.nlet += 1
        if gen[0] == "x":
            p = gen[1]
            for z, w in D.items():
                out[z] += w * z[p]
        else:
            j = gen[1] - 1
            a, b = s[j], s[j + 1]
            if a > 0 and a == b:
                for z, w in D.items():
                    q = w / (z[j] - z[j + 1])
                    out[z] += q
                    out[_swap(z, j)] -= q
            else:
                ka = a if a > 0 else BIG
                kb = b if b > 0 else BIG
                if ka < kb:
                    for z, w in D.items():
                        out[_swap(z, j)] += w
                else:
                    # target state t has t_j = b, t_{j+1} = a
                    for z, w in D.items():
                        out[_swap(z, j)] += w * self.qval(b, a, z[j], z[j + 1])
        return {z: w for z, w in out.items() if w}

    def pb(self, el, D):
        """pull back D through the element el (see Elem).  [added 03:05, after the first decisive runs had started]
        Optional memo (self.cache_max > 0; off by default): for elements marked el.ck (the idempotents G_T of complement
        types and the arrows Z_TU), the pull-back of each single point is stored and D is pulled back by linearity,
        sum_z D[z] * pb(el, {z: 1}) -- the same exact numbers, computed once per (element, point)."""
        if not D:
            return {}
        if self.cache_max and el.ck:
            out = defaultdict(Fraction)
            for z, w in D.items():
                ky = (id(el), z)
                r = self.cache.get(ky)
                if r is None:
                    r = self._pb(el, {z: Fraction(1)})
                    if len(self.cache) >= self.cache_max:
                        self.cache.clear()
                    self.cache[ky] = r
                    self.nmiss += 1
                else:
                    self.nhit += 1
                for zp, v in r.items():
                    out[zp] += w * v
            return {z: w for z, w in out.items() if w}
        return self._pb(el, D)

    def _pb(self, el, D):
        k = el.kind
        if k == "w":
            for st, gen in reversed(el.steps):
                D = self.pb_gen(st, gen, D)
                if not D:
                    return {}
            return D
        if k == "prod":
            for f in reversed(el.parts):
                D = self.pb(f, D)
                if not D:
                    return {}
            return D
        if k == "sum":
            out = defaultdict(Fraction)
            for c, f in el.parts:
                for z, w in self.pb(f, D).items():
                    out[z] += c * w
            return {z: w for z, w in out.items() if w}
        raise ValueError(k)


class Elem:
    """kind 'w': a word (source state, generators in multiplication order); 'prod': product (first first); 'sum':
    linear combination [(Fraction, Elem)].  src / tgt: states."""
    __slots__ = ("kind", "steps", "parts", "src", "tgt", "ck")

    def __init__(self, kind, src, tgt, steps=None, parts=None):
        self.kind, self.src, self.tgt, self.steps, self.parts = kind, src, tgt, steps, parts
        self.ck = False             # True: pull-backs of single points may be memoised (Eng.cache_max > 0)


def word(s, gens):
    steps = []
    cur = tuple(s)
    for g in gens:
        steps.append((cur, g))
        if g[0] == "p":
            cur = RL.apply_word_state(cur, [g[1]])
    return Elem("w", tuple(s), cur, steps=steps)


def prod(*parts):
    for a, b in zip(parts, parts[1:]):
        assert a.tgt == b.src, ("states do not match", a.tgt, b.src)
    return Elem("prod", parts[0].src, parts[-1].tgt, parts=list(parts))


def lin(pairs):
    s, t = pairs[0][1].src, pairs[0][1].tgt
    for c, e in pairs:
        assert e.src == s and e.tgt == t
    return Elem("sum", s, t, parts=[(Fraction(c), e) for c, e in pairs])


def gdiv_gens(s):
    gens = []
    for (c, p0, ln) in RL.runs(s):
        if ln == 1:
            continue
        if ln == 2:
            gens += [("x", p0), ("p", p0 + 1)]
        elif ln == 3:
            gens += [("x", p0), ("x", p0), ("x", p0 + 1), ("p", p0 + 1), ("p", p0 + 2), ("p", p0 + 1)]
        else:
            raise NotImplementedError("run of length %d" % ln)
    return gens


def inverse(d):
    out = [None] * len(d)
    for p, q in enumerate(d):
        out[q] = p
    return out


# ------------------------------------------------------------------------------------------------ case data
class Case:
    def __init__(self, case):
        self.case = case
        self.ct = CT[case]
        tl = jload(os.path.join(HERE, "26_data", "terms_%s.json" % case))
        ty = tl["types"]
        self.n = len(ty)
        self.whole = [bool(t["member"]) for t in ty]
        self.st = [RL.parse_state(t["member"] if t["member"] else t["combination"][0][0]) for t in ty]
        self.combo = [[(RL.parse_state(s), int(c)) for s, c in t["combination"]] for t in ty]
        cp = os.path.join(HERE, "39_data", "cartan_%s.json.gz" % case)
        cd = jload(cp)
        self.cartan_sha = sha(cp)
        self.c2 = {tuple(map(int, k.split(","))): int(v) for k, v in cd["c2"].items()}
        self.arrows = set(tuple(a) for a in cd["arrows"])
        self.out = defaultdict(list)
        for (a, b) in sorted(self.arrows):
            self.out[a].append(b)
        d = {}
        for f in sorted(os.listdir(os.path.join(HERE, "39_data"))):
            if f == "arrows_%s.json.gz" % case or (f.startswith("arrows_%s_p" % case) and f.endswith(".json.gz")):
                d.update(jload(os.path.join(HERE, "39_data", f)))
        self.arr = {tuple(map(int, k.split(","))): v[0] for k, v in d.items()}
        assert set(self.arr) == self.arrows, "arrow table != arrow list"
        ip = os.path.join(HERE, "39_data", "idem_%s.json.gz" % case)
        self.idem = {r["T"]: r for r in jload(ip)["rows"]} if os.path.exists(ip) else {}
        for T, r in self.idem.items():
            assert RL.parse_state(r["x"]) == self.st[T], ("idem record state differs", T)
        self.eng = Eng(self.ct)
        self._G = {}
        self._Z = {}
        self._g = {}

    def cosets(self, s, t):
        out = RL.double_cosets(self.eng.adj, s, t)
        out.sort(key=lambda c: (c["delta"], c["d"]))
        return out

    def g(self, s):
        if s not in self._g:
            self._g[s] = word(s, gdiv_gens(s))
        return self._g[s]

    def phi(self, s, t, d):
        w1 = word(s, [("p", i) for i in RL.bubble(d)])
        assert w1.tgt == tuple(t), ("bubble word does not reach t", s, t, d)
        w2 = word(t, [("p", i) for i in RL.bubble(RL.block_reversal(t, d, s))])
        assert w2.tgt == tuple(t)
        return prod(self.g(s), w1, w2, self.g(t))

    def G(self, T, lam_override=None):
        """the idempotent of type T (lam_override: {W: lambda} replaces recorded scalars -- for controls)"""
        key = (T, tuple(sorted(lam_override.items())) if lam_override else None)
        if key in self._G:
            return self._G[key]
        x = self.st[T]
        if self.whole[T]:
            el = self.g(x)
        else:
            rec = self.idem[T]
            terms = [(1, self.g(x))]
            for Ws, m in sorted(rec["summands"].items(), key=lambda kv: int(kv[0])):
                W = int(Ws)
                assert m == 1, "multiplicity > 1"
                info = rec["info"][Ws]
                lam = Fraction(info["lam"])
                if lam_override and W in lam_override:
                    lam = Fraction(lam_override[W])
                t = self.st[W]
                if self.whole[W]:
                    cos = self.cosets(x, t)
                    c0 = [c for c in cos if c["delta"] == 0]
                    assert len(c0) == 1 and all(c["delta"] >= 0 for c in cos)
                    d = c0[0]["d"]
                    a = self.phi(x, t, d)
                    b = self.phi(t, x, inverse(d))
                else:
                    ca = [c for c in self.cosets(x, t) if c["delta"] <= 0]
                    cb = [c for c in self.cosets(t, x) if c["delta"] <= 0]
                    assert [len(ca), len(cb)] == list(info["n_cosets"]), ("coset counts differ", T, W)
                    GW = self.G(W)
                    a = prod(self.phi(x, t, ca[info["a_coset"]]["d"]), GW)
                    b = prod(GW, self.phi(t, x, cb[info["b_coset"]]["d"]))
                terms.append((-1 / lam, prod(a, b)))
            el = lin(terms)
            el.ck = True
        self._G[key] = el
        return el

    def Z(self, T, U):
        if (T, U) not in self._Z:
            ph = self.phi(self.st[T], self.st[U], self.arr[(T, U)])
            if self.whole[T] and self.whole[U]:
                el = ph
            else:
                el = prod(self.G(T), ph, self.G(U))
            el.ck = True
            self._Z[(T, U)] = el
        return self._Z[(T, U)]

    def decomposition_ok(self, T):
        """(H1) as an identity of 26's combinations: [x] - combo(T) = sum_W m_W combo(W)"""
        r = defaultdict(int)
        r[self.st[T]] += 1
        for s, c in self.combo[T]:
            r[s] -= c
        for Ws, m in self.idem[T]["summands"].items():
            for s, c in self.combo[int(Ws)]:
                r[s] -= m * c
        return all(v == 0 for v in r.values())


# ------------------------------------------------------------------------------------------------ points
def value_sets(case_colours, Q, rng, lo=-60, hi=60):
    """Q value sets {colour: [n_c distinct integers]} drawn with rng"""
    out = []
    for _ in range(Q):
        out.append({c: rng.sample(range(lo, hi + 1), n) for c, n in sorted(case_colours.items())})
    return out


def point(s, vals, perm=None):
    """the point of the state s: the k-th strand of colour c gets vals[c][perm[c][k]] (perm None: identity)"""
    cnt = defaultdict(int)
    z = []
    for a in s:
        if a > 0:
            k = cnt[a]
            cnt[a] += 1
            z.append(vals[a][perm[a][k] if perm else k])
        else:
            z.append(None)
    return tuple(z)


def colours(s):
    out = defaultdict(int)
    for a in s:
        if a > 0:
            out[a] += 1
    return dict(out)


def canon(s, z):
    """class of the point z of s under the run group of s (values sorted inside each run)"""
    z = list(z)
    for (c, p0, ln) in RL.runs(s):
        if ln > 1:
            z[p0:p0 + ln] = sorted(z[p0:p0 + ln])
    return tuple(z)


def symm(s, D):
    out = defaultdict(Fraction)
    for z, w in D.items():
        out[canon(s, z)] += w
    return {z: w for z, w in out.items() if w}


# ------------------------------------------------------------------------------------------------ exact linear algebra
P61 = 2 ** 61 - 1


def lcm(a, b):
    from math import gcd
    return a * b // gcd(a, b)


def int_rows(rows):
    """rows of Fractions -> integer rows (each row times the lcm of its denominators)"""
    out = []
    for r in rows:
        D = 1
        for x in r:
            D = lcm(D, x.denominator)
        out.append([int(x * D) for x in r])
    return out


def rank_mod_pivots(rows, p=P61):
    """rank mod p of an integer matrix (a lower bound of the rank over Q) and the pivot columns"""
    M = [[x % p for x in r] for r in rows]
    piv = []
    r = 0
    ncol = len(M[0]) if M else 0
    for c in range(ncol):
        pr = next((i for i in range(r, len(M)) if M[i][c]), None)
        if pr is None:
            continue
        M[r], M[pr] = M[pr], M[r]
        iv = pow(M[r][c], p - 2, p)
        M[r] = [(x * iv) % p for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c]:
                f = M[i][c]
                M[i] = [(x - f * y) % p for x, y in zip(M[i], M[r])]
        piv.append(c)
        r += 1
        if r == len(M):
            break
    return r, piv


def rref(rows, ncol):
    """exact RREF over Q (list of rows of Fractions, zero rows dropped)"""
    M = [[Fraction(x) for x in r] for r in rows]
    out = []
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
    return [tuple(row) for row in M[:r]]


def left_kernel(M, n, cols):
    """exact basis (RREF) of {mu in Q^n : mu M[:, cols] = 0}"""
    # mu M_cols = 0  <=>  M_cols^T mu^T = 0: right kernel of the transpose
    A = [[M[i][c] for i in range(n)] for c in cols]
    R = rref(A, n)
    pivs = []
    for row in R:
        pivs.append(next(j for j, x in enumerate(row) if x != 0))
    free = [j for j in range(n) if j not in pivs]
    basis = []
    for f in free:
        v = [Fraction(0)] * n
        v[f] = Fraction(1)
        for row, pc in zip(R, pivs):
            v[pc] = -row[f]
        basis.append(v)
    return rref(basis, n) if basis else []
