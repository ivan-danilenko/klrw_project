"""
R42 -- exact checks in klrw (sage -python), D_6 w6 (17 strands), of 42's complement idempotents (Theorem 42.2) and of
relation blocks of 42's repaired pilot, chosen by R42_sample.py with my seed.  OWN element construction: nothing from
42_* is imported (and no 42 code is read at run time); combinatorics from R32_lib (an earlier referee's library: runs,
double cosets with run-minimal representatives, bubble-sort words, block reversal), klrw through alg.py.  The element
class `One` (elements at parameters r = t = u = 1: {(braid, dot exponents): QQ}, the product of two basis terms computed
in klrw over the parameter ring and evaluated at 1 at once) is copied from R39_klrw.py (an earlier referee's code).

Definitions (26 Def. 26.1, 42 §1, 32 §2), parameters 1:
  g_s   = product over the runs of s of x^{k-1} ... x^1 psi_{w_0} with MY reduced words of w_0 (S_2: s1; S_3: s2 s1 s2;
          S_4: s1 s2 s3 s1 s2 s1) -- different from 42's words for k = 3, 4 (Prop. 42.1(i): independence of the word);
  Phi_D = g_s psi_{bubble(d)} psi_{bubble(w^t)} g_t (d the run-minimal representative, w^t = R32_lib.block_reversal);
  g_T   = sum_D gamma_D Phi_D with 42's stored gamma_D (pilot meta / pilot idempotent sets);
  Z_TU  = [g_T] Phi_d [g_U] with 42's stored arrow coset d.
Checks:
  idem  : delta = 0 self cosets (own enumeration) = 42's ds; #ds = 1 + sum c_W^2; g != 0; g g = g; g Phi_D = Phi_D g and
          g Phi_D in QQ g for every delta = 0 D (g is the unit of a one-dimensional factor of A_0); for every whole
          summand W: min delta(x -> y_W) >= 0 and g b = 0 for every delta = 0 push-pull b: x -> y_W; for every
          complement summand W (source y): g b c = 0 for all delta = 0 b: x -> y, c: y -> x (capped);
          controls: one gamma + 12345 -> g g != g; g_x - g (the complementary idempotent) -> some g' b != 0.
  block : middles = {U: T - U - V edges of 29's arrow file}; whole-whole arrow coset = my unique delta = 1 coset (and
          min delta >= 1); complement-end coset is a delta = 1 coset and Z != 0; every stored row vanishes exactly;
          rank over QQ of the k products = k - #rows = [q^2]C'_TV (42's cartan file); control: one coefficient + 1 in
          one row -> non-zero.

    sage -python R42_klrw.py GROUP [--budget SECONDS] [--sample FILE] [--part i/n]     GROUP in idem, main, D, S
"""
import os
import sys
import time
import gzip
import json
import hashlib
from fractions import Fraction
from collections import defaultdict, Counter

sys.setrecursionlimit(50000)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R32_lib as RL  # noqa: E402  (read-only; earlier referee's library)
from alg import Alg  # noqa: E402
from sage.all import QQ, matrix  # noqa: E402

T00 = time.time()


def log(*a):
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30
    print("[%7.1fs]" % (time.time() - T00), *a, "{%.2f GB}" % r, flush=True)


def jload(p):
    op = gzip.open if p.endswith(".gz") else open
    with op(p, "rt") as f:
        return json.load(f)


class One:
    """elements of A at parameters 1: {(braid, dot exponent tuple): QQ} (copied from R39_klrw.One)"""

    def __init__(self, ct, seq):
        self.A = Alg(ct, seq, base=QQ)
        self.K = self.A.K
        self.D = self.A.D
        names = [str(g) for g in self.D.gens()]
        self.DI = [i for i, nm in enumerate(names) if nm.startswith("x_")]
        self.DN = [names[i] for i in self.DI]
        self.gen = dict(zip(names, self.D.gens()))
        self.pc = {}
        self.nprod = 0

    def conv(self, el):
        out = defaultdict(lambda: QQ(0))
        for b, poly in el:
            for exp, c in poly.dict().items():
                out[(b, tuple(exp[i] for i in self.DI))] += QQ(c)
        return {k: v for k, v in out.items() if v}

    def dmono(self, de):
        m = self.D.one()
        for nm, e in zip(self.DN, de):
            if e:
                m *= self.gen[nm] ** e
        return m

    def bprod(self, k1, k2):
        r = self.pc.get((k1, k2))
        if r is None:
            (b1, d1), (b2, d2) = k1, k2
            if b1.right_state() != b2.left_state():
                r = ()
            else:
                z = self.K.term(b1, self.dmono(d1)) * self.K.term(b2, self.dmono(d2))
                self.nprod += 1
                r = tuple(self.conv(z).items())
                if self.nprod % 300 == 0:
                    for f in (lambda: self.K.product_on_basis.clear_cache(),
                              lambda: self.K.right_base_action._act_on_bases_.clear_cache()):
                        try:
                            f()
                        except Exception:
                            pass
            if len(self.pc) > 150000:
                self.pc.clear()
            self.pc[(k1, k2)] = r
        return r

    def mul(self, x, y):
        out = defaultdict(lambda: QQ(0))
        for k1, c1 in x.items():
            for k2, c2 in y.items():
                for k, c in self.bprod(k1, k2):
                    out[k] += c * c1 * c2
        return {k: v for k, v in out.items() if v}

    @staticmethod
    def lin(*pairs):
        out = defaultdict(lambda: QQ(0))
        for c, x in pairs:
            for k, v in x.items():
                out[k] += QQ(c) * v
        return {k: v for k, v in out.items() if v}

    def degrees(self, x):
        out = set()
        for (b, de) in x:
            bd = self.K.braid_degree(b)
            bd = int(bd) if isinstance(bd, int) else int(bd.ordinary_grading())
            out.add(bd + 2 * sum(de))
        return out


def prop(x, g):
    """x = lambda g for some lambda in QQ (lambda = 0 allowed)?  returns lambda or None"""
    if not x:
        return QQ(0)
    k = next(iter(g))
    lam = x.get(k, QQ(0)) / g[k]
    return lam if One.lin((1, x), (-lam, g)) == {} else None


W0 = {2: [1], 3: [2, 1, 2], 4: [1, 2, 3, 1, 2, 1]}     # my reduced words of w_0 in S_k (1-based, relative to the run)


class Build:
    def __init__(self, O, st, nW, gam, adj):
        self.O, self.st, self.nW, self.gam, self.adj = O, st, nW, gam, adj
        self.cache = {}

    def letters(self, s, word, x):
        for i in word:
            x = self.O.mul(x, self.O.conv(self.O.A.x(RL.state_text(s), i)))
            s = RL.apply_word_state(s, [i])
        return x, s

    def gdiv(self, s):
        key = ("g", s)
        if key in self.cache:
            return self.cache[key]
        txt = RL.state_text(s)
        x = self.O.conv(self.O.A.e(txt))
        for (c, p0, ln) in RL.runs(s):
            if ln == 1:
                continue
            if ln > 4:
                raise NotImplementedError(ln)
            el = self.O.A.e(txt)
            for m in range(ln - 1):
                el = el * self.O.A.dot(txt, p0 + 1 + m) ** (ln - 1 - m)
            y = self.O.conv(el)
            y, t = self.letters(s, [p0 + w for w in W0[ln]], y)
            assert t == s
            x = self.O.mul(x, y)
        self.cache[key] = x
        return x

    def pp(self, s, t, d):
        key = ("pp", s, t, tuple(d))
        if key in self.cache:
            return self.cache[key]
        x = self.gdiv(s)
        x, s1 = self.letters(s, RL.bubble(d), x)
        assert s1 == t, (s, t, d)
        x, s2 = self.letters(t, RL.bubble(RL.block_reversal(t, d, s)), x)
        assert s2 == t
        x = self.O.mul(x, self.gdiv(t))
        self.cache[key] = x
        return x

    def cosets(self, s, t):
        key = ("cos", s, t)
        if key not in self.cache:
            out = RL.double_cosets(self.adj, s, t)
            out.sort(key=lambda c: (c["delta"], c["d"]))
            self.cache[key] = out
        return self.cache[key]

    def idem(self, T, gamma=None):
        key = ("G", T) if gamma is None else None
        if key and key in self.cache:
            return self.cache[key]
        x = self.st[T]
        g = self.gam[T]
        gm = gamma or g["gamma"]
        out = self.O.lin(*[(QQ(str(Fraction(c))), self.pp(x, x, d)) for c, d in zip(gm, g["ds"]) if Fraction(c)])
        if key:
            self.cache[key] = out
        return out

    def Z(self, T, U, d):
        x = self.pp(self.st[T], self.st[U], d)
        if T >= self.nW:
            x = self.O.mul(self.idem(T), x)
        if U >= self.nW:
            x = self.O.mul(x, self.idem(U))
        return x


def check_idem(B, T, dec, st, nW, stat):
    O = B.O
    x = B.st[T]
    g0 = B.gam[T]
    tag = "mult2" if dec["cls"].startswith("degree 0, a mult") else "free"
    t1 = time.time()
    cs = B.cosets(x, x)
    mine = sorted(c["d"] for c in cs if c["delta"] == 0)
    stat["[%s] min delta(x -> x) = 0 (own cosets): %s" % (tag, cs[0]["delta"] == 0)] += 1
    stat["[%s] own delta = 0 self cosets = 42's ds: %s" % (tag, mine == sorted(g0["ds"]))] += 1
    others = {int(W): p for W, p in dec["dec"].items() if int(W) != T}
    n0p = 1 + sum(v * v for p in others.values() for v in p.values())
    stat["[%s] #ds = 1 + sum c_W^2: %s" % (tag, len(mine) == n0p)] += 1
    Phis = [B.pp(x, x, d) for d in g0["ds"]]
    g = B.idem(T)
    stat["[%s] g != 0: %s" % (tag, bool(g))] += 1
    gg = O.mul(g, g)
    stat["[%s] g g = g exactly: %s" % (tag, O.lin((1, gg), (-1, g)) == {})] += 1
    cen = one = True
    for Ph in Phis:
        a, b = O.mul(g, Ph), O.mul(Ph, g)
        cen = cen and O.lin((1, a), (-1, b)) == {}
        one = one and prop(a, g) is not None
    stat["[%s] g central in A_0 (g Phi_D = Phi_D g, all delta = 0 D): %s" % (tag, cen)] += 1
    stat["[%s] g A_0 = QQ g (g Phi_D in QQ g, all D): %s" % (tag, one)] += 1
    gx = B.gdiv(x)
    gc = O.lin((1, gx), (-1, g))       # control: the complementary idempotent

    def class_test(h, record):
        ok = True
        for W, p in sorted(others.items()):
            y = B.st[W]
            cxy = B.cosets(x, y)
            if W < nW:
                if record:
                    stat["[%s] whole summand: min delta(x -> y_W) >= 0: %s" % (tag, cxy[0]["delta"] >= 0)] += 1
                for c in cxy:
                    if c["delta"] != 0:
                        continue
                    b = B.pp(x, y, c["d"])
                    z = O.mul(h, b) == {}
                    if record:
                        stat["[%s] g b = 0 (b: delta = 0 push-pull to a whole summand's state): %s" % (tag, z)] += 1
                    ok = ok and z
            else:
                cyx = B.cosets(y, x)
                bs = [c["d"] for c in cxy if c["delta"] == 0][:4]
                cs_ = [c["d"] for c in cyx if c["delta"] == 0][:4]
                for db in bs:
                    hb = O.mul(h, B.pp(x, y, db))
                    for dc in cs_:
                        z = O.mul(hb, B.pp(y, x, dc)) == {}
                        if record:
                            stat["[%s] g b c = 0 (complement summand, delta = 0 b, c; capped 4 x 4): %s" % (tag, z)] += 1
                        ok = ok and z
        return ok
    ok = class_test(g, True)
    stat["[%s] class test passed (all of the above zero): %s" % (tag, ok)] += 1
    if others:
        bad = class_test(gc, False)
        stat["[%s] control: g_x - g fails the class test: %s" % (tag, not bad)] += 1
    gam2 = [Fraction(c) for c in g0["gamma"]]
    j = next(i for i, c in enumerate(gam2) if c)
    gam2[j] += 12345
    h = B.idem(T, gamma=[str(c) for c in gam2])
    stat["[%s] control: one gamma + 12345 -> not idempotent: %s" % (tag, O.lin((1, O.mul(h, h)), (-1, h)) != {})] += 1
    stat["[%s] types" % tag] += 1
    log("  idempotent %d (%s, n0 = %d, %d klrw terms, %.0f s)" % (T, tag, len(g0["ds"]), len(g), time.time() - t1))


def check_block(B, key, b, edges, nW, stat):
    O = B.O
    T, V = (int(x) for x in key.split(","))
    kind = b["kind"] if not (b["kind"] == "C" and T == V) else "S"
    Us = b["m"]
    k = len(Us)
    t1 = time.time()
    mids = sorted(U for U in edges.get(T, ()) if U in edges.get(V, ()))
    stat["[%s] middles = {U: T-U, U-V edges of 29's arrows}: %s" % (kind, mids == sorted(Us))] += 1
    Z1, Z2 = {}, {}
    for U in Us:
        for (A_, C_, store) in ((T, U, Z1), (U, V, Z2)):
            d = b["arrows"]["%d,%d" % (A_, C_)]
            cs = B.cosets(B.st[A_], B.st[C_])
            one = [c["d"] for c in cs if c["delta"] == 1]
            if A_ < nW and C_ < nW:
                ok = len(one) == 1 and cs[0]["delta"] >= 1 and one[0] == d
                stat["[%s] whole arrow: stored coset = my unique delta = 1 coset, min delta >= 1: %s" % (kind, ok)] += 1
            else:
                stat["[%s] complement-end arrow: stored coset is a delta = 1 coset: %s" % (kind, d in one)] += 1
            z = B.Z(A_, C_, d)
            stat["[%s] arrow element non-zero: %s" % (kind, bool(z))] += 1
            stat["[%s] arrow element homogeneous: %s" % (kind, len(O.degrees(z)) == 1)] += 1
            store[U] = z
    paths = [O.mul(Z1[U], Z2[U]) for U in Us]
    rows = [[Fraction(c) for c in r] for r in b["r"]]
    ok = True
    for row in rows:
        tot = O.lin(*[(QQ(str(c)), p) for c, p in zip(row, paths) if c])
        ok = ok and tot == {}
    stat["[%s] every stored relation row vanishes exactly: %s" % (kind, ok)] += 1
    keys = sorted(set(kk for p in paths for kk in p), key=str)
    pos = {kk: i for i, kk in enumerate(keys)}
    M = matrix(QQ, k, max(1, len(keys)))
    for i, p in enumerate(paths):
        for kk, c in p.items():
            M[i, pos[kk]] = c
    rk = M.rank()
    Rm = matrix(QQ, [[QQ(str(c)) for c in r] for r in rows]) if rows else None
    indep = (Rm.rank() == len(rows)) if rows else True
    stat["[%s] rank over QQ of the products = k - #rows (rows independent): %s" % (kind, rk == k - len(rows) and indep)] += 1
    stat["[%s] rank over QQ of the products = [q^2]C'_TV (42's cartan file): %s" % (kind, rk == b["c2"])] += 1
    if rows:
        row = list(rows[0])
        j = next(i for i, c in enumerate(row) if c)
        row[j] += 1
        tot = O.lin(*[(QQ(str(c)), p) for c, p in zip(row, paths) if c])
        stat["[%s] control (one coefficient + 1) does not vanish: %s" % (kind, tot != {})] += 1
    stat["[%s] blocks" % kind] += 1
    log("  block %s (%s, k = %d, %d rows, rank %d, c2 %d, %.0f s)" % (key, kind, k, len(rows), rk, b["c2"],
                                                                     time.time() - t1))


def main():
    a = sys.argv[1:]
    group = a[0]
    budget = float(a[a.index("--budget") + 1]) if "--budget" in a else 1e9
    first = int(a[a.index("--first") + 1]) if "--first" in a else None     # smoke tests only
    pred = os.path.join(HERE, "R42_data", "pred_R42.txt")
    log("prediction file %s SHA-256 %s" % (pred, hashlib.sha256(open(pred, "rb").read()).hexdigest()))
    spath = a[a.index("--sample") + 1] if "--sample" in a else os.path.join(HERE, "R42_data", "klrw_sample.json")
    S = json.load(open(spath))
    if "--part" in a:          # i/n: every n-th item from i (parallel parts of one group)
        pi, pn = (int(x) for x in a[a.index("--part") + 1].split("/"))
        S["idem_types"] = S["idem_types"][pi::pn]
        S["groups"] = {kk: v[pi::pn] for kk, v in S["groups"].items()}
    nW = S["nW"]
    st = {int(W): RL.parse_state(s) for W, s in S["states"].items()}
    gam = {int(W): g for W, g in S["idem"].items()}
    ty = jload(os.path.join(HERE, "29_data", "types_D6_w6.json.gz"))
    cover = RL.state_text(RL.parse_state(ty["whole"][0]))
    O = One(["D", 6], cover.replace("V", ""))
    B = Build(O, st, nW, gam, RL.edges(("D", 6)))
    log("klrw algebra built (17 strands); sample seed %s; group %s" % (S["seed"], group))
    stat = Counter()
    if group == "idem":
        for T in S["idem_types"][:first]:
            if time.time() - T00 > budget:
                stat["NOT DONE (budget)"] += 1
                continue
            check_idem(B, T, S["dec"][str(T)], st, nW, stat)
            log("   %s" % dict(stat))
    else:
        ar = jload(os.path.join(HERE, "29_data", "arrows_D6_w6.json.gz"))["arrows"]
        edges = defaultdict(set)
        for x, y, _ in ar:
            edges[x].add(y)
            edges[y].add(x)
        for key in S["groups"][group][:first]:
            if time.time() - T00 > budget:
                stat["NOT DONE (budget)"] += 1
                continue
            check_block(B, key, S["blocks"][key], edges, nW, stat)
            log("   %s" % dict(stat))
    # run-4 sanity: my g_s idempotent at the states with a run of length 4 that were used
    n4 = 0
    for (kind, *rest), val in list(B.cache.items()):
        if kind == "g" and any(ln == 4 for _, _, ln in RL.runs(rest[0])) and n4 < 5:
            n4 += 1
            stat["g_s with a run of length 4 (my word) idempotent: %s" % (O.lin((1, O.mul(val, val)), (-1, val)) == {})] += 1
    log("RESULT group %s:" % group)
    for kk, v in sorted(stat.items()):
        log("   %6d  %s" % (v, kk))


if __name__ == "__main__":
    main()
