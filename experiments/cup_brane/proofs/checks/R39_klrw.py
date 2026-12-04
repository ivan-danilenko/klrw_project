"""
R39 -- exact check in klrw (sage -python) of the relations and of d^2 = 0 at blocks of the sl_7 omega_3 complex chosen
by R39_klrw_prep.py with my seed (first types NOT in any of 39's klrw logs).  Own element construction: nothing from
39_* is imported.  Combinatorics from R32_lib (an earlier referee's library: runs, double cosets with run-minimal
representatives, bubble-sort words, block reversal), klrw through alg.py; elements are kept AT PARAMETERS 1: a dict
{(braid, dot exponents): QQ}; the product of two basis terms is computed in klrw over the parameter ring and evaluated
at r = t = u = 1 at once (evaluation is a ring map compatible with the KLRW basis, 01 Thm A.5(iv)).

Definitions (39 §1.2, §1.3; 26 Def. 26.1; 32 §1; 35 Thm 35.2), parameters 1:
  g_s   = product over the runs of s: length 2 at positions p, p+1: x_p psi_{p+1};  length 3: x_p^2 x_{p+1} psi_{p+1}
          psi_{p+2} psi_{p+1} (dots first; letters 1-based);
  Phi_D = g_s psi_{bubble(d)} psi_{bubble(w^t)} g_t, d the run-minimal representative, w^t = R32_lib.block_reversal;
  G_T   = g_x - sum_W a_W b_W / lambda_W at a complement T with source x (summands W and lambda_W from
          39_data/idem_A6_w3.json.gz; whole W: the unique delta = 0 coset, a = Phi_D, b = Phi_{D^-1}; complement W:
          the recorded delta <= 0 cosets (order of (delta, d)), a = Phi_Da G_W, b = G_W Phi_Db, recursively);
  Z_TU  = [G_T] Phi_D [G_U] with D the coset of 39_data/arrows_A6_w3_p*of6.json.gz.
Checks per block (T0, T2) with middles U_1..U_k:
  (R)   every relation row mu of rel_A6_w3: sum_U mu_U Z_TU Z_UV == 0 exactly;
  (rk)  rank over Q of the k products = k - dim R;
  (d2)  every distinct non-zero d^2 vector v of the complex at the block: sum_U v_U Z_TU Z_UV == 0 exactly (this is
        condition 2 of 26 Lemma 26.15 at those components, independent of 39's relation rows);
  (1)   every arrow element built: non-zero, homogeneous of degree 1 + N_{x_T} - N_{x_U};
  (G)   every complement idempotent built: G^2 = G, G != 0, G != g_x, and b_W a_W = lambda_W g_W at each summand.
  Control: in the first block with a relation of >= 2 terms, one coefficient negated -> must fail.

    sage -python R39_klrw.py SAMPLEFILE --part i n [--budget SECONDS]
"""
import os
import sys
import time
import gzip
import json
from fractions import Fraction
from collections import defaultdict, Counter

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
    """elements of A at parameters 1: {(braid, dot exponent tuple): QQ}"""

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


class Build:
    def __init__(self, O, st, whole, arr, idem, adj):
        self.O, self.st, self.whole, self.arr, self.idem, self.adj = O, st, whole, arr, idem, adj
        self.cache = {}
        self.stat = Counter()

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
            if ln == 2:
                y = self.O.conv(self.O.A.dot(txt, p0 + 1))
                y, _ = self.letters(s, [p0 + 1], y)
            elif ln == 3:
                y = self.O.conv(self.O.A.dot(txt, p0 + 1) ** 2 * self.O.A.dot(txt, p0 + 2))
                y, _ = self.letters(s, [p0 + 1, p0 + 2, p0 + 1], y)
            else:
                raise NotImplementedError(ln)
            x = self.O.mul(x, y)
        self.cache[key] = x
        return x

    def pp(self, s, t, d):
        x = self.gdiv(s)
        x, s1 = self.letters(s, RL.bubble(d), x)
        assert s1 == t, (s, t, d)
        x, s2 = self.letters(t, RL.bubble(RL.block_reversal(t, d, s)), x)
        assert s2 == t
        return self.O.mul(x, self.gdiv(t))

    def cosets(self, s, t):
        out = RL.double_cosets(self.adj, s, t)
        out.sort(key=lambda c: (c["delta"], c["d"]))
        return out

    def G(self, T):
        key = ("G", T)
        if key in self.cache:
            return self.cache[key]
        x = self.st[T]
        row = self.idem[T]
        assert RL.parse_state(row["x"]) == x
        gx = self.gdiv(x)
        terms = [(1, gx)]
        lamchk = []
        for Ws, m in sorted(row["summands"].items(), key=lambda a: int(a[0])):
            W = int(Ws)
            assert m == 1
            t = self.st[W]
            lam = QQ(Fraction(row["info"][Ws]["lam"]))
            if self.whole[W]:
                c0 = [c for c in self.cosets(x, t) if c["delta"] <= 0]
                assert len(c0) == 1 and c0[0]["delta"] == 0
                d = c0[0]["d"]
                a = self.pp(x, t, d)
                dinv = [None] * len(d)
                for p, q in enumerate(d):
                    dinv[q] = p
                b = self.pp(t, x, dinv)
                gW = self.gdiv(t)
            else:
                ca = [c for c in self.cosets(x, t) if c["delta"] <= 0]
                cb = [c for c in self.cosets(t, x) if c["delta"] <= 0]
                GW = self.G(W)
                a = self.O.mul(self.pp(x, t, ca[row["info"][Ws]["a_coset"]]["d"]), GW)
                b = self.O.mul(GW, self.pp(t, x, cb[row["info"][Ws]["b_coset"]]["d"]))
                gW = GW
            ba = self.O.mul(b, a)
            lamchk.append(ba == self.O.lin((lam, gW)))
            terms.append((-1 / lam, self.O.mul(a, b)))
        G = self.O.lin(*terms)
        G2 = self.O.mul(G, G)
        self.stat["(G) complement idempotent: G^2 = G: %s" % (G2 == G)] += 1
        self.stat["(G) G != 0 and G != g_x: %s" % (bool(G) and G != gx)] += 1
        self.stat["(G) b_W a_W = lambda_W g_W exactly at every summand: %s" % all(lamchk)] += 1
        self.stat["(G) g_x G = G = G g_x: %s" % (self.O.mul(gx, G) == G and self.O.mul(G, gx) == G)] += 1
        self.cache[key] = G
        return G

    def Z(self, T, U):
        key = ("Z", T, U)
        if key in self.cache:
            return self.cache[key]
        d = self.arr[(T, U)]
        z = self.pp(self.st[T], self.st[U], d)
        if not self.whole[T]:
            z = self.O.mul(self.G(T), z)
        if not self.whole[U]:
            z = self.O.mul(z, self.G(U))
        degs = self.O.degrees(z)
        want = 1 + RL.Nruns(self.st[T]) - RL.Nruns(self.st[U])
        self.stat["(1) arrow non-zero and homogeneous of degree 1 + N_xT - N_xU: %s" % (bool(z) and degs == {want})] += 1
        cos = [c for c in RL.double_cosets(self.adj, self.st[T], self.st[U]) if c["d"] == list(d)]
        self.stat["(1) the arrow's d is a run-minimal coset representative with delta = 1: %s" % (
            len(cos) == 1 and cos[0]["delta"] == 1)] += 1
        if len([k for k in self.cache if k[0] == "Z"]) > 600:
            for k in [k for k in self.cache if k[0] == "Z"]:
                del self.cache[k]
        self.cache[key] = z
        return z


def main():
    a = sys.argv[1:]
    sfile = a[0]
    part, nparts = (int(x) for x in a[a.index("--part") + 1:a.index("--part") + 3])
    budget = float(a[a.index("--budget") + 1]) if "--budget" in a else 1e9
    smp = jload(sfile)
    blocks = smp["blocks"][part::nparts]
    tl = jload(os.path.join(HERE, "26_data", "terms_A6_w3.json"))
    ty = tl["types"]
    whole = [bool(t["member"]) for t in ty]
    st = [RL.parse_state(t["member"] or t["combination"][0][0]) for t in ty]
    arr = {}
    D39 = os.path.join(HERE, "39_data")
    for f in sorted(os.listdir(D39)):
        if f.startswith("arrows_A6_w3_p"):
            for k, v in jload(os.path.join(D39, f)).items():
                arr[tuple(int(x) for x in k.split(","))] = list(v[0])
    idem = {r["T"]: r for r in jload(os.path.join(D39, "idem_A6_w3.json.gz"))["rows"]}
    adj = RL.edges(("A", 6))
    O = One(["A", 6], RL.state_text(st[tl["cover_type"]]))
    B = Build(O, st, whole, arr, idem, adj)
    log("sample %s (seed %s), part %d of %d: %d blocks; budget %.0f s; %d arrows, %d complement rows" % (
        sfile, smp["seed"], part, nparts, len(blocks), budget, len(arr), len(idem)))
    stat = B.stat
    ctl_done = False
    nb = 0
    for blk in blocks:
        if time.time() - T00 > budget:
            log("time budget reached: stopping after %d of %d blocks" % (nb, len(blocks)))
            break
        T, V = (int(x) for x in blk["key"].split(","))
        Us = blk["mids"]
        prods = {}
        for U in Us:
            prods[U] = O.mul(B.Z(T, U), B.Z(U, V))
        stat["products"] += len(Us)
        sk = blk["stratum"]
        ok_all = True
        for row in blk["rel"]:
            tot = O.lin(*[(QQ(Fraction(c)), prods[U]) for U, c in row])
            ok = not tot
            ok_all &= ok
            stat["(R) relation holds exactly: %s" % ok] += 1
            if not ctl_done and len(row) >= 2:
                row2 = [(U, (-Fraction(c) if j == 1 else Fraction(c))) for j, (U, c) in enumerate(row)]
                tot2 = O.lin(*[(QQ(c), prods[U]) for U, c in row2])
                stat["CONTROL (one relation coefficient negated) detected: %s" % bool(tot2)] += 1
                ctl_done = True
        stat["(R) blocks with all relations exact [%s]: %s" % (sk, ok_all)] += 1
        keys = sorted(set(k for U in Us for k in prods[U]), key=str)
        if keys:
            M = matrix(QQ, [[prods[U].get(k, 0) for k in keys] for U in Us])
            rk = M.rank()
        else:
            rk = 0
        stat["(rk) rank of the products = #paths - dim R: %s" % (rk == len(Us) - len(blk["rel"]))] += 1
        okd = True
        for v in blk["d2"]:
            tot = O.lin(*[(QQ(Fraction(c)), prods[int(U)]) for U, c in v])
            okd &= not tot
            stat["(d2) d^2 component = 0 exactly (klrw): %s" % (not tot)] += 1
        stat["(d2) blocks with every d^2 vector zero [%s]: %s" % (sk, okd)] += 1
        stat["(d2) (source, target) components covered at these blocks"] += blk["ncomp"]
        nb += 1
        if not ok_all or not okd:
            log("   FAILURE at block %s (%s)" % (blk["key"], sk))
        if nb % 10 == 0:
            log("  %d / %d blocks; klrw basis products %d; %s" % (nb, len(blocks), O.nprod,
                                                                {k: v for k, v in stat.items() if v}))
    log("RESULT R39_klrw part %d of %d: %d blocks done" % (part, nparts, nb))
    for k, v in sorted(stat.items()):
        log("   %8d  %s" % (v, k))


if __name__ == "__main__":
    main()
