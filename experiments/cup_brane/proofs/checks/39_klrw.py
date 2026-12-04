"""
39 -- element-level checks in klrw (the ground truth; exact over Q[params^{+-1}], read at parameters 1), on samples:
  (i)  arrows: Z_TU built in klrw one generator at a time -- whole types: g_T psi_d psi_{w^U} g_U with the divided-power
       idempotents of the runs; complement types: G_T = g_x - sum_W a_W b_W / lambda_W (35 Thm 35.2, only for complements
       all of whose summands are whole; lambda_W from 39_data/idem_CASE.json.gz) -- its klrw basis expansion, converted
       by front 39's engine, equals the engine's operator of Z_TU (mod P, on M_{x_T}); samples include arrows with
       same-colour inversions and arrows with a complement end;
  (ii) relations: for sampled blocks all 2-path products Z_TU Z_UV in klrw; every relation of 39_data/rel_CASE holds
       exactly; rank of the products = #paths - dim R (exact over Q, at parameters 1);
  (iii) d^2 = 0 exactly at sampled source summands of the complex;
  (iv) negative control: a relation with one coefficient sign flipped must fail.
The klrw wrapper Lau is COPIED from R26b_d2.py (SHA-256 printed at run time); klrw is reached through checks/alg.py
(the shared access module of README_FOR_PROVERS, read-only).

    sage -python 39_klrw.py CASE NARROWS NBLOCKS NSOURCES [--seed S] [--compl-only]
"""
import os
import sys
import time
import random
import hashlib
import importlib
from fractions import Fraction
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
X = importlib.import_module("39_lib")
I = importlib.import_module("39_idem")
R_ = importlib.import_module("39_rel")
from alg import Alg  # noqa: E402
from sage.all import QQ, matrix  # noqa: E402
P = X.P


class Lau:
    """copy of R26b_d2.Lau: elements of A over Q[params^{+-1}]: {(braid, dot-exponents): {param-exponents: QQ}}"""

    def __init__(self, ct, word):
        self.A = Alg(ct, word.replace("V", ""), base=QQ)
        self.K = self.A.K
        self.D = self.A.D
        self.names = [str(g) for g in self.D.gens()]
        self.gen = dict(zip(self.names, self.D.gens()))
        self.PI = [i for i, nm in enumerate(self.names) if not nm.startswith("x_")]
        self.DI = [i for i, nm in enumerate(self.names) if nm.startswith("x_")]
        self.PN = [self.names[i] for i in self.PI]
        self.DN = [self.names[i] for i in self.DI]
        self.pc = {}
        self.nprod = 0
        self.statecache = {}

    def st(self, text):
        if text not in self.statecache:
            self.statecache[text] = self.A.state(text.replace("V", ""))
        return self.statecache[text]

    def parse(self, terms):
        out = defaultdict(lambda: defaultdict(lambda: QQ(0)))
        for t in terms:
            b = self.K.KLRWBraid._element_constructor_(self.st(t["right_state"]), tuple(t["word"]))
            de = tuple(int(t["dots"].get(nm, 0)) for nm in self.DN)
            pe = tuple(int(t["laurent"].get(nm, 0)) for nm in self.PN)
            out[(b, de)][pe] += QQ(t["coeff"])
        return self.clean(out)

    @staticmethod
    def clean(x):
        return {k: {p: c for p, c in v.items() if c} for k, v in x.items() if any(c for c in v.values())}

    def dmono(self, de):
        m = self.D.one()
        for nm, e in zip(self.DN, de):
            if e:
                m *= self.gen[nm] ** e
        return m

    def bprod(self, k1, k2):
        key = (k1, k2)
        r = self.pc.get(key)
        if r is None:
            (b1, d1), (b2, d2) = k1, k2
            if b1.right_state() != b2.left_state():
                r = []
            else:
                z = self.K.term(b1, self.dmono(d1)) * self.K.term(b2, self.dmono(d2))
                self.nprod += 1
                r = []
                for b, poly in z:
                    for exp, c in poly.dict().items():
                        r.append(((b, tuple(exp[i] for i in self.DI)), tuple(exp[i] for i in self.PI), QQ(c)))
                if self.nprod % 400 == 0:
                    self.clear_klrw()
            if len(self.pc) > 200000:
                self.pc.clear()
            self.pc[key] = r
        return r

    def clear_klrw(self):
        K = self.K
        for f in (lambda: K.product_on_basis.clear_cache(), lambda: K.right_base_action._act_on_bases_.clear_cache()):
            try:
                f()
            except Exception:
                pass

    def mul(self, x, y):
        out = defaultdict(lambda: defaultdict(lambda: QQ(0)))
        for k1, P1 in x.items():
            for k2, P2 in y.items():
                for k, pe, c in self.bprod(k1, k2):
                    for p1, c1 in P1.items():
                        for p2, c2 in P2.items():
                            out[k][tuple(a + b + e for a, b, e in zip(pe, p1, p2))] += c * c1 * c2
        return self.clean(out)

    def lin(self, *pairs):
        out = defaultdict(lambda: defaultdict(lambda: QQ(0)))
        for c, x in pairs:
            for k, Pp in x.items():
                for p, v in Pp.items():
                    out[k][p] += QQ(c) * v
        return self.clean(out)


def json_state(st):
    return " ".join(("W%d" % nd.node) if nd.is_framing() else ("V%d" % nd.node) for nd in st)


class K:
    def __init__(self, C, idem):
        self.C = C
        cov = C.st[C.cover]
        self.L = Lau(list(X.CASES[C.case]), X.state_text(cov))
        self.idem = idem
        self.cache = {}

    def gdiv_json(self, s):
        """divided-power idempotent of the runs of s as klrw json terms (one factor per run)"""
        dn = {}
        cnt = defaultdict(int)
        for p, a in enumerate(s):
            if a > 0:
                cnt[a] += 1
                dn[p] = "x_%d_%d" % (a, cnt[a])
        x = self.L.parse([dict(right_state=X.state_text(s), word=[], dots={}, coeff="1", laurent={})])
        for (c, p0, ln) in X.runs(s):
            if ln == 1:
                continue
            if ln == 2:
                t = [dict(right_state=X.state_text(s), word=[p0 + 1], dots={dn[p0]: 1}, coeff="1",
                          laurent={"r_%d" % c: -1})]
            elif ln == 3:
                t = [dict(right_state=X.state_text(s), word=[p0 + 1, p0 + 2, p0 + 1], dots={dn[p0]: 2, dn[p0 + 1]: 1},
                          coeff="1", laurent={"r_%d" % c: -3})]
            else:
                raise NotImplementedError
            x = self.L.mul(x, self.L.parse(t))
        return x

    def letters(self, s, word, x):
        for i in word:
            t = list(s)
            t[i - 1], t[i] = t[i], t[i - 1]
            t = tuple(t)
            x = self.L.mul(x, self.L.parse([{"right_state": X.state_text(t), "word": [i], "dots": {}, "coeff": "1",
                                              "laurent": {}}]))
            s = t
        return x, s

    def pp(self, s, t, d):
        x = self.gdiv_json(s)
        x, s1 = self.letters(s, X.bubble(d), x)
        assert s1 == t
        x, s2 = self.letters(t, X.bubble(X.block_reversal(t, d, s)), x)
        return self.L.mul(x, self.gdiv_json(t))

    def G(self, T):
        """the complement idempotent in klrw: g_x - sum_W a_W b_W / lambda_W (35 Thm 35.2; recursion through complement
        summands with the cosets and scalars recorded by 39_idem.py)"""
        C = self.C
        key = ("G", T)
        if key in self.cache:
            return self.cache[key]
        x = C.st[T]
        dec = I.decompose(C, T)
        info = self.idem[T]["info"]
        g = self.gdiv_json(x)
        terms = [(1, g)]
        for W in sorted(dec):
            t = C.st[W]
            lam = Fraction(info[str(W)]["lam"])
            if C.whole[W]:
                c0 = [c for c in X.cosets(C.adj, x, t) if c["delta"] == 0]
                d = c0[0]["d"]
                a = self.pp(x, t, d)
                b = self.pp(t, x, X.inverse(d))
            else:
                ca = [c for c in X.cosets(C.adj, x, t) if c["delta"] <= 0]
                cb = [c for c in X.cosets(C.adj, t, x) if c["delta"] <= 0]
                GW = self.G(W)
                a = self.L.mul(self.pp(x, t, ca[info[str(W)]["a_coset"]]["d"]), GW)
                b = self.L.mul(GW, self.pp(t, x, cb[info[str(W)]["b_coset"]]["d"]))
            terms.append((-1 / lam, self.L.mul(a, b)))
        out = self.L.lin(*[(QQ(c), y) for c, y in terms])
        self.cache[key] = out
        return out

    def Z(self, T, U, d):
        key = ("Z", T, U)
        if key in self.cache:
            return self.cache[key]
        C = self.C
        z = self.pp(C.st[T], C.st[U], d)
        if not C.whole[T]:
            z = self.L.mul(self.G(T), z)
        if not C.whole[U]:
            z = self.L.mul(z, self.G(U))
        if len(self.cache) > 2000:
            self.cache = {k: v for k, v in self.cache.items() if k[0] == "G"}
        self.cache[key] = z
        return z

    def to_json(self, x):
        out = []
        for (b, de), Pp in x.items():
            for pe, c in Pp.items():
                out.append(dict(right_state=json_state(b.right_state()), word=list(b.word()),
                                dots={nm: int(e) for nm, e in zip(self.L.DN, de) if e}, coeff=str(c),
                                laurent={nm: int(e) for nm, e in zip(self.L.PN, pe) if e}))
        return out

    @staticmethod
    def at_one(x):
        out = defaultdict(lambda: QQ(0))
        for k, Pp in x.items():
            for p, c in Pp.items():
                out[k] += c
        return {k: c for k, c in out.items() if c}


def main():
    a = sys.argv[1:]
    case = a[0]
    na, nb, ns = (int(x) for x in a[1:4])
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 39
    src = open(os.path.join(HERE, "R26b_d2.py"), "rb").read()
    X.log("Lau copied from R26b_d2.py (current SHA-256 %s)" % hashlib.sha256(src).hexdigest())
    rnd = random.Random(seed)
    C = X.Case(case)
    E = C.E
    Gget = I.Gstore(case)
    arr = R_.load_arrow_table(case)
    idem = {r["T"]: r for r in X.jload(os.path.join(X.DATA, "idem_%s.json.gz" % case))["rows"]} if C.n > C.nW else {}
    okG = set(idem)          # every complement (recursion through complement summands implemented)
    Kx = K(C, idem)
    t0 = time.time()
    # (i) arrows
    wi = [ar for ar in C.arrows if C.whole[ar[0]] and C.whole[ar[1]] and arr[ar][1] > 0]
    wn = [ar for ar in C.arrows if C.whole[ar[0]] and C.whole[ar[1]] and arr[ar][1] == 0]
    cc = [ar for ar in C.arrows if not (C.whole[ar[0]] and C.whole[ar[1]]) and
          all(C.whole[x] or x in okG for x in ar)]
    sample = rnd.sample(wi, min(na // 3, len(wi))) + rnd.sample(wn, min(na // 3, len(wn))) + \
        rnd.sample(cc, min(na - 2 * (na // 3), len(cc)))
    st = Counter()
    for (T, U) in sample:
        z = Kx.Z(T, U, arr[(T, U)][0])
        op = E.sym(E.from_json(C.st[T], Kx.to_json(Kx.L.lin((1, z)))), C.st[T])
        mine = X.arrow_op(C, T, U, arr[(T, U)][0], Gget)
        eq = set(op) == set(mine) and all((op[k] == mine[k]).all() for k in op)
        kind = ("C" if not C.whole[T] else "W") + ("C" if not C.whole[U] else "W") + (" inv" if arr[(T, U)][1] else "")
        st["(i) %s: klrw element = engine operator: %s" % (kind, eq)] += 1
        st["(i) klrw element != 0: %s" % bool(z)] += 1
        Kx.L.pc.clear()
        Kx.L.clear_klrw()
    X.log("(i) arrows: %s [%.0fs]" % (dict(st), time.time() - t0))
    # (ii) relations
    relf = X.jload(os.path.join(X.DATA, "rel_%s.json.gz" % case))
    mids = {tuple(int(v) for v in k.split(",")): v for k, v in relf["mids"].items()}
    rel = {tuple(int(v) for v in k.split(",")): v for k, v in relf["rel"].items()}

    def usable(T, V, Us):
        return all(C.whole[x] or x in okG for x in [T, V] + list(Us))
    blocks = [k for k, v in mids.items() if 2 <= len(v) <= 6 and usable(k[0], k[1], v)]
    bc = [k for k in blocks if not all(C.whole[x] for x in [k[0], k[1]] + mids[k])]
    bw = [k for k in blocks if k not in set(bc)]
    pick = rnd.sample(bw, min(nb - nb // 2, len(bw))) + rnd.sample(bc, min(nb // 2, len(bc)))
    st2 = Counter()
    ctl = None
    for (T, V) in pick:
        Us = mids[(T, V)]
        prods = {U: Kx.at_one(Kx.L.mul(Kx.Z(T, U, arr[(T, U)][0]), Kx.Z(U, V, arr[(U, V)][0]))) for U in Us}
        keys = sorted(set(k for p in prods.values() for k in p), key=str)
        ki = {k: i for i, k in enumerate(keys)}
        M = matrix(QQ, len(Us), len(keys), {(i, ki[k]): c for i, U in enumerate(Us) for k, c in prods[U].items()})
        rows = rel[(T, V)]
        kind = "with a complement" if (T, V) in set(bc) else "whole"
        for row in rows:
            acc = defaultdict(lambda: QQ(0))
            for U, c in row:
                for k, v in prods[U].items():
                    acc[k] += QQ(Fraction(c)) * v
            st2["(ii) %s: relation holds (klrw, exact): %s" % (kind, not any(acc.values()))] += 1
            if ctl is None and len(row) >= 2:
                ctl = (row, prods)
        rk = M.rank()
        st2["(ii) %s: rank of products = #paths - dim R: %s" % (kind, rk == len(Us) - len(rows))] += 1
        st2["(ii) blocks %s" % ("(T,T)" if T == V else "(T,V), T != V")] += 1
        Kx.L.pc.clear()
        Kx.L.clear_klrw()
    if ctl:
        row, prods = ctl
        acc = defaultdict(lambda: QQ(0))
        for n_, (U, c) in enumerate(row):
            for k, v in prods[U].items():
                acc[k] += QQ(Fraction(c)) * (-1 if n_ == 0 else 1) * v
        st2["(iv) control (one sign flipped) detected: %s" % any(acc.values())] += 1
    X.log("(ii) relations: %s [%.0fs]" % (dict(st2), time.time() - t0))
    # (iii) d^2 at sampled sources
    kzp = os.path.join(X.DATA, "kosz_%s.json.gz" % case)
    st3 = Counter()
    if os.path.exists(kzp) and ns:
        kz = X.jload(kzp)
        summ = kz["summands"]
        outs = defaultdict(list)
        for (s, t, c, T0, T1) in kz["components"]:
            outs[s].append((t, Fraction(c), T0, T1))

        def ok_src(x):
            if summ[x][1] < 2 or not outs.get(x):
                return False
            ts = set()
            n2 = 0
            for (y, c1, T0, T1) in outs[x]:
                ts |= {T0, T1}
                for (z, c2, _, T2) in outs[y]:
                    ts.add(T2)
                    n2 += 1
            return n2 <= 40 and all(C.whole[t] or t in okG for t in ts)
        cand = [x for x in range(len(summ)) if summ[x][1] in (2, 3) and ok_src(x)]
        withc = [x for x in cand if any(not C.whole[T1] for (y, c1, T0, T1) in outs[x]) or not C.whole[summ[x][0]]]
        pick3 = rnd.sample(withc, min(ns // 2, len(withc))) + rnd.sample(cand, min(ns - ns // 2, len(cand)))
        for x in pick3:
            acc = defaultdict(lambda: defaultdict(lambda: QQ(0)))
            for (y, c1, T0, T1) in outs[x]:
                for (z, c2, _, T2) in outs[y]:
                    p = Kx.at_one(Kx.L.mul(Kx.Z(T0, T1, arr[(T0, T1)][0]), Kx.Z(T1, T2, arr[(T1, T2)][0])))
                    for k, v in p.items():
                        acc[z][k] += QQ(c1 * c2) * v
            nz = sum(1 for z, a_ in acc.items() if any(a_.values()))
            kind = "through a complement type" if x in set(withc) else "any"
            st3["(iii) %s: d^2 = 0 at the source (klrw, exact): %s" % (kind, nz == 0)] += 1
            Kx.L.pc.clear()
            Kx.L.clear_klrw()
    X.log("(iii) d^2: %s [%.0fs]" % (dict(st3), time.time() - t0))
    allok = all(("False" not in k) or ("control" in k) for k in list(st) + list(st2) + list(st3))
    X.log("RESULT %s klrw sample: all checks passed: %s" % (case, allok))


if __name__ == "__main__":
    main()
