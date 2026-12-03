"""
36 -- verification with the ground truth klrw (exact over Q; parameters set to 1 after the product), on random samples.
klrw is reached through R26b's Laurent wrapper R26b_d2.Lau (imported read-only; klrw products of parameter-free basis
terms, parameter monomials as exponents).

  (i)   arrows: Phi_TU = g_T * psi_{i_1} * ... * psi_{j_1} * ... * g_U built one generator at a time in klrw (as R32 did);
        its klrw basis expansion, read back through 36's evaluation representation, equals 36's operator of Phi_TU;
  (ii)  brute-force spot check of the relations used: for random blocks (T, V), all 2-path products Phi_TU Phi_UV by klrw;
        every relation of R(Phi) (36_data/rel_CASE) holds exactly; rank of the products = #paths - dim R (exact over Q);
  (iii) d^2 = 0 exactly at random source summands of the complex (36_data/kosz_CASE[_TAG]);
  (iv)  negative control: the first sampled relation with a coefficient sign flipped must fail.

    sage -python 36_klrw.py CASE NARROWS NBLOCKS NSOURCES [--seed S] [--tag TAG]
"""
import os
import sys
import time
import random
from fractions import Fraction
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib  # noqa: E402
X = importlib.import_module("36_lib")
GA = importlib.import_module("36_gauge")
from R26b_d2 import Lau  # noqa: E402
from sage.all import QQ, matrix  # noqa: E402
log = X.log


def json_state(st):
    return " ".join(("W%d" % nd.node) if nd.is_framing() else ("V%d" % nd.node) for nd in st)


class K:
    def __init__(self, case, ty):
        self.case = case
        self.st = [X.parse_state(s) for s in ty["states"]]
        self.gj = ty["g_json"]
        self.L = Lau(list(X.CASES[case]), X.state_text(self.st[ty["cover"]]))
        self.g = {}
        self.phi = {}
        self.RL = X.r32()
        self.rep = self.RL.Rep(case, len(self.st[0]), keep=False)
        self.adj = X.edges(X.CASES[case])

    def G(self, T):
        if T not in self.g:
            self.g[T] = self.L.parse(self.gj[T])
        return self.g[T]

    def letters(self, s, word, x):
        for i in word:
            t = list(s)
            t[i - 1], t[i] = t[i], t[i - 1]
            t = tuple(t)
            x = self.L.mul(x, self.L.parse([{"right_state": X.state_text(t), "word": [i], "dots": {}, "coeff": "1",
                                              "laurent": {}}]))
            s = t
        return x, s

    def Phi(self, T, U):
        if (T, U) not in self.phi:
            pd = X.PhiData(self.RL, self.rep, self.adj, self.st[T], self.st[U])
            x, s1 = self.letters(self.st[T], pd.wd, self.G(T))
            x, s2 = self.letters(s1, pd.ww, x)
            x = self.L.mul(x, self.G(U))
            self.phi[(T, U)] = x
            if len(self.phi) > 3000:
                self.phi.clear()
        return self.phi[(T, U)]

    def at_one(self, x):
        out = defaultdict(lambda: QQ(0))
        for k, P in x.items():
            for p, c in P.items():
                out[k] += c
        return {k: c for k, c in out.items() if c}

    def to_json(self, x):
        out = []
        for (b, de), P in x.items():
            for pe, c in P.items():
                out.append(dict(right_state=json_state(b.right_state()), word=list(b.word()),
                                dots={nm: int(e) for nm, e in zip(self.L.DN, de) if e}, coeff=str(c),
                                laurent={nm: int(e) for nm, e in zip(self.L.PN, pe) if e}))
        return out

    def clear(self):
        self.L.pc.clear()
        self.L.clear_klrw()


def main():
    case = sys.argv[1]
    na, nb, ns = (int(x) for x in sys.argv[2:5])
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 36
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
    t0 = time.time()
    rnd = random.Random(seed)
    ty = X.jload(os.path.join(X.DATA, "types_%s.json.gz" % case))
    cart = X.jload(os.path.join(X.DATA, "cartan_%s.json.gz" % case))
    relf = X.jload(os.path.join(X.DATA, "rel_%s.json.gz" % case))
    kz = X.jload(os.path.join(X.DATA, "kosz_%s%s.json.gz" % (case, ("_" + tag) if tag else "")))
    arrows = sorted(tuple(a) for a in cart["arrows"])
    Kx = K(case, ty)
    E = X.EvalRep(case, X.parse_state(ty["states"][0]))
    A = GA.Arrows(case, ty, E)
    # (i)
    st = Counter()
    for (T, U) in rnd.sample(arrows, min(na, len(arrows))):
        x = Kx.Phi(T, U)
        js = Kx.to_json(x)
        op = E.from_json(Kx.st[T], js)
        st["klrw Phi = 36's operator" if not ((op - A.Phi(T, U)) % E._mq).any() else "klrw Phi != 36's operator"] += 1
        st["klrw Phi != 0" if x else "klrw Phi = 0"] += 1
    log("(i) arrows: %s [%.0fs]" % (dict(st), time.time() - t0))
    Kx.clear()
    # (ii)
    mids = {tuple(int(v) for v in k.split(",")): v for k, v in relf["mids"].items()}
    rel = {tuple(int(v) for v in k.split(",")): v for k, v in relf["rel"].items()}
    blocks = [k for k, v in mids.items() if len(v) >= 2]
    st2 = Counter()
    ctl = None
    for (T, V) in rnd.sample(blocks, min(nb, len(blocks))):
        Us = mids[(T, V)]
        prods = {U: Kx.at_one(Kx.L.mul(Kx.Phi(T, U), Kx.Phi(U, V))) for U in Us}
        keys = sorted(set(k for p in prods.values() for k in p), key=str)
        ki = {k: i for i, k in enumerate(keys)}
        M = matrix(QQ, len(Us), len(keys), {(i, ki[k]): c for i, U in enumerate(Us) for k, c in prods[U].items()})
        rows = rel[(T, V)]
        for row in rows:
            acc = defaultdict(lambda: QQ(0))
            for U, c in row:
                for k, v in prods[U].items():
                    acc[k] += QQ(Fraction(c)) * v
            st2["relation holds (klrw, exact)" if not any(acc.values()) else "relation FAILS (klrw)"] += 1
            if ctl is None and len(row) >= 2:
                ctl = (row, prods)
        rk = M.rank()
        st2["rank of products = #paths - dim R" if rk == len(Us) - len(rows) else "rank MISMATCH"] += 1
        st2["blocks (T,T)" if T == V else "blocks (T,V), T != V"] += 1
        Kx.clear()
    if ctl:
        row, prods = ctl
        acc = defaultdict(lambda: QQ(0))
        for n_, (U, c) in enumerate(row):
            for k, v in prods[U].items():
                acc[k] += QQ(Fraction(c)) * (-1 if n_ == 0 else 1) * v
        st2["control (one sign flipped) detected" if any(acc.values()) else "control NOT detected"] += 1
    log("(ii) relations of R(Phi), brute-force klrw spot check on %d blocks: %s [%.0fs]" % (
        min(nb, len(blocks)), dict(st2), time.time() - t0))
    # (iii)
    summ = kz["summands"]
    outs = defaultdict(list)
    for (s, t, c, T0, T1) in kz["components"]:
        outs[s].append((t, Fraction(c), T0, T1))
    cand = [x for x in range(len(summ)) if summ[x][1] >= 2 and outs.get(x)]
    st3 = Counter()
    for x in rnd.sample(cand, min(ns, len(cand))):
        acc = defaultdict(lambda: defaultdict(lambda: QQ(0)))
        for (y, c1, T0, T1) in outs[x]:
            for (z, c2, _, T2) in outs[y]:
                p = Kx.at_one(Kx.L.mul(Kx.Phi(T0, T1), Kx.Phi(T1, T2)))
                for k, v in p.items():
                    acc[z][k] += QQ(c1 * c2) * v
        nz = sum(1 for z, a in acc.items() if any(a.values()))
        st3["d^2 = 0 at the source (klrw, exact)" if nz == 0 else "d^2 != 0 (klrw)"] += 1
        Kx.clear()
    log("(iii) d^2 at %d random sources (h >= 2): %s [%.0fs, %.2f GB]" % (min(ns, len(cand)), dict(st3), time.time() - t0,
                                                                         X.rss_gb()))
    ok = (st.get("klrw Phi != 36's operator", 0) == 0 and st2.get("relation FAILS (klrw)", 0) == 0 and
          st2.get("rank MISMATCH", 0) == 0 and st3.get("d^2 != 0 (klrw)", 0) == 0)
    log("RESULT %s: klrw sample checks all passed: %s" % (case, ok))


if __name__ == "__main__":
    main()
