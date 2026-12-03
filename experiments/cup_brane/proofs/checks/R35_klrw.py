"""
R35 -- ELEMENT-LEVEL check through the klrw package (ground truth for products; klrw read-only through alg.py): for a
sample of complement types U whose source summands are all whole, the Theorem 35.2 element
        g_U = g_x - sum_V a_V b_V / lambda_V,   a_V = g_x psi_d psi_{w^t} g_t,  b_V = g_t psi_{d^-1} psi_{w^x} g_x
is built as a klrw element over Q[params^{+-1}] (all parameters kept; reduced words: right insertion; lambda_V from the
referee's polynomial representation R35_lib, a signed Laurent monomial) and compared TERM BY TERM with the stored klrw
element g_json (26).  Laurent monomials are carried as exponent vectors and cleared by a common monomial before the
comparison.  Controls: lambda of one summand negated; one summand omitted (both must give a non-zero difference).

    sage -python R35_klrw.py CASE N [--seed S] [--maxS K]
"""
import os
import sys
import time
import random
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import R35_lib as L  # noqa: E402
from alg import Alg  # noqa: E402
from sage.all import QQ  # noqa: E402

T0 = time.time()


def log(*a):
    import resource
    print("[%7.1fs]" % (time.time() - T0), *a,
          "{%.2f GB}" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30), flush=True)


class LE:
    """(klrw element with polynomial coefficients) * (Laurent monomial in the parameters, exponent dict)"""

    def __init__(self, el, ex=None):
        self.el, self.ex = el, dict(ex or {})

    def __mul__(self, o):
        ex = defaultdict(int, self.ex)
        for k, v in o.ex.items():
            ex[k] += v
        return LE(self.el * o.el, ex)

    def scale(self, c):
        return LE(c * self.el, self.ex)


class KB:
    def __init__(self, ct, x):
        self.A = Alg([ct[0], ct[1]], L.fmt(x), base=QQ)
        self.par = {}
        for g in self.A.D.gens():
            nm = str(g)
            if not nm.startswith("x_"):
                self.par[nm] = g

    def mono(self, ex):
        m = self.A.D.one()
        for k, v in ex.items():
            assert v >= 0
            m *= self.par[k] ** v
        return m

    def combine(self, terms):
        """sum of (sign, LE) -> (klrw element, common exponent dict emin): sum = element * params^emin"""
        keys = set(k for _, t in terms for k in t.ex)
        emin = {k: min(t.ex.get(k, 0) for _, t in terms) for k in keys}
        tot = None
        for sg, t in terms:
            sh = {k: t.ex.get(k, 0) - emin[k] for k in keys}
            z = sg * (self.mono(sh) * t.el)
            tot = z if tot is None else tot + z
        return tot, emin

    def word(self, s, w):
        return LE(self.A.word(L.fmt(s), tuple(w)) if w else self.A.e(L.fmt(s)))

    def gidem(self, s):
        """stored run idempotent: prod over runs of r^-1 x_i psi_i (length 2), r^-3 x_i^2 x_{i+1} psi_i psi_{i+1} psi_i"""
        st = L.fmt(s)
        z = LE(self.A.e(st))
        for (c, p0, ln) in L.runs(s):
            if ln == 1:
                continue
            if ln == 2:
                f = LE(self.A.dot(st, p0 + 1) * self.A.word(st, (p0 + 1,)), {"r_%d" % c: -1})
            elif ln == 3:
                f = LE(self.A.dot(st, p0 + 1) ** 2 * self.A.dot(st, p0 + 2) * self.A.word(st, (p0 + 1, p0 + 2, p0 + 1)),
                       {"r_%d" % c: -3})
            else:
                raise NotImplementedError
            z = z * f
        return z

    def pushpull(self, s, t, d):
        wd = L.word_right_insertion(d)
        wt = L.word_right_insertion(L.block_rev(t, d, s))
        return self.gidem(s) * self.word(s, wd) * self.word(t, wt) * self.gidem(t)

    def stored(self, s, terms):
        st = L.fmt(s)
        dp = {}
        cnt = defaultdict(int)
        for p, a in enumerate(s):
            if a > 0:
                cnt[a] += 1
                dp["x_%d_%d" % (a, cnt[a])] = p
        out = []
        for tm in terms:
            el = self.A.word(st, tuple(tm["word"])) if tm["word"] else self.A.e(st)
            m = self.A.D.one()
            for nm, e in tm["dots"].items():
                m *= self.A.D.gen(self.A.D.variable_names().index(nm)) ** int(e)
            el = QQ(tm["coeff"]) * (m * el)
            out.append((1, LE(el, {k: int(v) for k, v in tm.get("laurent", {}).items()})))
        return out


def lam_monomial(P, lam):
    """signed monomial lam (polynomial in the parameters) -> (sign, exponent dict)"""
    c = lam.constant_coefficient() if lam.degree() == 0 else None
    assert lam.degree() == 0
    c = lam.constant_coefficient()       # c in QQ[params]
    mons = c.monomials()
    assert len(mons) == 1, c
    coef = c.monomial_coefficient(mons[0])
    assert abs(coef) == 1, c
    ex = {}
    for nm, e in zip(c.parent().variable_names(), mons[0].exponents()[0]):
        if e:
            ex[nm] = int(e)
    return int(coef), ex


def main():
    a = sys.argv[1:]
    case, N = a[0], int(a[1])
    rnd = random.Random(int(a[a.index("--seed") + 1]) if "--seed" in a else 353)
    maxS = int(a[a.index("--maxS") + 1]) if "--maxS" in a else 3
    C = L.Case(case)
    P = L.Poly(C.ct, C.L, keep=True)
    dec = {r["U"]: r for r in L.jload(os.path.join(L.CK, "35_data", "decomp_%s.json" % case))["rows"]}
    cand = [U for U in range(C.nW, C.nT)
            if all(C.whole[e["V"]] for e in dec[U]["source_summands"]) and len(dec[U]["source_summands"]) <= maxS]
    sel = sorted(rnd.sample(cand, min(N, len(cand))))
    log("%s: %d complement types with only whole source summands and |S| <= %d; testing %s" % (case, len(cand), maxS, sel))
    nok = 0
    for U in sel:
        x = C.state[U]
        K = KB(C.ct, x)
        S = [e["V"] for e in dec[U]["source_summands"]]
        parts = []
        for V in S:
            t = C.state[V]
            D0 = [c for c in L.double_cosets(C.adj, x, t) if c["delta"] == 0]
            assert len(D0) == 1
            d = D0[0]["d"]
            # lambda from the referee's polynomial representation
            ap = P.pushpull(x, t, d)
            bp = P.pushpull(t, x, L.inverse(d))
            sg, ex = lam_monomial(P, ap(bp(P.R(1))))
            aV = K.pushpull(x, t, d)
            bV = K.pushpull(t, x, L.inverse(d))
            eps = aV * bV
            eps = LE(eps.el, {k: eps.ex.get(k, 0) - ex.get(k, 0) for k in set(eps.ex) | set(ex)})
            parts.append((sg, eps, V, ex))
        gx = K.gidem(x)
        stored = K.stored(x, C.P0["g_json"][U])

        def diff(parts_used, sign_flip=None):
            terms = [(1, gx)]
            for j, (sg, eps, V, ex) in enumerate(parts_used):
                s_ = -sg if sign_flip == j else sg
                terms.append((-s_, eps))       # - eps/lambda = - sg * eps / monomial  (1/sg = sg)
            terms += [(-1, t_) for _, t_ in stored]
            z, emin = K.combine(terms)
            return z
        z = diff(parts)
        ok = (z == 0)
        nok += int(ok)
        c1 = diff(parts, sign_flip=0)
        c2 = diff(parts[1:]) if len(parts) > 1 else None
        log("U=%d x=%s |S|=%d lambdas %s: formula - stored == 0 in klrw: %s; controls: lambda negated -> %s, "
            "summand omitted -> %s" % (U, L.fmt(x), len(S), [(sg, ex) for sg, _, _, ex in parts], ok,
                                       "detected" if c1 != 0 else "NOT detected",
                                       ("detected" if c2 != 0 else "NOT detected") if c2 is not None else "n/a"))
    log("element-level equality in klrw: %d of %d" % (nok, len(sel)))
    log("done")


if __name__ == "__main__":
    main()
