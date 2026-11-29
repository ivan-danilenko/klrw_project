"""
19 -- an executable model of the PROOF of proofs/19_div_star_F1.md (no KLRW algebra is used).

Every map of the problem is written, as in sections 2-6 of the text, as a combination of brackets [tau]_{I->J}
(tau in {1, x}, x = the bijection (a n)) with coefficients in the field K of rational functions in the labelled dots
X_s and the parameters (16_lib.Bigons ring); the klrw basis braids with a crossing of the two colour-c strands are
replaced by the dictionary (Lemma 2.5).  Products are computed by the product rule in its endpoint form
(Lemma 2.1: the weight of a two-step path s -> s' -> s'' is the product of q over the pairs of labels whose order in
s' differs from their (common) order in s and s'').  Coefficients at an intermediate vertex J are pulled back to the
source along tau (X_t -> X_{tau^{-1}(t)}).  The script then evaluates
    (Div)_Y   R F + d_L H^Y + H^Y d_L - Q        at every source of C_L
    (Div)_X   F R + d_R H^X + H^X d_R - Q        at every source of C_R
    (Z)       F H^Y + H^X F - e h                at every source of C_R
component by component (target, tau) and reports the non-zero components.  It also reports, per equation and
source state (a, z, z' in I or not), the set of (target type, tau) that receive contributions (the case analysis of
the text), and runs negative controls (a sign of one Rule-D / Rule-X term flipped; R1 dropped).

    sage -python 19_engine.py TYPE,RANK,RED,WORD ...
"""
import os, sys, time, importlib, itertools
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
T = importlib.import_module("16_lib")


def log(*a):
    print(*a, flush=True)


def eps(I, s):
    return -1 if sum(1 for i in I if i > s) % 2 else 1


class Engine:
    def __init__(self, ct, red, word, flips=(), drop_R1=False):
        from collections import Counter
        self.word = tuple(word)
        self.red = red
        self.B = B = T.Bigons(ct, red, list(word))
        self.Rg, self.K = B.Rg, B.K
        n = self.n = len(word)
        c = self.c = word[-1]
        cnt = Counter(word)
        assert cnt[c] == 2 and all(v == 1 for k, v in cnt.items() if k != c), "not F1"
        self.a = a = [s for s in range(1, n) if word[s - 1] == c][0]
        lk = [y for y in range(a + 1, n) if B.adj(word[y - 1], c)]
        assert len(lk) == 2, lk
        self.z, self.zp = lk
        self.flips = set(flips)
        self.drop_R1 = drop_R1
        X = B.X
        self.X = X
        Rg = self.Rg
        self.r = Rg("r_%d" % c)
        self.e, self.c0 = B.e_c0(n)
        self.Qn, _ = B.Q(n)
        Pa = B.P(a)
        self.lca = Pa.coefficient({X[a]: 1})
        # identity and exchange as label -> slot maps
        self.one = tuple(range(1, n + 1))
        x = list(range(1, n + 1))
        x[a - 1], x[n - 1] = n, a
        self.xx = tuple(x)
        self.cache = {}
        self._swap = None
        self._w = {}

    # ---------------------------------------------------------------- labelled states and the product rule
    def pos(self, J, tau):
        """positions of the labels in the labelled state (J, tau): label s sits at slot tau(s) of J"""
        p = {"W": 0}
        for s in range(1, self.n + 1):
            t = tau[s - 1]
            p[s] = t if t in J else -t
        return p

    def q(self, l1, l2):
        B = self.B
        if l1 == "W":
            l1, l2 = l2, l1
        return B.q(l1, l2)

    def weight(self, s, s1, s2):
        key = (tuple(sorted(s.items(), key=str)), tuple(sorted(s1.items(), key=str)), tuple(sorted(s2.items(), key=str)))
        if key not in self._w:
            self._w[key] = self._weight(s, s1, s2)
        return self._w[key]

    def _weight(self, s, s1, s2):
        labs = list(range(1, self.n + 1)) + ["W"]
        w = self.Rg.one()
        for l1, l2 in itertools.combinations(labs, 2):
            o0 = s[l1] < s[l2]
            o1 = s1[l1] < s1[l2]
            o2 = s2[l1] < s2[l2]
            if o0 == o2 and o0 != o1:
                w *= self.q(l1, l2)
        return w

    @staticmethod
    def compose_tau(rho, tau):
        """label s -> slot tau(s) of J -> slot rho(tau(s)) of K"""
        return tuple(rho[t - 1] for t in tau)

    def pull(self, f, tau):
        """f in the slot variables of J; the dot on slot t of J is the dot of the label tau^{-1}(t)
        (tau is 1 or x = (a n); for x the variables X_a, X_n are exchanged)"""
        f = self.K(f)
        if tau == self.one:
            return f
        if self._swap is None:
            gens = list(self.Rg.gens())
            ia, i_n = gens.index(self.X[self.a]), gens.index(self.X[self.n])
            gens[ia], gens[i_n] = gens[i_n], gens[ia]
            self._swap = self.Rg.hom(gens)
        return self.K(self._swap(f.numerator())) / self.K(self._swap(f.denominator()))

    def compose(self, M1, M2, I):
        """(M1 then M2) at the source I; a map: vertex -> {(J, tau): coefficient (in J's slot variables)}"""
        I = frozenset(I)
        s0 = self.pos(I, self.one)
        out = defaultdict(lambda: self.K.zero())
        for (J, tau), f in M1(I).items():
            s1 = self.pos(J, tau)
            for (K, rho), g in M2(J).items():
                rt = self.compose_tau(rho, tau)
                s2 = self.pos(K, rt)
                out[(K, rt)] += self.K(f) * self.pull(g, tau) * self.K(self.weight(s0, s1, s2))
        return {k: v for k, v in out.items() if v != 0}

    def add(self, *rows, coeffs=None):
        coeffs = coeffs or [1] * len(rows)
        out = defaultdict(lambda: self.K.zero())
        for row, cf in zip(rows, coeffs):
            for k, v in row.items():
                out[k] += cf * v
        return {k: v for k, v in out.items() if v != 0}

    # ---------------------------------------------------------------- the maps (section 2 of the text)
    def CL(self):
        return [frozenset(c) for h in range(self.n) for c in itertools.combinations(range(1, self.n), h)]

    def CR(self):
        return [I | {self.n} for I in self.CL()]

    def zetap(self):
        return self.X[self.n] - self.X[self.a]          # in the slot variables of the vertex

    def dL(self, I):
        return {(I - {j}, self.one): self.K(eps(I, j)) for j in I}

    def dR(self, I):
        return {(I - {j}, self.one): self.K(eps(I, j)) for j in I if j != self.n}

    def R(self, I):
        a, z, n = self.a, self.z, self.n
        zp = self.K(self.zetap())
        out = {(I | {n}, self.one): 1 / zp, (I | {n}, self.xx): self.K(self.r) / zp}
        if a in I and z not in I and not self.drop_R1:
            K = (I - {a}) | {z, n}
            out[(K, self.xx)] = self.K(-self.r * self.lca * eps(I, a) * eps(I, z))
        return out

    def F(self, I):
        a, n = self.a, self.n
        ze = self.K(-self.zetap())
        out = {(I - {n}, self.one): 1 / ze, (I - {n}, self.xx): self.K(self.r) / ze}
        if a not in I:
            for j in (self.z, self.zp):
                if j in I:
                    K = (I - {j, n}) | {a}
                    cj = -eps(I - {n}, a) * eps(I - {n}, j) * self.r * self.Rg("t_%d_%d" % (self.c, self.word[j - 1]))
                    out[(K, self.xx)] = self.K(cj)
        return out

    def h(self, I):
        a, n = self.a, self.n
        if a in I:
            return {}
        return {((I - {n}) | {a}, self.xx): self.K(-eps(I - {n}, a) * self.r)}

    def t(self, s):
        return self.Rg("t_%d_%d" % (self.c, self.word[s - 1]))

    def qq(self, s, y):
        return self.B.q(s, y)

    def HY(self, I):
        """Rule D, brackets via the dictionary (D3), (D4)"""
        a, z, zp, n = self.a, self.z, self.zp, self.n
        K = self.K
        r, e, lca, tz, tzp, q = self.r, self.e, self.lca, self.t(z), self.t(zp), self.qq
        zpr = K(self.zetap())
        out = defaultdict(lambda: K.zero())
        fl = self.flips
        sg = lambda nm: -1 if nm in fl else 1
        if a not in I:
            out[(I | {a}, self.one)] += sg("D1") * K(e / lca) * eps(I, a)
        if z not in I and zp not in I:
            out[(I | {z}, self.one)] += sg("D2") * K(e / tz) * eps(I, z)
        if a not in I and z not in I:
            cf = sg("D3") * K(r * lca * (q(a, zp) if zp in I else 1) * eps(I, z)) / zpr
            out[(I | {z}, self.xx)] += cf
            out[(I | {z}, self.one)] += cf * K(r * (1 if zp in I else q(n, zp)))
        if a not in I and (z in I or zp in I):
            if z in I and zp in I:
                qd = tzp * q(n, z) + tz * q(a, zp)
            elif z in I:
                qd = tz
            else:
                qd = tzp
            cf = sg("D4") * K(r * qd * eps(I, a)) / zpr
            out[(I | {a}, self.xx)] += cf
            out[(I | {a}, self.one)] += cf * K(r * (1 if z in I else q(n, z)) * (1 if zp in I else q(n, zp)))
        return {k: v for k, v in out.items() if v != 0}

    def HX(self, I):
        """Rule X, brackets via the dictionary (X3), (X4)"""
        a, z, zp, n = self.a, self.z, self.zp, self.n
        K = self.K
        r, e, lca, tz, tzp, q = self.r, self.e, self.lca, self.t(z), self.t(zp), self.qq
        ze = K(-self.zetap())
        out = defaultdict(lambda: K.zero())
        fl = self.flips
        sg = lambda nm: -1 if nm in fl else 1
        inz, inzp, ina = z in I, zp in I, a in I
        if not ina and inz == inzp:
            out[(I | {a}, self.one)] += sg("X1") * K(e / lca) * eps(I, a)
        if not inz and ina != inzp:
            out[(I | {z}, self.one)] += sg("X2") * K(e / tz) * eps(I, z)
        if not ina and not (inz and inzp):
            if not inz and not inzp:
                qd = tzp * q(n, z) + tz * q(a, zp)
            elif not inz:
                qd = tz
            else:
                qd = tzp
            cf = sg("X3") * K(-r * qd * eps(I, a)) / ze
            out[(I | {a}, self.xx)] += cf
            out[(I | {a}, self.one)] += cf * K(r * (q(a, z) if inz else 1) * (q(a, zp) if inzp else 1))
        if ina and not inz:
            cf = sg("X4") * K(-r * lca * (q(n, zp) if not inzp else 1) * eps(I, z)) / ze
            out[(I | {z}, self.xx)] += cf
            out[(I | {z}, self.one)] += cf * K(r * (q(a, zp) if inzp else 1))
        return {k: v for k, v in out.items() if v != 0}

    def Qrow(self, I):
        return {(I, self.one): self.K(self.Qn)}

    def ehrow(self, I):
        return {k: self.K(self.e) * v for k, v in self.h(I).items()}

    # ---------------------------------------------------------------- the three block equations
    def divY(self, I):
        return self.add(self.compose(self.R, self.F, I), self.compose(self.dL, self.HY, I),
                        self.compose(self.HY, self.dL, I), self.Qrow(I), coeffs=[1, 1, 1, -1])

    def divX(self, I):
        return self.add(self.compose(self.F, self.R, I), self.compose(self.dR, self.HX, I),
                        self.compose(self.HX, self.dR, I), self.Qrow(I), coeffs=[1, 1, 1, -1])

    def zeh(self, I):
        return self.add(self.compose(self.F, self.HY, I), self.compose(self.HX, self.F, I), self.ehrow(I),
                        coeffs=[1, 1, -1])

    def state(self, I):
        return "".join("1" if s in I else "0" for s in (self.a, self.z, self.zp))

    def ttype(self, I, J, tau):
        """target type relative to the source: added / removed slots among a, z, z', n"""
        add = sorted(J - I)
        rem = sorted(I - J)
        nm = {self.a: "a", self.z: "z", self.zp: "z'", self.n: "n"}
        f = lambda L: "".join("+" + nm.get(s, "s") for s in L)
        g = lambda L: "".join("-" + nm.get(s, "s") for s in L)
        return ("I" + f(add) + g(rem)) + ("" if tau == self.one else " (x)")


def run(ct, red, word, verbose=False):
    t0 = time.time()
    E = Engine(ct, red, word)
    res = {}
    for name, srcs, fn in (("DivY", E.CL(), E.divY), ("DivX", E.CR(), E.divX), ("Z=eh", E.CR(), E.zeh)):
        bad = [I for I in srcs if fn(I)]
        res[name] = (len(bad), len(srcs))
        if bad and verbose:
            I = bad[0]
            log("     %s first failure at %s (state %s): %s" % (name, sorted(I), E.state(I), {E.ttype(I, k[0], k[1]): v for k, v in fn(I).items()}))
    # negative controls
    negs = []
    for fl in (("D1",), ("D2",), ("D3",), ("D4",), ("X1",), ("X2",), ("X3",), ("X4",)):
        En = Engine(ct, red, word, flips=fl)
        nb = sum(1 for I in En.CL() if En.divY(I)) + sum(1 for I in En.CR() if En.divX(I)) + sum(1 for I in En.CR() if En.zeh(I))
        negs.append("%s:%d" % (fl[0], nb))
    En = Engine(ct, red, word, drop_R1=True)
    nb = sum(1 for I in En.CL() if En.divY(I)) + sum(1 for I in En.CR() if En.divX(I))
    negs.append("noR1:%d" % nb)
    ok = all(v[0] == 0 for v in res.values())
    log("  ENGINE %s red %d (a=%d z=%d z'=%d n=%d): (Div)_Y fails %d/%d, (Div)_X fails %d/%d, Z=eh fails %d/%d  %s"
        " | controls (failing sources, all three equations): %s [%.0fs]"
        % ("".join(map(str, word)), red, E.a, E.z, E.zp, E.n, res["DivY"][0], res["DivY"][1], res["DivX"][0], res["DivX"][1],
           res["Z=eh"][0], res["Z=eh"][1], "OK" if ok else "FAIL", " ".join(negs), time.time() - t0))
    return ok


if __name__ == "__main__":
    verbose = "-v" in sys.argv
    for spec in [s for s in sys.argv[1:] if s != "-v"]:
        t, rk, red, w = spec.split(",")
        run([t, int(rk)], int(red), [int(ch) for ch in w], verbose)
