"""
17 -- Task B: Rule E, a closed formula for the rightward edge when the consecutive arc (a, m) has no free linker
(17 section 3), tested by direct composition (d_L R + R d_R = 0 at every source of C_L).

Roles (17_rule_e.roles): a = consecutive twin, z = innermost linker of (a, m) carrying nu_z, z0 = its twin (< a),
y = the innermost free linker of (z0, z) other than a, d = c(z); for N = 2 also a1 (other twin) and z1 (free linker of
(a1, m)).  X = r_c lc_a (lc_j = leading coefficient of the bigon P_j), kappa(I; p, q) = (-1)^{#{i in I: p < i < q}},
beta(I -> K; sigma) = klrw basis braid.  For I in C_L:

  E0  (all I)                         nu                                  beta(I -> I + m; id)
  E1  (a in I, z not in I)            + kappa(I; a, z) X                  beta(I -> I - a + m + z; (a m))
  E2  (a, y in I; z0, z not in I)     + kappa(I; z0, a) X r_d t_{d,c(y)}  beta(I -> I - a + m + z0; (a m)(z0 z))
  E3  (a, z in I; z0, y not in I)     - kappa(I; z0, a) X r_d t_{d,c(y)}  beta(I -> I - a + m + z0; (a m)(z0 z))
  E4  (a in I; z0, y, z not in I)     + kappa(I; z0, a) X r_d lc_{z0}     beta(I -> I - a + m + y; (a m)(z0 z))
  E5  (a, z0 in I; y, z not in I)     - kappa(I; a, z)  X r_d lc_{z0}     beta(I -> I - a + m - z0 + z + y; (a m)(z0 z))
  E6  (a, z0, z in I; y not in I)     - kappa(I; z0, a) X r_d lc_{z0}     beta(I -> I - a + m + y; (a m)(z0 z))
(signs fitted, 17_signfit_cross.py, on the canonical role-ansatz edges of the first 12 D_5 length-10 words of
17_words.scan(allpair); N = 2 terms: section 3).

    python3 17_rule_e_formula.py word TYPE RANK RED WORD [--negctrl]
    python3 17_rule_e_formula.py words TYPE RANK LEN N
"""
import os
import sys
import time
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("17_lib")
RE = importlib.import_module("17_rule_e")
RD = importlib.import_module("17_rdiv")
REF = importlib.import_module("17_rule_e_fit")
T = importlib.import_module("16_lib")
WS = importlib.import_module("17_words")
log = L.log


def kap(I, p, q):
    return (-1) ** sum(1 for i in I if p < i < q)


class RuleE:
    def __init__(self, ct, red, word, z=None, flip=(), n2=None):
        self.st = L.Stack(ct, red, word)
        st = self.st
        self.rl = RE.roles(st, z)
        self.flip = set(flip)
        self.n2 = n2 or {}
        self._R = {}
        B = st.B
        rl = self.rl
        c, d = st.c, st.S.col(rl["z"])
        self.coef = {}
        X = B.Rg("r_%d" % c) * REF.lc(B, rl["a"])
        rd = B.Rg("r_%d" % d)
        self.coef["E0"] = B.Rg(rl["nu"])
        self.coef["E1"] = X
        if rl["y"] is not None:
            self.coef["E23"] = X * rd * B.Rg("t_%d_%d" % (d, st.S.col(rl["y"])))
            self.coef["E456"] = X * rd * REF.lc(B, rl["z0"])
        self.eps = (-1) ** (st.N - 1)
        if st.N == 2:
            a1 = rl["a1"]
            # z1 = the innermost free linker of (a1, m) (17_rule_e.roles); it may coincide with z0
            nu = B.Rg(rl["nu"])
            self.coef["E7"] = nu * B.Rg("r_%d" % c) * REF.lc(B, a1)
            self.coef["C3"] = B.Rg(nu * REF.lc(B, rl["a"]) / REF.lc(B, a1))
            if rl.get("z1"):
                self.coef["C3z"] = B.Rg(nu * REF.lc(B, rl["a"]) / B.Rg("t_%d_%d" % (c, st.S.col(rl["z1"]))))

    def D(self, f, I):
        return self.st.B.to_dot(self.st.B.Rg(f), self.st.S, self.st.S.labels(I))

    def sig(self, *pairs):
        s = list(range(1, self.st.m + 1))
        for x, y in pairs:
            s[x - 1], s[y - 1] = s[y - 1], s[x - 1]
        return tuple(s)

    def terms(self, I):
        rl, m = self.rl, self.st.m
        a, z, z0, y = rl["a"], rl["z"], rl["z0"], rl["y"]
        ep = self.eps
        out = [("E0", 1, I | {m}, self.sig(), "E0")]
        if a in I:
            if z not in I:
                out.append(("E1", ep * kap(I, a, z), (I - {a}) | {m, z}, self.sig((a, m)), "E1"))
            if y is not None:
                s2 = self.sig((a, m), (z0, z))
                if y in I and z0 not in I and z not in I:
                    out.append(("E2", ep * kap(I, z0, a), (I - {a}) | {m, z0}, s2, "E23"))
                if z in I and z0 not in I and y not in I:
                    out.append(("E3", -ep * kap(I, z0, a), (I - {a}) | {m, z0}, s2, "E23"))
                if z0 not in I and y not in I and z not in I:
                    out.append(("E4", ep * kap(I, min(y, a), max(y, a)), (I - {a}) | {m, y}, s2, "E456"))
                if z0 in I and y not in I and z not in I:
                    out.append(("E5", ep * kap(I, z0, z) * kap(I, min(y, a), max(y, a)), (I - {a, z0}) | {m, z, y}, s2, "E456"))
                if z0 in I and z in I and y not in I:
                    out.append(("E6", -ep * kap(I, min(y, a), max(y, a)), (I - {a}) | {m, y}, s2, "E456"))
        if self.st.N == 2:
            a1, z1 = rl["a1"], rl.get("z1")
            if z1 is not None and a1 in I and z1 not in I:
                out.append(("E7", -kap(I, min(a1, z1), max(a1, z1)), (I - {a1}) | {m, z1}, self.sig((a1, m)), "E7"))
            if a in I:
                cp = [0] * m
                for s_ in range(1, m + 1):
                    cp[s_ - 1] = s_
                cyc_p = list(range(1, m + 1)); cyc_p[a1 - 1], cyc_p[a - 1], cyc_p[m - 1] = a, m, a1      # a1 -> a -> m -> a1
                cyc_m = list(range(1, m + 1)); cyc_m[a1 - 1], cyc_m[a - 1], cyc_m[m - 1] = m, a1, a      # a1 -> m, a -> a1, m -> a
                k0 = kap(I, a1, a)
                kz = kap(I, min(a, z1), max(a, z1)) if z1 is not None else 1
                if a1 not in I and z1 is not None and z1 in I and z0 in I:
                    out.append(("C+a1", k0, (I - {a}) | {m, a1}, tuple(cyc_p), "C3"))
                if a1 not in I and z1 is not None and z1 not in I and z0 in I:
                    out.append(("C+z1", kz, (I - {a}) | {m, z1}, tuple(cyc_p), "C3z"))
                if a1 not in I and (z1 is None or z1 not in I) and z0 not in I:
                    out.append(("C-m", -k0, (I - {a}) | {a1, m}, tuple(cyc_m), "C3"))
                if a1 in I and z1 is not None and z1 not in I and z0 not in I:
                    out.append(("C-z1", -kz, (I - {a}) | {m, z1}, tuple(cyc_m), "C3z"))
        for nm, f in self.n2.items():
            out += f(self, I)
        return out

    def R(self, I):
        if I not in self._R:
            S = self.st.S
            acc = defaultdict(lambda: self.st.O.zero)
            for nm, sg, K, sig, ck in self.terms(I):
                if nm in self.flip:
                    sg = -sg
                acc[frozenset(K)] += sg * self.D(self.coef[ck], I) * S.term_element(I, frozenset(K), sig)
            self._R[I] = {K: x for K, x in acc.items() if not x.is_zero()}
        return self._R[I]

    def check(self):
        st = self.st
        Rm = {I: self.R(I) for I in st.CL()}
        return len(st.anti_chain_defects(Rm)), len(st.CL())


def test(ct, red, word, negctrl=False, label=""):
    t0 = time.time()
    E = RuleE(ct, red, word)
    if E.st.N > 2:
        log("%s %s: N = %d (rule for N <= 2 only)" % (label, L.wstr(word), E.st.N))
        return None
    bad, n = E.check()
    log("%s Rule E %s red %d roles %s: anti-chain defects %d of %d sources [%.1fs]" % (
        label, L.wstr(word), red, E.rl, bad, n, time.time() - t0))
    if negctrl:
        for nm in ("E1", "E2", "E3", "E4", "E5", "E6") + (("E7", "C+a1", "C+z1", "C-m", "C-z1") if E.st.N == 2 else ()):
            b2, _ = RuleE(ct, red, word, flip=(nm,)).check()
            log("     negative control (sign of %s flipped): defects %d" % (nm, b2))
    return bad


if __name__ == "__main__" and sys.argv[1] in ("word", "words"):
    if sys.argv[1] == "word":
        test([sys.argv[2], int(sys.argv[3])], int(sys.argv[4]), [int(c) for c in sys.argv[5]], "--negctrl" in sys.argv)
    else:
        ct = [sys.argv[2], int(sys.argv[3])]
        words = WS.scan(tuple(ct), int(sys.argv[4]), int(sys.argv[5]), allpair=True)
        res = []
        for i, (red, w, same, ar) in enumerate(words):
            res.append(test(ct, red, [int(c) for c in w], negctrl=(i == 0), label="[%d/%d]" % (i + 1, len(words))))
        log("SUMMARY Rule E %s%d len %s N=%s: %d words, exact %d" % (ct[0], ct[1], sys.argv[4], sys.argv[5], len(res),
                                                                   sum(1 for r in res if r == 0)))


def run_stacks(cases, maxlen=11):
    """Rule E on the actual stack words (14_words, 12's default chains) with N = 2, or N = 1 without free linker"""
    WD = importlib.import_module("14_words")
    WSm = importlib.import_module("17_words")
    res = []
    for (t, r, n) in cases:
        P, steps = WD.step_words(t, r, n)
        E = WSm.dynkin((t, r))
        seen = set()
        for s_ in steps:
            for side, wd, red in (("R", s_["rword"], s_["kR"]), ("L", s_["lword"], s_["kL"])):
                w = [int(c) for c in wd]
                N = sum(1 for c in w[:-1] if c == w[-1])
                same, ar = WSm.arcs(w, E)
                nf = N == 1 and not ar[-1][2]
                if not (N == 2 or nf) or (wd, red) in seen:
                    continue
                seen.add((wd, red))
                lab = "%s%d w%d step %d %s (len %d)" % (t, r, n, s_["step"], side, len(wd))
                if len(wd) > maxlen:
                    log("%s %s: longer than %d, not run" % (lab, wd, maxlen))
                    continue
                try:
                    b = test([t, r], red, w, label=lab)
                except Exception as e:
                    log("%s %s: Rule E not defined (%s: %s)" % (lab, wd, type(e).__name__, str(e)[:80]))
                    b = "undefined"
                res.append((lab, wd, b))
    log("SUMMARY Rule E on stack words (len <= %d): %d words, exact %d, failing %d, undefined %d" % (
        maxlen, len(res), sum(1 for r in res if r[2] == 0), sum(1 for r in res if isinstance(r[2], int) and r[2] > 0),
        sum(1 for r in res if r[2] == "undefined")))
    return res


if __name__ == "__main__" and sys.argv[1] == "stacks":
    run_stacks([("A", 5, 3), ("D", 5, 5), ("A", 6, 3), ("D", 6, 6), ("E", 6, 1)], maxlen=int(sys.argv[2]) if len(sys.argv) > 2 else 11)
