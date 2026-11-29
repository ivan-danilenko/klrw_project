"""
R16 -- for the 106 N <= 1 problems of 16 Computation 3.5 (16_dotrec testset --all, max length 10): walk the recursion
of the dot lemma K(w', M c0) and list every twin level (N_n = 1) with its gamma_n.  Lemma 3.3's hypothesis [h, g] = 0
holds there iff gamma_n = 0 (g_a = -gamma_n e, see R16 report); at the levels with gamma_n != 0 the recursion's
2-cell rests on the computed identity Theta = F H^Y_div + H^X_div F = e h instead.  Pure polynomial algebra (16_lib.Bigons).

    sage -python R16_levels.py
"""
import os, sys, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
T = importlib.import_module("16_lib")
RU = importlib.import_module("16_rules")
log = T.log


def levels(ct, red, word):
    B = T.Bigons(ct, red, word)
    m = len(word)
    e, c0 = B.e_c0(m)
    M = RU.least_monomial(B, c0, m - 1)
    f = B.Rg(M * c0)
    out = []
    for n in range(m - 1, 0, -1):
        Bn = T.Bigons(ct, red, word[:n])
        fn = Bn.Rg(str(f))
        gam = Bn.expand(fn, n)
        gn = gam[n]
        Qn, _ = Bn.Q(n)
        Nn = len(Bn.same(n))
        if Nn == 1:
            a = Bn.same(n)[0]
            g = Bn.K(fn) - gn * Bn.K(Qn)
            en = Qn.coefficient({Bn.X[n]: 1})
            ga = Bn.K(g.numerator().coefficient({Bn.X[a]: 1})) / Bn.K(g.denominator())
            out.append((n, a, gn, ga, ga == -gn * en))
        f = Bn.Rg(str(Bn.K(fn) - gn * Bn.K(Qn)))
    return M, out


if __name__ == "__main__":
    tot = dict(problems=0, twin_levels=0, gamma0=0, gamma_nonzero=0, ga_formula=0)
    for side in ("Y", "X"):
        for N in (0, 1):
            for (w, red), (ct, tag) in sorted(RU.testset_words(side, N).items(), key=lambda kv: (len(kv[0][0]), kv[0][0])):
                if len(w) > 10:
                    continue
                word = [int(ch) for ch in w]
                M, lv = levels(ct, red, word)
                tot["problems"] += 1
                for (n, a, gn, ga, ok) in lv:
                    tot["twin_levels"] += 1
                    tot["gamma0" if gn == 0 else "gamma_nonzero"] += 1
                    tot["ga_formula"] += bool(ok)
                if lv:
                    log("  %s %-11s red %d M=%s: twin levels %s" % (
                        side, w, red, M, ["n=%d a=%d gamma_n=%s%s" % (n, a, "0" if gn == 0 else "!=0", "" if ok else " (g_a != -gamma_n e!)") for (n, a, gn, ga, ok) in lv]))
    log("SUMMARY %s" % tot)
