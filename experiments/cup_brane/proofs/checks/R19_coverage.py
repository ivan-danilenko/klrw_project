"""
R19 -- own classifier for Theorem 19.3 (19 Sec. 7): for every adjacent step (12_lib default chains) classify the left
stack word J.p (red kL) and the right stack word K'.p (red kR) into
  A  (p no twin, w' multiplicity-free), B (= F1: p exactly one twin, rest multiplicity-free),
  C  (p no twin, w' exactly one twin pair (y,b), rest multiplicity-free), other;
check for every word of a step in {A,B,C}: pairing identity at every slot; for B: (H) of 19 Sec 1.2 (own reading,
R19_words.H_check); for C: (H) for w_{<=b}, and gamma_b = 0 by my own top-down expansion of c_0 (formal, on symbols).
Also checks the hypotheses Thm 19.3 needs: p outermost in both stack words (it is the last letter by construction),
exactly two linkers with a free one at each twin.
    sage -python R19_coverage.py TYPE RANK NODE [verbose-steps]
"""
import sys, os, importlib
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
WW = importlib.import_module("R19_words")
from degree_model import edges as dynkin_edges  # noqa


def classify(w):
    cnt = Counter(w)
    p = w[-1]
    doubles = [k for k, v in cnt.items() if v == 2]
    if any(v > 2 for v in cnt.values()):
        return "other"
    if cnt[p] == 1 and not doubles:
        return "A"
    if cnt[p] == 2 and doubles == [p]:
        return "B"
    if cnt[p] == 1 and len(doubles) == 1:
        return "C"
    return "other"


def gamma_b_zero(w, red, E):
    """class C: expand c_0 = Q_p - e_p x_p top-down over the slots j < p (j != b: P_j = e_j x_j + t x_{l_j}),
    symbolically with sympy; return (gamma_b == 0, remainder at level b free of x_y, x_b)."""
    import sympy as sp
    adj = lambda c1, c2: frozenset((c1, c2)) in E
    n = len(w)
    cnt = Counter(w)
    cc = [k for k, v in cnt.items() if v == 2][0]
    y, b = [s for s in range(1, n + 1) if w[s - 1] == cc]
    x = {s: sp.Symbol("x%d" % s) for s in range(1, n + 1)}
    T = lambda c1, c2: sp.Symbol("t_%d_%d" % (c1, c2))
    U = lambda c1: sp.Symbol("u_%d" % c1)

    def bigon(j):  # P_j for a slot without earlier slot of its own colour: product over inner strands
        f = sp.Integer(1)
        for s in range(1, j):
            if adj(w[s - 1], w[j - 1]):
                f *= T(w[j - 1], w[s - 1]) * x[j] + T(w[s - 1], w[j - 1]) * x[s]
        if w[j - 1] == red:
            f *= U(red) * x[j]
        return sp.expand(f)
    Pp = bigon(n)
    e_p = sp.Poly(Pp, x[n]).coeff_monomial(x[n])
    f = sp.expand(Pp - e_p * x[n])
    for j in range(n - 1, b, -1):
        Pj = bigon(j)
        ej = sp.Poly(Pj, x[j]).coeff_monomial(x[j]) if Pj.has(x[j]) else 0
        fj = sp.Poly(f, x[j]).coeff_monomial(x[j]) if f.has(x[j]) else 0
        if fj != 0:
            f = sp.expand(f - fj / ej * Pj)
    # level b: gamma_b = coefficient forcing removal of x_b
    gb = sp.Poly(f, x[b]).coeff_monomial(x[b]) if f.has(x[b]) else 0
    return gb == 0, not (f.has(x[b]) or f.has(x[y]))


def run(t, rank, node, verbose=()):
    E = dynkin_edges([t, rank])
    P, steps = WW.stack_words(t, rank, node)
    applies, without19 = [], []
    problems = []
    for i, lw, kL, rw, kR in steps:
        info = []
        cls = []
        ok_all = True
        for side, w, red in (("L", lw, kL), ("R", rw, kR)):
            c = classify(w)
            cls.append(c)
            extra = ""
            if c in "ABC":
                pb = WW.pairing(w, red, E)
                if pb:
                    ok_all = False; problems.append((i, side, "pairing fails at %s" % pb))
                if c == "B":
                    okH, inf = WW.H_check(w, red, E)
                    extra = "(H) %s %s" % (okH, inf)
                    if not okH:
                        ok_all = False; problems.append((i, side, "(H) fails: " + inf))
                if c == "C":
                    cnt = Counter(w)
                    cc = [k for k, v in cnt.items() if v == 2][0]
                    b = max(s for s in range(1, len(w) + 1) if w[s - 1] == cc)
                    okH, inf = WW.H_check(w[:b], red, E)
                    g0, rem = gamma_b_zero(w, red, E)
                    extra = "w_<=b=%s (H) %s %s; gamma_b=0 %s, remainder free of x_y,x_b %s" % (
                        "".join(map(str, w[:b])), okH, inf, g0, rem)
                    if not okH or not g0:
                        ok_all = False; problems.append((i, side, "C: " + extra))
            info.append("%s %s(red %d) %s" % (side, "".join(map(str, w)), red, c) + (" [" + extra + "]" if extra else ""))
        if all(c in "ABC" for c in cls):
            applies.append(i)
            if all(c in "AC" for c in cls):
                without19.append(i)
        if i in verbose:
            print("  step %d: %s" % (i, " | ".join(info)))
    print("%s%d w%d: %d steps; Thm 19.3 applies (both in A/B/C): %d %s; of which both in {A,C}: %d %s; problems: %s" % (
        t, rank, node, len(steps), len(applies), applies, len(without19), without19, problems or "none"))
    return applies, without19


if __name__ == "__main__":
    t, rank, node = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    verbose = tuple(int(s) for s in sys.argv[4].split(",")) if len(sys.argv) > 4 else ()
    run(t, rank, node, verbose)
