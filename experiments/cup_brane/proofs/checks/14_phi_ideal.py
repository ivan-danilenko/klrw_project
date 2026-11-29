"""
14: the ideal of the intertwiner cube C_Phi(w) is (P_1, ..., P_n) (09 Prop. 8.2: these act null-homotopically).
Test membership of given polynomials over Q(r, t, u)[x] (labelled dots x_1..x_n), by a Groebner basis.

    python3 14_phi_ideal.py      # D_4 prefix 12432 (red 1): x_2 + x_5, x_5, x_5^3
"""
import os, sys, importlib
from sage.all import PolynomialRing, QQ, FractionField
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def run(word, red, adj, tests):
    n = len(word)
    pn = ["r%d" % c for c in sorted(set(word))] + ["t%d%d" % (a, b) for a in sorted(set(word) | {red}) for b in sorted(set(word) | {red}) if (a, b) in adj] + ["u%d" % red]
    K = FractionField(PolynomialRing(QQ, pn))
    R = PolynomialRing(K, ["x%d" % i for i in range(1, n + 1)], order="degrevlex")
    x = R.gens()
    g = {nm: K(nm) for nm in pn}
    P = []
    for j in range(n):
        p = R.one()
        c = word[j]
        if c == red:
            p *= g["u%d" % red] * x[j]
        for i in range(j):
            ci = word[i]
            if ci == c:
                p *= g["r%d" % c] ** 2
            elif (c, ci) in adj:
                p *= g["t%d%d" % (c, ci)] * x[j] + g["t%d%d" % (ci, c)] * x[i]
        P.append(p)
    I = R.ideal(P)
    out = {}
    for name, f in tests(x).items():
        out[name] = f in I
    return out


if __name__ == "__main__":
    E = {(1, 2), (2, 1), (2, 3), (3, 2), (2, 4), (4, 2)}     # D_4 edges
    res = run([1, 2, 4, 3, 2], 1, E, lambda x: {"x2+x5": x[1] + x[4], "x5": x[4], "x5^2": x[4] ** 2, "x5^3": x[4] ** 3, "x1": x[0], "x2": x[1]})
    print("D_4 prefix 12432, red 1, intertwiner ideal (P_1..P_5) over Q(r,t,u):", res)
