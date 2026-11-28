"""
09 §8.3: renormalisation of the intertwiner square at the steps where (8.2) fails.
Tests, for the failing steps, whether  D * (e_Y zY^2 P_X - s e_X zX^2 P_Y)  lies in I (over the Laurent
ring in the parameters) for D in a list of candidate central factors:
  Dpair = prod over the OTHER same-colour pairs (a < b) inside the blocks of (x_a - x_b)^2,
  Dpair1 = the same without squares, Dp = prod over other pairs of (x_a - x_b)^2 (x_p - ...)...
    sage -python 09_phi_fix.py
"""
import sys, os, importlib, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
PM = importlib.import_module("09_phi_model")
from sage.all import PolynomialRing, QQ  # noqa
from degree_model import edges as dynkin_edges  # noqa


def test(case, k, l):
    D, elems, colour, ideal, below = PM.poset(case)
    E = dynkin_edges(D["cartan_type"])
    kL, kR = int(D["left_framing"][1:]), int(D["right_framing"][1:])
    cols = sorted(set(colour.values()))
    pnames = ["r_%d" % c for c in cols] + ["t_%d_%d" % (a, b) for a in cols for b in cols if frozenset((a, b)) in E] + ["u_%d" % c for c in cols]
    R = PolynomialRing(QQ, pnames + ["x_" + p for p in elems], order="degrevlex")
    g = dict(zip(pnames + ["x_" + p for p in elems], R.gens())); x = {p: g["x_" + p] for p in elems}
    def q(a, b):
        ca, cb = colour[a], colour[b]
        if ca == cb: return g["r_%d" % ca] ** 2
        if frozenset((ca, cb)) in E: return g["t_%d_%d" % (ca, cb)] * x[a] + g["t_%d_%d" % (cb, ca)] * x[b]
        return R.one()
    (p,) = ideal[k] - ideal[l]; c = colour[p]; J = ideal[l]; Kp = frozenset(elems) - ideal[k]
    PX = R.prod([q(p, z) for z in J]) * (g["u_%d" % c] * x[p] if c == kL else 1)
    PY = R.prod([q(p, z) for z in Kp]) * (g["u_%d" % c] * x[p] if c == kR else 1)
    zX = R.prod([x[p] - x[y] for y in J if colour[y] == c]); zY = R.prod([x[p] - x[y] for y in Kp if colour[y] == c])
    eX = R.prod([g["r_%d" % c] ** 2 for y in J if colour[y] == c]) * R.prod([g["t_%d_%d" % (c, colour[y])] for y in J if frozenset((c, colour[y])) in E]) * (g["u_%d" % c] if c == kL else 1)
    eY = R.prod([g["r_%d" % c] ** 2 for y in Kp if colour[y] == c]) * R.prod([g["t_%d_%d" % (c, colour[y])] for y in Kp if frozenset((c, colour[y])) in E]) * (g["u_%d" % c] if c == kR else 1)
    gens = []
    for j in J:
        gens.append(R.prod([q(j, z) for z in below[j]]) * (g["u_%d" % colour[j]] * x[j] if colour[j] == kL else 1))
    for j in Kp:
        gens.append(R.prod([q(j, z) for z in elems if j in below[z]]) * (g["u_%d" % colour[j]] * x[j] if colour[j] == kR else 1))
    I = R.ideal(gens).saturation(R.ideal([R.prod([g[n] for n in pnames])]))[0]
    pairsX = [(a, b) for a in J for b in J if a < b and colour[a] == colour[b]]
    pairsY = [(a, b) for a in Kp for b in Kp if a < b and colour[a] == colour[b]]
    cands = {
        "1": R.one(),
        "prod (x_a-x_b)^2 other pairs": R.prod([(x[a] - x[b]) ** 2 for a, b in pairsX + pairsY]),
        "prod (x_a-x_b) other pairs": R.prod([(x[a] - x[b]) for a, b in pairsX + pairsY]),
    }
    base = {s: eY * zY ** 2 * PX - s * eX * zX ** 2 * PY for s in (1, -1)}
    print(case, "S_%d -> S_%d p=%s pairs in X %s, in Y %s" % (k, l, p, pairsX, pairsY))
    for name, Dm in cands.items():
        print("   D = %-32s : %s" % (name, {s: (Dm * f in I) for s, f in base.items()}))
    # what is the obstruction?  normal form of f modulo I, as polynomial in x_p
    f = base[1]
    nf = I.reduce(f)
    print("   normal form of e_Y zY^2 P_X - e_X zX^2 P_Y mod I:", nf.factor() if nf != 0 else 0)
    # alternative: the quotient ring rank (over the fraction field) of the Y and X blocks
    return


if __name__ == "__main__":
    for case, k, l in [("D4_w1", 1, 0), ("D4_w1", 7, 6), ("A4_w2", 1, 0), ("A4_w2", 9, 8)]:
        test(case, k, l)
