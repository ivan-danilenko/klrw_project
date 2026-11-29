"""
F18 -- 18 Cor. 4.6' (post-referee, R4): for a class-C stack word w = w'.p (p without twin, w' with exactly one twin pair
(y, b), otherwise multiplicity-free, pairing identity at every slot) the dot lemma on the TREE cube C(w') is solved by
the Koszul combination
        K = sum_{j != b} mu gamma_j Y_j,      Y_j(I) = eps_j(I) [1]_{I -> I+j}   (j not in I),
gamma_j the coefficients of the top-down expansion of c_0 (gamma_b = 0), mu the least monomial clearing denominators:
        [d', K] = mu c_0 . id   at every vertex of C(w')   (d' = tree differential of w', with its pair terms).
Controls: the coefficient of one Y_j sign-flipped; K + mu Y_b (a twin-slot term added).

    sage -python F18_classC.py TYPE RANK RED WORD [WORD ...]     (WORD = the whole stack word w = w'.p)
"""
import sys, os, importlib
from collections import defaultdict, Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L6 = importlib.import_module("06_lib")


def log(*a):
    print(*a, flush=True)


def run(t, n, red, wstr):
    from sage.rings.rational_field import QQ
    from sage.arith.functions import lcm
    w = tuple(int(ch) for ch in wstr)
    wp = w[:-1]
    S = L6.Setup([t, n], red, wp, base=QQ)
    m = len(wp)
    adj = lambda c1, c2: L6.adjacent(S, c1, c2)
    col = lambda s: w[s - 1]
    cnt = Counter(wp)
    (cb,) = [c for c, v in cnt.items() if v == 2]
    y, b = [j for j in range(1, m + 1) if col(j) == cb]
    Fr = S.D.fraction_field()

    def bigon(j):
        cj = col(j)
        inner = [l for l in range(1, j) if adj(col(l), cj)]
        W = cj == red
        assert len(inner) + W == 1, "pairing identity fails at %d" % j
        if W:
            return {j: Fr(S.u(cj))}
        (l,) = inner
        return {j: Fr(S.t(cj, col(l))), l: Fr(S.t(col(l), cj))}
    Pp = bigon(len(w))
    f = {s: v for s, v in Pp.items() if s != len(w)}          # c_0
    c0 = dict(f)
    gam = {}
    for j in range(m, 0, -1):
        if j == b:
            assert f.get(b, 0) == 0 and f.get(y, 0) == 0, "gamma_b != 0"
            continue
        Pj = bigon(j)
        g = f.get(j, 0) / Pj[j]
        gam[j] = g
        for s, v in Pj.items():
            f[s] = f.get(s, 0) - g * v
        f = {s: v for s, v in f.items() if v != 0}
    assert not f
    mu = lcm([Fr(g).denominator() for g in gam.values()] + [1])
    kap = {j: S.D(mu * g) for j, g in gam.items() if g != 0}
    V = list(L6.subsets(m))

    def Y(j):
        def f_(I):
            I = frozenset(I)
            if j in I:
                return {}
            eps = -1 if sum(1 for i in I if i > j) % 2 else 1
            sig = tuple(range(1, m + 1))
            return {I | {j}: S.D(eps) * L6.bracket(S, I, I | {j}, sig)}
        return f_
    Ys = {j: Y(j) for j in range(1, m + 1)}

    def Kmap(coeffs):
        def K(I):
            out = defaultdict(lambda: S.KLRW.zero())
            for j, cf in coeffs.items():
                for L, el in Ys[j](I).items():
                    out[L] += (cf * S.eI(I)) * el
            return dict(out)
        return K

    def c0_at(I):
        lab = S.labels(I)
        return sum((S.D(mu * v) * S.dotvar(lab, list(lab).index(s) + 1) for s, v in c0.items()), S.D.zero())

    def defect(K):
        bad = 0
        for I in V:
            acc = defaultdict(lambda: S.KLRW.zero())
            for J, a in S.d(I).items():
                for L, k in K(J).items():
                    acc[L] += a * k
            for J, k in K(I).items():
                for L, a in S.d(J).items():
                    acc[L] += k * a
            acc[frozenset(I)] -= c0_at(I) * S.eI(I)
            bad += any(not v.is_zero() for v in acc.values())
        return bad
    good = defect(Kmap(kap))
    jflip = max(kap) if kap else None
    ctrl1 = defect(Kmap({j: (-v if j == jflip else v) for j, v in kap.items()})) if kap else None
    kb = dict(kap)
    kb[b] = S.D(mu)
    ctrl2 = defect(Kmap(kb))
    log("%s (%s%d red %d): w' = %s, twin pair (%d,%d), c_0 = %s, mu = %s, K = sum %s Y_j | [d',K] = mu c_0 fails at %d/%d"
        " | controls: sign of kappa_%s flipped %s/%d, + mu Y_b %d/%d"
        % (wstr, t, n, red, "".join(map(str, wp)), y, b, {s: str(v) for s, v in c0.items()}, mu,
           {j: str(v) for j, v in kap.items()}, good, len(V), jflip, ctrl1, len(V), ctrl2, len(V)))


if __name__ == "__main__":
    t, n, red = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    for w in sys.argv[4:]:
        run(t, n, red, w)
