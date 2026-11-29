"""
R16 -- my own test of 16 Prop. 1.4 (dot-lemma criterion) on words the author did not use.  Complete homogeneous
ansatz built with 06_lib.ChainMapSystem (not 16_dims / 16_dotlemma): unknown K, |K| = |I| + 1, all vertices of C(u),
equation d K + K d = f id, solved exactly over QQ.  Criterion: the triangular expansion f = sum gamma_j Q_j
(16_lib.Bigons) has polynomial gamma_j.  Tests: f = M c0(next slot) with M = predicted least monomial and M/v for every
variable v of M, and 1*c0; colour sums s_c times the predicted M_c and M_c / v.

    sage -python R16_dotlemma.py TYPE RANK RED PREFIX NEXT
"""
import os, sys, time, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L6 = importlib.import_module("06_lib")
T = importlib.import_module("16_lib")
log = T.log
from sage.rings.rational_field import QQ
from sage.arith.functions import lcm


def nullhomotopic(S, B, f):
    if f == 0:
        return True, 0
    fe = lambda I: B.to_dot(f, S, S.labels(I)) * S.eI(I)
    deg = fe(frozenset()).degree(check_if_homogeneous=True)
    sysm = L6.ChainMapSystem(S, S.d, S.d, S.deg, S.deg, hdeg=1, sgn=-1, shift=deg)
    rhs = {(I, I): fe(I) for I in sysm.verts}
    b = sysm.rhs_vector(rhs)
    M = sysm.matrix()
    from sage.modules.free_module_element import vector
    bb = vector(QQ, M.nrows(), sparse=True)
    for i, v in b.dict().items():
        bb[i] = v
    try:
        M.solve_right(bb)
        return True, len(sysm.vars)
    except ValueError:
        return False, len(sysm.vars)


def criterion(B, f, n):
    gam = B.expand(f, n)
    return all(g == 0 or g.denominator() == 1 for g in gam.values())


if __name__ == "__main__":
    ct = [sys.argv[1], int(sys.argv[2])]
    red = int(sys.argv[3])
    word = [int(ch) for ch in sys.argv[4]]
    nxt = int(sys.argv[5])
    t0 = time.time()
    S = L6.Setup(ct, red, tuple(word), base=QQ)
    B = T.Bigons(ct, red, word)
    Bn = T.Bigons(ct, red, word + [nxt])
    e, c0 = Bn.e_c0(len(word) + 1)
    c0p = B.Rg(str(c0))
    gam = B.expand(c0p, len(word))
    Mpred = lcm([B.Rg(g.denominator()) for g in gam.values() if g != 0] or [B.Rg.one()])
    log("prefix %s red %d next %d: c0 = %s; predicted M = %s" % (sys.argv[4], red, nxt, c0p, Mpred))
    tests = []
    seen = set()
    for Mt in [B.Rg.one(), Mpred] + [B.Rg(Mpred / v) for v in Mpred.variables()]:
        if str(Mt) not in seen:
            seen.add(str(Mt))
            tests.append(("M c0, M=%s" % Mt, Mt * c0p))
    for c in sorted(set(word)):
        s = sum(B.X[j] for j in range(1, len(word) + 1) if word[j - 1] == c)
        g2 = B.expand(s, len(word))
        Mc = lcm([B.Rg(g.denominator()) for g in g2.values() if g != 0] or [B.Rg.one()])
        tests.append(("s_%d * %s" % (c, Mc), Mc * s))
        for v in Mc.variables():
            tests.append(("s_%d * %s" % (c, B.Rg(Mc / v)), B.Rg(Mc / v) * s))
    agree = trivial = 0
    for name, f in tests:
        t1 = time.time()
        crit = criterion(B, f, len(word))
        nh, nv = nullhomotopic(S, B, f)
        agree += (crit == nh)
        trivial += (nv == 0)
        log("  %-50s criterion %-5s null-homotopic %-5s (%d unknowns) %s [%.1fs]" % (
            name[:50], crit, nh, nv, "AGREE" if crit == nh else "DISAGREE", time.time() - t1))
    log("summary %s: %d tests, %d agree, %d decided by degree alone (no unknowns) [%.1fs]" % (
        sys.argv[4], len(tests), agree, trivial, time.time() - t0))
