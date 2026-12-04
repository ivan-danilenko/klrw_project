"""
R41 -- self-test of the own engine R41_eng.py against the defining relations (01 Def. A.1 / CONVENTIONS §3 at
r = t = u = 1): two elements are equal iff their pull-backs agree at every point (the coefficients c_pi are unique,
Artin), so each relation is tested as an identity of pull-backs at random admissible integer points.
Relations: dot sliding (different colours, black/red, same colour with defect r = 1), bigons Q (same colour 0, adjacent
y_i + y_{i+1}, non-adjacent 1, black k / red W_k: the black dot), braid relations with defects (c,c',c): r t = 1,
(k,W_k,k): r u = 1, (c,c,c), (c,c,c'), (c,W_k,c) c != k: 0; divided-power idempotents g^2 = g, run-symmetric image.
Control: a wrong defect (2 instead of 1) must fail.

    python3 R41_selftest.py
"""
import random
import itertools
from fractions import Fraction
from collections import defaultdict
import R41_eng as E

rng = random.Random(4101)
eng = E.Eng(("A", 4))       # colours 1-2-3-4, red strands W_k = -k


def pts(s, k=6):
    out = []
    for _ in range(k):
        vals = {}
        for a in set(s):
            if a > 0:
                vals[a] = rng.sample(range(-30, 31), sum(1 for b in s if b == a))
        out.append(E.point(s, vals))
    return out


def ev(el, z):
    return eng.pb(el, {z: Fraction(1)})


def comb(pairs):
    out = defaultdict(Fraction)
    for c, D in pairs:
        for z, w in D.items():
            out[z] += c * w
    return {z: w for z, w in out.items() if w}


def W(s, gens):
    return E.word(s, gens)


fails = 0
tests = 0


def check(name, s_tgt, lhs, rhs):
    """lhs, rhs: functions z -> distribution"""
    global fails, tests
    for z in pts(s_tgt):
        tests += 1
        a, b = lhs(z), rhs(z)
        if comb([(1, a), (-1, b)]):
            fails += 1
            print("FAIL", name, z, a, b)
            return False
    return True


ok = True
# dot sliding, different colours (1, 3) and adjacent (1, 2), black/red
for s in [(1, 3), (1, 2), (2, 1), (1, -1), (-1, 1), (2, -1)]:
    t = (s[1], s[0])
    for (p, q) in [(0, 1), (1, 0)]:
        if s[p] < 0:
            continue
        # x_p psi_1 = psi_1 x_{q'} where the strand at p goes to the other position
        lhs = W(s, [("x", p), ("p", 1)])
        rhs = W(s, [("p", 1), ("x", 1 - p)])
        ok &= check("slide %s p%d" % (s, p), t, lambda z: ev(lhs, z), lambda z: ev(rhs, z))
# same colour: x_1 psi_1 - psi_1 x_2 = 1 = psi_1 x_1 - x_2 psi_1 (r = 1)
s = (2, 2)
for (l1, l2) in [([("x", 0), ("p", 1)], [("p", 1), ("x", 1)]), ([("p", 1), ("x", 0)], [("x", 1), ("p", 1)])]:
    A_, B_ = W(s, l1), W(s, l2)
    ok &= check("nilHecke dot %s" % l1, s, lambda z: comb([(1, ev(A_, z)), (-1, ev(B_, z))]), lambda z: {z: Fraction(1)})
# bigons
for s, Qf in [((2, 2), lambda z: 0), ((1, 2), lambda z: z[0] + z[1]), ((2, 1), lambda z: z[0] + z[1]),
              ((1, 3), lambda z: 1), ((1, -1), lambda z: z[0]), ((-1, 1), lambda z: z[1]), ((2, -1), lambda z: 1)]:
    A_ = W(s, [("p", 1), ("p", 1)])
    ok &= check("bigon %s" % (s,), s, lambda z: ev(A_, z), lambda z: ({z: Fraction(Qf(z))} if Qf(z) else {}))
# braid relations with defects
for s, C in [((1, 2, 1), 1), ((2, 1, 2), 1), ((2, 3, 2), 1), ((1, -1, 1), 1), ((2, -2, 2), 1), ((1, 1, 1), 0),
             ((1, 1, 2), 0), ((2, 1, 1), 0), ((1, 2, 2), 0), ((1, -2, 1), 0), ((1, 3, 1), 0), ((1, 2, 3), 0),
             ((3, 2, 1), 0), ((1, -1, 2), 0), ((2, 1, -1), 0)]:
    A_ = W(s, [("p", 1), ("p", 2), ("p", 1)])
    B_ = W(s, [("p", 2), ("p", 1), ("p", 2)])
    t = A_.tgt
    ok &= check("braid %s" % (s,), t, lambda z: comb([(1, ev(A_, z)), (-1, ev(B_, z))]),
                lambda z: ({z: Fraction(C)} if C else {}))
# control: a wrong defect must fail
s = (1, 2, 1)
A_ = W(s, [("p", 1), ("p", 2), ("p", 1)])
B_ = W(s, [("p", 2), ("p", 1), ("p", 2)])
fails0 = fails
r = check("CONTROL braid (1,2,1) with defect 2 (must FAIL)", A_.tgt, lambda z: comb([(1, ev(A_, z)), (-1, ev(B_, z))]),
          lambda z: {z: Fraction(2)})
ctl_detected = (not r) and fails == fails0 + 1
fails = fails0
# divided-power idempotents
for s in [(2, 2), (3, 3, 3), (1, 2, 2, -1, 3, 3, 3, 4)]:
    g = E.word(s, E.gdiv_gens(s))
    gg = E.prod(g, g)
    ok &= check("g^2 = g %s" % (s,), s, lambda z: ev(gg, z), lambda z: ev(g, z))
    # image run-symmetric: (f.g)(z) = (f.g)(z^sigma) for sigma in the run group
    for z in pts(s, 3):
        a = ev(g, z)
        for (c, p0, ln) in E.RL.runs(s):
            if ln > 1:
                zz = list(z)
                zz[p0], zz[p0 + 1] = zz[p0 + 1], zz[p0]
                tests += 1
                if comb([(1, a), (-1, ev(g, tuple(zz)))]):
                    fails += 1
                    ok = False
                    print("FAIL symmetric image", s)
print("self-test: %d point tests, %d failures; control (wrong defect) detected: %s" % (tests, fails, ctl_detected))
print("RESULT", "PASS" if ok and fails == 0 and ctl_detected else "FAIL")
