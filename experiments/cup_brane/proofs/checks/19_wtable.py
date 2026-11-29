"""
19 -- Table W of proofs/19_div_star_F1.md (section 2.6): the weight (product of q over the pairs of labels inverted in both
factors, 06 Prop. 3.5 in the endpoint form of Lemma 2.1) of every two-step bracket composite used in sections 4-6,
computed from the positions of the labels (19_engine.Engine.weight) at every source where the composite occurs, and
compared with the closed formula of the table.  Also the resulting bijection (1 or x) and target.
    sage -python 19_wtable.py TYPE,RANK,RED,WORD ...
"""
import os, sys, time, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
EN = importlib.import_module("19_engine")
log = EN.log


def table(E):
    a, z, zp, n = E.a, E.z, E.zp, E.n
    q = E.B.q
    one, x = E.one, E.xx
    pa, pn = E.B.P(a), E.B.P(a).subs({E.X[a]: E.X[n]})
    # p(x) = P_a with x_a replaced: p_n = P_a(x_n)
    qa, qn, qpa, qpn = q(a, z), q(n, z), q(a, zp), q(n, zp)
    r2 = E.r ** 2
    B = lambda c, f: f if c else 1
    rows = []
    # (name, side, condition(I, A,Z,Zp), first (J, tau) from I, second (K, rho) from J, expected W, expected composite tau)
    L = lambda I, j: I - {j}
    U = lambda I, s: I | {s}
    rows += [
        ("P: [1]I+n . [1]low n", "L", lambda I, A, Z, Zp: True, lambda I: (U(I, n), one), lambda J: (J - {n}, one), lambda A, Z, Zp: E.B.P(n), "1"),
        ("W2: [1]I+n . [x]low n", "L", lambda I, A, Z, Zp: True, lambda I: (U(I, n), one), lambda J: (J - {n}, x),
         lambda A, Z, Zp: B(not A, pn) * B(Z, qn) * B(Zp, qpn), "x"),
        ("W3: [x]I+n . [1]low n", "L", lambda I, A, Z, Zp: True, lambda I: (U(I, n), x), lambda J: (J - {n}, one),
         lambda A, Z, Zp: B(not A, pa) * B(Z, qa) * B(Zp, qpa), "x"),
        ("W4: [x]I+n . [x]low n", "L", lambda I, A, Z, Zp: True, lambda I: (U(I, n), x), lambda J: (J - {n}, x),
         lambda A, Z, Zp: B(A, pn) * B(not A, pa) * B(not Z, qn) * B(Z, qa) * B(not Zp, qpn) * B(Zp, qpa), "1"),
        ("W5(z): [1]I+n . [x]tree z", "L", lambda I, A, Z, Zp: not A and Z, lambda I: (U(I, n), one), lambda J: ((J - {z, n}) | {a}, x),
         lambda A, Z, Zp: B(Zp, qpn), "x"),
        ("W5(z'): [1]I+n . [x]tree z'", "L", lambda I, A, Z, Zp: not A and Zp, lambda I: (U(I, n), one), lambda J: ((J - {zp, n}) | {a}, x),
         lambda A, Z, Zp: B(Z, qn), "x"),
        ("W6(z): [x]I+n . [x]tree z", "L", lambda I, A, Z, Zp: not A and Z, lambda I: (U(I, n), x), lambda J: ((J - {z, n}) | {a}, x),
         lambda A, Z, Zp: B(not Zp, qpn) * B(Zp, qpa), "1"),
        ("W6(z'): [x]I+n . [x]tree z'", "L", lambda I, A, Z, Zp: not A and Zp, lambda I: (U(I, n), x), lambda J: ((J - {zp, n}) | {a}, x),
         lambda A, Z, Zp: B(not Z, qn) * B(Z, qa), "1"),
        ("R1 . [1]low n", "L", lambda I, A, Z, Zp: A and not Z, lambda I: ((I - {a}) | {z, n}, x), lambda J: (J - {n}, one),
         lambda A, Z, Zp: B(Zp, qpa), "x"),
        ("R1 . [x]low n", "L", lambda I, A, Z, Zp: A and not Z, lambda I: ((I - {a}) | {z, n}, x), lambda J: (J - {n}, x),
         lambda A, Z, Zp: B(Zp, qpa) * B(not Zp, qpn), "1"),
        ("R1 . [x]tree z", "L", lambda I, A, Z, Zp: A and not Z, lambda I: ((I - {a}) | {z, n}, x), lambda J: ((J - {z, n}) | {a}, x),
         lambda A, Z, Zp: B(not Zp, qpn) * B(Zp, qpa), "1"),
        ("R1 . [x]tree z'", "L", lambda I, A, Z, Zp: A and not Z and Zp, lambda I: ((I - {a}) | {z, n}, x), lambda J: ((J - {zp, n}) | {a}, x),
         lambda A, Z, Zp: 1, "1"),
        # returns and cross terms of Rule D
        ("Y_a . L_a", "L", lambda I, A, Z, Zp: not A, lambda I: (U(I, a), one), lambda J: (J - {a}, one), lambda A, Z, Zp: pa, "1"),
        ("L_a . Y_a", "L", lambda I, A, Z, Zp: A, lambda I: (L(I, a), one), lambda J: (J | {a}, one), lambda A, Z, Zp: pa, "1"),
        ("Y_z . L_z", "L", lambda I, A, Z, Zp: not Z, lambda I: (U(I, z), one), lambda J: (J - {z}, one), lambda A, Z, Zp: qa, "1"),
        ("L_z . Y_z", "L", lambda I, A, Z, Zp: Z, lambda I: (L(I, z), one), lambda J: (J | {z}, one), lambda A, Z, Zp: qa, "1"),
        ("B3 . L_z", "L", lambda I, A, Z, Zp: not A and not Z, lambda I: (U(I, z), x), lambda J: (J - {z}, one), lambda A, Z, Zp: 1, "x"),
        ("L_z . B3", "L", lambda I, A, Z, Zp: not A and Z, lambda I: (L(I, z), one), lambda J: (J | {z}, x), lambda A, Z, Zp: qa, "x"),
        ("B4 . L_a", "L", lambda I, A, Z, Zp: not A, lambda I: (U(I, a), x), lambda J: (J - {a}, one), lambda A, Z, Zp: pn, "x"),
        ("L_a . B4", "L", lambda I, A, Z, Zp: A, lambda I: (L(I, a), one), lambda J: (J | {a}, x), lambda A, Z, Zp: 1, "x"),
        ("B4 . L_z", "L", lambda I, A, Z, Zp: not A and Z, lambda I: (U(I, a), x), lambda J: (J - {z}, one), lambda A, Z, Zp: 1, "x"),
        ("B4 . L_z'", "L", lambda I, A, Z, Zp: not A and Zp, lambda I: (U(I, a), x), lambda J: (J - {zp}, one), lambda A, Z, Zp: 1, "x"),
        ("L_z . B4", "L", lambda I, A, Z, Zp: not A and Z, lambda I: (L(I, z), one), lambda J: (J | {a}, x), lambda A, Z, Zp: qa, "x"),
        ("L_z' . B4", "L", lambda I, A, Z, Zp: not A and Zp, lambda I: (L(I, zp), one), lambda J: (J | {a}, x), lambda A, Z, Zp: qpa, "x"),
        ("N4 . L_j, L_j . N4 (j=z)", "L", lambda I, A, Z, Zp: not A and Z, lambda I: (U(I, a), one), lambda J: (J - {z}, one), lambda A, Z, Zp: 1, "1"),
        ("L_z . N4", "L", lambda I, A, Z, Zp: not A and Z, lambda I: (L(I, z), one), lambda J: (J | {a}, one), lambda A, Z, Zp: 1, "1"),
        ("B3 . L_z'", "L", lambda I, A, Z, Zp: not A and not Z and Zp, lambda I: (U(I, z), x), lambda J: (J - {zp}, one), lambda A, Z, Zp: 1, "x"),
        ("L_z' . B3", "L", lambda I, A, Z, Zp: not A and not Z and Zp, lambda I: (L(I, zp), one), lambda J: (J | {z}, x), lambda A, Z, Zp: qpa, "x"),
        ("L_a . B3", "L", lambda I, A, Z, Zp: A and not Z, lambda I: (L(I, a), one), lambda J: (J | {z}, x), lambda A, Z, Zp: 1, "x"),
        ("L_a . N3", "L", lambda I, A, Z, Zp: A and not Z, lambda I: (L(I, a), one), lambda J: (J | {z}, one), lambda A, Z, Zp: 1, "1"),
        ("Y_z . L_a", "L", lambda I, A, Z, Zp: A and not Z, lambda I: (U(I, z), one), lambda J: (J - {a}, one), lambda A, Z, Zp: 1, "1"),
        # C_R side
        ("V2: [1]low n . [x]I+n", "R", lambda I, A, Z, Zp: True, lambda I: (I - {n}, one), lambda J: (J | {n}, x),
         lambda A, Z, Zp: B(A, pn) * B(not Z, qn) * B(not Zp, qpn), "x"),
        ("V3: [x]low n . [1]I+n", "R", lambda I, A, Z, Zp: True, lambda I: (I - {n}, x), lambda J: (J | {n}, one),
         lambda A, Z, Zp: B(A, pa) * B(not Z, qa) * B(not Zp, qpa), "x"),
        ("V4: [x]low n . [x]I+n", "R", lambda I, A, Z, Zp: True, lambda I: (I - {n}, x), lambda J: (J | {n}, x),
         lambda A, Z, Zp: B(not A, pn) * B(A, pa) * B(Z, qn) * B(not Z, qa) * B(Zp, qpn) * B(not Zp, qpa), "1"),
        ("V5(z): [x]tree z . [1]I+n", "R", lambda I, A, Z, Zp: not A and Z, lambda I: ((I - {z, n}) | {a}, x), lambda J: (J | {n}, one),
         lambda A, Z, Zp: B(not Zp, qpa), "x"),
        ("V5(z'): [x]tree z' . [1]I+n", "R", lambda I, A, Z, Zp: not A and Zp, lambda I: ((I - {zp, n}) | {a}, x), lambda J: (J | {n}, one),
         lambda A, Z, Zp: B(not Z, qa), "x"),
        ("V6(z): [x]tree z . [x]I+n", "R", lambda I, A, Z, Zp: not A and Z, lambda I: ((I - {z, n}) | {a}, x), lambda J: (J | {n}, x),
         lambda A, Z, Zp: B(Zp, qpn) * B(not Zp, qpa), "1"),
        ("V6(z'): [x]tree z' . [x]I+n", "R", lambda I, A, Z, Zp: not A and Zp, lambda I: ((I - {zp, n}) | {a}, x), lambda J: (J | {n}, x),
         lambda A, Z, Zp: B(Z, qn) * B(not Z, qa), "1"),
        ("[1]low n . R1", "R", lambda I, A, Z, Zp: A and not Z, lambda I: (I - {n}, one), lambda J: ((J - {a}) | {z, n}, x),
         lambda A, Z, Zp: B(not Zp, qpn), "x"),
        ("[x]low n . R1", "R", lambda I, A, Z, Zp: A and not Z, lambda I: (I - {n}, x), lambda J: ((J - {a}) | {z, n}, x),
         lambda A, Z, Zp: B(Zp, qpn) * B(not Zp, qpa), "1"),
        ("[x]tree z . R1", "R", lambda I, A, Z, Zp: not A and Z, lambda I: ((I - {z, n}) | {a}, x), lambda J: ((J - {a}) | {z, n}, x),
         lambda A, Z, Zp: B(Zp, qpn) * B(not Zp, qpa), "1"),
        ("[x]tree z' . R1", "R", lambda I, A, Z, Zp: not A and not Z and Zp, lambda I: ((I - {zp, n}) | {a}, x), lambda J: ((J - {a}) | {z, n}, x),
         lambda A, Z, Zp: 1, "1"),
        ("X3[x] . L_a", "R", lambda I, A, Z, Zp: not A, lambda I: (U(I, a), x), lambda J: (J - {a}, one), lambda A, Z, Zp: 1, "x"),
        ("L_a . X3[x]", "R", lambda I, A, Z, Zp: A, lambda I: (L(I, a), one), lambda J: (J | {a}, x), lambda A, Z, Zp: pa, "x"),
        ("X4[x] . L_z", "R", lambda I, A, Z, Zp: A and not Z, lambda I: (U(I, z), x), lambda J: (J - {z}, one), lambda A, Z, Zp: qn, "x"),
        ("L_z . X4[x]", "R", lambda I, A, Z, Zp: A and Z, lambda I: (L(I, z), one), lambda J: (J | {z}, x), lambda A, Z, Zp: 1, "x"),
        ("X3[x] . L_z", "R", lambda I, A, Z, Zp: not A and Z, lambda I: (U(I, a), x), lambda J: (J - {z}, one), lambda A, Z, Zp: qn, "x"),
        ("X3[x] . L_z'", "R", lambda I, A, Z, Zp: not A and Zp, lambda I: (U(I, a), x), lambda J: (J - {zp}, one), lambda A, Z, Zp: qpn, "x"),
        ("L_z . X3[x]", "R", lambda I, A, Z, Zp: not A and Z, lambda I: (L(I, z), one), lambda J: (J | {a}, x), lambda A, Z, Zp: 1, "x"),
        ("L_z' . X3[x]", "R", lambda I, A, Z, Zp: not A and Zp, lambda I: (L(I, zp), one), lambda J: (J | {a}, x), lambda A, Z, Zp: 1, "x"),
        ("X4[x] . L_a", "R", lambda I, A, Z, Zp: A and not Z, lambda I: (U(I, z), x), lambda J: (J - {a}, one), lambda A, Z, Zp: 1, "x"),
        ("X4[x] . L_z'", "R", lambda I, A, Z, Zp: A and not Z and Zp, lambda I: (U(I, z), x), lambda J: (J - {zp}, one), lambda A, Z, Zp: qpn, "x"),
        ("L_z' . X4[x]", "R", lambda I, A, Z, Zp: A and not Z and Zp, lambda I: (L(I, zp), one), lambda J: (J | {z}, x), lambda A, Z, Zp: 1, "x"),
        ("Y_a . L_a (C_R)", "R", lambda I, A, Z, Zp: not A, lambda I: (U(I, a), one), lambda J: (J - {a}, one), lambda A, Z, Zp: pa, "1"),
        ("Y_z . L_z (C_R)", "R", lambda I, A, Z, Zp: not Z, lambda I: (U(I, z), one), lambda J: (J - {z}, one), lambda A, Z, Zp: qa, "1"),
        # Z = e h composites (C_R source, C_L target)
        ("[1]low n . Y_s (s=a)", "R", lambda I, A, Z, Zp: not A, lambda I: (I - {n}, one), lambda J: (J | {a}, one), lambda A, Z, Zp: 1, "1"),
        ("[x]low n . Y_a", "R", lambda I, A, Z, Zp: not A, lambda I: (I - {n}, x), lambda J: (J | {a}, one), lambda A, Z, Zp: pn, "x"),
        ("[1]low n . Y_z", "R", lambda I, A, Z, Zp: not Z, lambda I: (I - {n}, one), lambda J: (J | {z}, one), lambda A, Z, Zp: 1, "1"),
        ("[x]low n . Y_z", "R", lambda I, A, Z, Zp: not Z, lambda I: (I - {n}, x), lambda J: (J | {z}, one), lambda A, Z, Zp: 1, "x"),
        ("[1]low n . B3", "R", lambda I, A, Z, Zp: not A and not Z, lambda I: (I - {n}, one), lambda J: (J | {z}, x),
         lambda A, Z, Zp: r2 * B(not Zp, qpn), "x"),
        ("[x]low n . B3", "R", lambda I, A, Z, Zp: not A and not Z, lambda I: (I - {n}, x), lambda J: (J | {z}, x),
         lambda A, Z, Zp: B(not Zp, qpa), "1"),
        ("[1]low n . B4", "R", lambda I, A, Z, Zp: not A, lambda I: (I - {n}, one), lambda J: (J | {a}, x),
         lambda A, Z, Zp: r2 * pn * B(not Z, qn) * B(not Zp, qpn), "x"),
        ("[x]low n . B4", "R", lambda I, A, Z, Zp: not A, lambda I: (I - {n}, x), lambda J: (J | {a}, x),
         lambda A, Z, Zp: B(not Z, qa) * B(not Zp, qpa), "1"),
        ("[x]tree z . Y_z", "R", lambda I, A, Z, Zp: not A and Z, lambda I: ((I - {z, n}) | {a}, x), lambda J: (J | {z}, one), lambda A, Z, Zp: 1, "x"),
        ("[x]tree z' . Y_z", "R", lambda I, A, Z, Zp: not A and not Z and Zp, lambda I: ((I - {zp, n}) | {a}, x), lambda J: (J | {z}, one), lambda A, Z, Zp: 1, "x"),
        ("Y_a . [1]low n", "R", lambda I, A, Z, Zp: not A, lambda I: (U(I, a), one), lambda J: (J - {n}, one), lambda A, Z, Zp: 1, "1"),
        ("Y_a . [x]low n", "R", lambda I, A, Z, Zp: not A, lambda I: (U(I, a), one), lambda J: (J - {n}, x), lambda A, Z, Zp: pa, "x"),
        ("Y_z . [1]low n", "R", lambda I, A, Z, Zp: not Z, lambda I: (U(I, z), one), lambda J: (J - {n}, one), lambda A, Z, Zp: 1, "1"),
        ("Y_z . [x]low n", "R", lambda I, A, Z, Zp: not Z, lambda I: (U(I, z), one), lambda J: (J - {n}, x), lambda A, Z, Zp: 1, "x"),
        ("Y_z . [x]tree z", "R", lambda I, A, Z, Zp: not A and not Z, lambda I: (U(I, z), one), lambda J: ((J - {z, n}) | {a}, x), lambda A, Z, Zp: 1, "x"),
        ("Y_z . [x]tree z'", "R", lambda I, A, Z, Zp: not A and not Z and Zp, lambda I: (U(I, z), one), lambda J: ((J - {zp, n}) | {a}, x), lambda A, Z, Zp: 1, "x"),
        ("X3[x] . [1]low n", "R", lambda I, A, Z, Zp: not A, lambda I: (U(I, a), x), lambda J: (J - {n}, one),
         lambda A, Z, Zp: r2 * pa * B(Z, qa) * B(Zp, qpa), "x"),
        ("X3[x] . [x]low n", "R", lambda I, A, Z, Zp: not A, lambda I: (U(I, a), x), lambda J: (J - {n}, x),
         lambda A, Z, Zp: B(Z, qa) * B(Zp, qpa), "1"),
        ("X4[x] . [1]low n", "R", lambda I, A, Z, Zp: A and not Z, lambda I: (U(I, z), x), lambda J: (J - {n}, one),
         lambda A, Z, Zp: r2 * B(Zp, qpa), "x"),
        ("X4[x] . [x]low n", "R", lambda I, A, Z, Zp: A and not Z, lambda I: (U(I, z), x), lambda J: (J - {n}, x),
         lambda A, Z, Zp: B(Zp, qpa), "1"),
    ]
    return rows


def run(ct, red, word):
    t0 = time.time()
    E = EN.Engine(ct, red, word)
    rows = table(E)
    bad, used = [], 0
    for (name, side, cond, first, second, Wexp, texp) in rows:
        srcs = E.CL() if side == "L" else E.CR()
        for I in srcs:
            A, Z, Zp = E.a in I, E.z in I, E.zp in I
            if not cond(I, A, Z, Zp):
                continue
            used += 1
            J, tau = first(I)
            K, rho = second(J)
            s0, s1 = E.pos(I, E.one), E.pos(J, tau)
            rt = E.compose_tau(rho, tau)
            s2 = E.pos(K, rt)
            W = E.weight(s0, s1, s2)
            ok = (E.Rg(W) - E.Rg(Wexp(A, Z, Zp))) == 0 and ((rt == E.one) == (texp == "1"))
            if not ok:
                bad.append((name, sorted(I), W, Wexp(A, Z, Zp), "1" if rt == E.one else "x"))
    log("  WTABLE %s red %d: %d table rows, %d (row, source) instances, %d mismatches %s [%.0fs]"
        % ("".join(map(str, word)), red, len(rows), used, len(bad), "OK" if not bad else bad[:3], time.time() - t0))
    return not bad


if __name__ == "__main__":
    for spec in sys.argv[1:]:
        t, rk, red, w = spec.split(",")
        run([t, int(rk)], int(red), [int(ch) for ch in w])
