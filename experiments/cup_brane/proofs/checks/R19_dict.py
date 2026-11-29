"""
R19 -- direct KLRW checks of 19 Lemma 2.3 (closed forms of d_L, d_R, F) and of the dictionary 19 Lemma 2.5 (all six rows),
at every source of the given F1 word; controls: bigon factor dropped in each row; c_j with the opposite sign.
    sage -python R19_dict.py TYPE RANK RED WORD
"""
import sys, os, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RL = importlib.import_module("R19_lib")


def main(ct, red, word):
    W = RL.F1Word(ct, red, word)
    S, n, a, z, zp, r = W.S, W.n, W.a, W.z, W.zp, W.r
    t, tp = W.t, W.tp
    res = {}
    # Lemma 2.3 (a), (b)
    nbd = nbF = nbFc = 0
    for I in W.verts():
        d = W.d(I)
        closed = {}
        for j in sorted(I):
            if j == n:
                continue
            closed[I - {j}] = W.eps(I, j) * W.br(I, I - {j}, W.ID)
        if n in I:
            Fc = {I - {n}: W.beta(I, I - {n}, W.ID)}
            Fc2 = dict(Fc)
            if a not in I:
                for j, tj in ((z, t), (zp, tp)):
                    if j in I:
                        J = (I - {j, n}) | {a}
                        c = -r * tj * W.eps(I, a) * W.eps(I, j)
                        Fc[J] = Fc.get(J, W.zero()) + c * W.br(I, J, W.SW)
                        Fc2[J] = Fc2.get(J, W.zero()) - c * W.br(I, J, W.SW)
            dd = RL.restrict(d, lambda K: n not in K)
            nbF += bool(RL.add(W, (1, dd), (-1, Fc)))
            nbFc += bool(RL.add(W, (1, dd), (-1, Fc2)))
            dd = RL.restrict(d, lambda K: n in K)
        else:
            dd = d
        nbd += bool(RL.add(W, (1, dd), (-1, closed)))
    res["Lemma 2.3(a) d_L, d_R = sum eps_j [1]"] = nbd
    res["Lemma 2.3(b) F closed form"] = nbF
    res["CONTROL Lemma 2.3(b) with -c_j"] = nbFc
    # dictionary
    rows = {"Psi": 0, "Phi": 0, "D3": 0, "D4": 0, "X3": 0, "X4": 0}
    ctrl = dict(rows)
    for I in W.verts():
        A, Z, Zp = a in I, z in I, zp in I
        xn, xa = W.X(I, n), W.X(I, a)
        ze, zep = xa - xn, xn - xa
        qn, qa, qpn, qpa = W.q(I, n, z), W.q(I, a, z), W.q(I, n, zp), W.q(I, a, zp)
        cases = []
        if n not in I:
            cases.append(("Psi", zep, I | {n}, W.ID, S.D.one()))
            if not A and not Z:
                cases.append(("D3", zep, I | {z}, W.SW, qpn ** (1 - Zp)))
            if not A:
                cases.append(("D4", zep, I | {a}, W.SW, qn ** (1 - Z) * qpn ** (1 - Zp)))
        else:
            cases.append(("Phi", ze, I - {n}, W.ID, S.D.one()))
            if not A:
                cases.append(("X3", ze, I | {a}, W.SW, qa ** Z * qpa ** Zp))
            if A and not Z:
                cases.append(("X4", ze, I | {z}, W.SW, qpa ** Zp))
        for nm, pref, J, sig, wfac in cases:
            other = W.SW if sig == W.ID else W.ID
            lhs = pref * W.beta(I, J, sig)
            rhs = W.br(I, J, sig) + r * wfac * W.br(I, J, other)
            if not (lhs - rhs).is_zero():
                rows[nm] += 1
            if wfac != 1:
                rhs2 = W.br(I, J, sig) + r * W.br(I, J, other)
                if not (lhs - rhs2).is_zero():
                    ctrl[nm] += 1
    for k, v in rows.items():
        res["Lemma 2.5 (%s)" % k] = v
    for k, v in ctrl.items():
        res["CONTROL Lemma 2.5 (%s) bigon factor dropped" % k] = v
    print("word %s (%s red %d):" % ("".join(map(str, word)), "".join(map(str, ct)), red))
    for k, v in res.items():
        print("  %-48s failing sources: %d" % (k, v))


if __name__ == "__main__":
    t, rank, red, word = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), tuple(int(ch) for ch in sys.argv[4])
    main([t, rank], red, word)
