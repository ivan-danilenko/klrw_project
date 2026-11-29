"""
19 -- Lemma 2.5 (the dictionary) of proofs/19_div_star_F1.md, checked in the KLRW algebra at every source:
the klrw basis braids with one crossing of the two strands of colour c, expressed through brackets (06 section 6.1):

 (Psi) I in C_L:            zeta' beta(I->I+n; 1)  = [1]_{I->I+n} + r [x]_{I->I+n}
 (Phi) I in C_R:            zeta  beta(I->I-n; 1)  = [1]_{I->I-n} + r [x]_{I->I-n}
 (D3)  I in C_L, a,z not in I: zeta' beta(I->I+z; x) = [x] + r q(n,z')^{1-Z'} [1]          (targets I+z)
 (D4)  I in C_L, a not in I:   zeta' beta(I->I+a; x) = [x] + r q(n,z)^{1-Z} q(n,z')^{1-Z'} [1]  (targets I+a)
 (X3)  I in C_R, a not in I:   zeta  beta(I->I+a; x) = [x] + r q(a,z)^{Z} q(a,z')^{Z'} [1]
 (X4)  I in C_R, a in I, z not in I: zeta beta(I->I+z; x) = [x] + r q(a,z')^{Z'} [1]
(zeta' = x_n - x_a, zeta = x_a - x_n, labelled dots at the source; Z = [z in I], Z' = [z' in I].)
Negative control: the bigon factor omitted (where it is not 1) must fail.
    sage -python 19_dict.py TYPE,RANK,RED,WORD ...
"""
import sys, os, time, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L19 = importlib.import_module("19_lib")
log = L19.log


def check(W):
    a, z, zp, n = W.a, W.z, W.zp, W.n
    q = W.q
    bad, neg, tot, negtot = {}, {}, {}, {}

    def test(name, I, J, sigma_cross, lhs_scal, bigon):
        el = W.basis(I, J, sigma_cross)
        lhs = W.dotI(lhs_scal, I) * el
        other = W.one if sigma_cross == W.x else W.x
        rhs_main = W.br(I, J, W.x if sigma_cross == W.one and False else (W.one if sigma_cross == W.one else W.x))
        # bracket of the crossing bijection and of the non-crossing one
        Bc = W.br(I, J, sigma_cross)
        Bn = W.br(I, J, other)
        rhs = Bc + W.r * W.dotI(bigon, I) * Bn
        tot[name] = tot.get(name, 0) + 1
        if (lhs - rhs) != 0:
            bad[name] = bad.get(name, 0) + 1
        if bigon != 1:
            negtot[name] = negtot.get(name, 0) + 1
            if (lhs - (Bc + W.r * Bn)) != 0:
                neg[name] = neg.get(name, 0) + 1

    zetap = W.B.X[n] - W.B.X[a]
    zeta = -zetap
    for I in W.CL():
        Z, Zp = z in I, zp in I
        test("Psi", I, I | {n}, W.one, zetap, 1)
        if a not in I and z not in I:
            test("D3", I, I | {z}, W.x, zetap, 1 if Zp else q(n, zp))
        if a not in I:
            test("D4", I, I | {a}, W.x, zetap, (1 if Z else q(n, z)) * (1 if Zp else q(n, zp)))
    for I in W.CR():
        Z, Zp = z in I, zp in I
        test("Phi", I, I - {n}, W.one, zeta, 1)
        if a not in I:
            test("X3", I, I | {a}, W.x, zeta, (q(a, z) if Z else 1) * (q(a, zp) if Zp else 1))
        if a in I and z not in I:
            test("X4", I, I | {z}, W.x, zeta, q(a, zp) if Zp else 1)
    return bad, neg, tot, negtot


def main(ct, red, word):
    t0 = time.time()
    W = L19.F1(ct, red, word, reference=False)
    bad, neg, tot, negtot = check(W)
    ok = not bad
    s = "; ".join("%s %d/%d" % (k, bad.get(k, 0), tot[k]) for k in ("Psi", "Phi", "D3", "D4", "X3", "X4") if k in tot)
    sn = "; ".join("%s %d/%d" % (k, neg.get(k, 0), negtot[k]) for k in negtot)
    log("  %s red %d: dictionary failures [%s]  %s | control (bigon factor dropped) fails at [%s] [%.0fs]"
        % ("".join(map(str, word)), red, s, "OK" if ok else "FAIL", sn, time.time() - t0))
    return ok


if __name__ == "__main__":
    for spec in sys.argv[1:]:
        t, rk, red, w = spec.split(",")
        main([t, int(rk)], int(red), [int(ch) for ch in w])
