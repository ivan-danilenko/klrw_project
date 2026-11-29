"""
18 -- Lemma L1 (exact rightward division, one twin, free linker) and the ingredients of its proof.

For a stack word w = w'.m with every colour at most twice and N = 1 (twin a), for every linker z:
  (a) Psi + r_c X == 0 mod zeta'                              (X = hand-over [(a m)]_{I -> I+m})
  (b) kappa (klrw basis braid) == kappa (bracket)              (no equal-colour crossing)
  (c) Koszul, intertwiner prefix:  [d_Phi', Y_z] = P_z * id    on C_L and on C_R
  (d) intertwiner world:  X - d_PhiL kappa + kappa d_PhiR == 0 mod zeta'
  (e) transfer:  (1 x G') kappa == kappa (G' x 1)   exactly (and mod zeta')
  (f) tree world: Psi - d_L k + k d_R == 0 mod zeta',  R := quotient is an anti-chain map
Negative controls: (f) with the sign of k flipped at the empty vertex; (d), (f) with a non-free linker.

    sage -python 18_l1.py TYPE RANK RED WORD
    sage -python 18_l1.py case TYPE RANK NODE [maxlen]
"""
import os, sys, time, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L18 = importlib.import_module("18_lib")
L6 = importlib.import_module("06_lib")
log = L18.log


def bracket_comm(O, A, Y, B, I):
    """A Y + Y B at I (first-then): the Koszul commutator of the homotopy Y with the differential."""
    return O.add(O.compose(A, Y, I), O.compose(Y, B, I))


def check_word(ct, red, word, quick=False):
    t0 = time.time()
    O = L18.Stack(ct, red, word)
    S, m = O.S, O.m
    if not O.mult2 or len(O.same) != 1:
        return None
    (a,) = O.same
    c = O.c
    rc = S.r(c)
    zs = O.linkers()
    free = [z for z in zs if O.is_free(z)]
    res = {"word": "".join(map(str, word)), "red": red, "a": a, "linkers": zs, "free": free}
    CL, CR = O.CL(), O.CR()
    # (a)
    bad_a = 0
    for I in CL:
        row = O.add(O.Psi(I), O.scal(rc, O.X(I)))
        if not L18.is_zero_mod(row, O.zetap(I)):
            bad_a += 1
    res["a_Psi=-rX"] = bad_a
    out_z = {}
    for z in zs:
        r = {}
        kap = O.kappa(z)
        kapb = O.kappa(z, use_bracket=True)
        r["b_basis=bracket"] = sum(1 for I in CL if O.add(kap(I), kapb(I), coeffs=[1, -1]))
        # (c) Koszul in the intertwiner prefix world
        if O.is_free(z):
            badc = 0
            for side, verts, dP in (("L", CL, O.dPhiL), ("R", CR, O.dPhiR)):
                Yz = O.Y(z, side)
                for I in verts:
                    row = bracket_comm(O, dP, Yz, dP, I)
                    target = {I: O.Pz(z, I) * S.eI(I)}
                    if O.add(row, target, coeffs=[1, -1]):
                        badc += 1
            r["c_Koszul"] = badc
        # (d) intertwiner world identity mod zeta'
        badd = 0
        for I in CL:
            row = O.add(O.X(I), O.compose(O.dPhiL, kap, I), O.compose(kap, O.dPhiR, I), coeffs=[1, -1, 1])
            if not L18.is_zero_mod(row, O.zetap(I)):
                badd += 1
        r["d_Phi_world"] = badd
        # (e) transfer through G'
        bade, bade_mod = 0, 0
        for I in CL:
            row = O.add(O.compose(O.Gp, kap, I), O.compose(kap, O.Gp, I), coeffs=[1, -1])
            if row:
                bade += 1
                if not L18.is_zero_mod(row, O.zetap(I)):
                    bade_mod += 1
        r["e_transfer_exact"] = bade
        r["e_transfer_mod"] = bade_mod
        # (f) tree world
        kk = O.k(z)
        badf, Rrows = 0, {}
        for I in CL:
            num = O.add(O.Psi(I), O.compose(O.dL, kk, I), O.compose(kk, O.dR, I), coeffs=[1, -1, 1])
            q, nb = L18.divide_row(num, O.zetap(I))
            if nb:
                badf += 1
            Rrows[I] = q
        r["f_tree_div"] = badf
        if badf == 0 and not quick:
            Rf = lambda I: Rrows[I]
            r["f_R_antichain"] = sum(1 for I in CL if O.add(O.compose(O.dL, Rf, I), O.compose(Rf, O.dR, I)))
        # negative control: sign of k flipped at the empty vertex
        def kneg(I, kk=kk):
            row = kk(I)
            return {K: -v for K, v in row.items()} if len(I) == 0 else row
        neg = 0
        for I in CL:
            num = O.add(O.Psi(I), O.compose(O.dL, kneg, I), O.compose(kneg, O.dR, I), coeffs=[1, -1, 1])
            if not L18.is_zero_mod(num, O.zetap(I)):
                neg += 1
        r["negctrl_sign"] = neg
        out_z[z] = r
    res["z"] = out_z
    res["time"] = round(time.time() - t0, 1)
    return res


def fmt(res):
    s = "  %s red %d a=%d linkers=%s free=%s (a)%d" % (res["word"], res["red"], res["a"], res["linkers"], res["free"], res["a_Psi=-rX"])
    for z, r in res["z"].items():
        s += "\n     z=%d%s: %s" % (z, "(free)" if z in res["free"] else "(not free)", r)
    return s + "  [%.1fs]" % res["time"]


def run_case(t, rank, node, maxlen=99):
    WD = importlib.import_module("14_words")
    P, steps = WD.step_words(t, rank, node)
    seen = set()
    for r in steps:
        for side, wd, red in (("R", r["rword"], r["kR"]), ("L", r["lword"], r["kL"])):
            if (wd, red) in seen or len(wd) > maxlen:
                continue
            seen.add((wd, red))
            word = [int(ch) for ch in wd]
            N = sum(1 for x in word[:-1] if x == word[-1])
            if N != 1:
                continue
            res = check_word([t, rank], red, word)
            if res is None:
                log("  %s: not (M2)" % wd)
                continue
            log("step %d side %s" % (r["step"], side))
            log(fmt(res))


if __name__ == "__main__":
    if sys.argv[1] == "case":
        ml = int(sys.argv[5]) if len(sys.argv) > 5 else 99
        log("case %s %s %s (maxlen %d)" % (sys.argv[2], sys.argv[3], sys.argv[4], ml))
        run_case(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), ml)
    else:
        ct = [sys.argv[1], int(sys.argv[2])]
        res = check_word(ct, int(sys.argv[3]), [int(ch) for ch in sys.argv[4]])
        log(fmt(res) if res else "not applicable")
