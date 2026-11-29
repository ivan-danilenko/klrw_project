"""
R18: (Div*) of 18 Prop. 3.6 / Prop. 4.3 by a complete homogeneous ansatz (own solver, 06_lib.ChainMapSystem only
for the assembly of the linear system).

For a one-twin word u = u'.n with the edge R of Thm 2.8 (free linker z) and h with (star):
  solve [D, k] = Q~ := Q + e h on the whole tree cube C(u) with the block C_L -> C_R of k equal to R, the other
  blocks (H^X on C_R, H^Y on C_L, c : C_R -> C_L) unknown, every klrw braid x every monomial of the degree.
  Variants: c = 0 forced (16's shape); controls: LR block 0, LR block -R, right side Q (no e h).
  Then Prop. 3.6(b): the three block equations are read off the solution and checked separately.

    sage -python R18_divstar.py TYPE RANK RED WORD [z]
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from R18_lib import One, log, fs, parse_word, L6  # noqa


def Qtilde(O, h, coeff_h=None):
    e = O.Qparts(frozenset())[2]
    ch = e if coeff_h is None else coeff_h

    def M(I):
        row = {frozenset(I): O.Qparts(I)[0] * O.S.eI(I)}
        if O.m in I and ch != 0:
            row = O.add((1, row), (ch, h(I)))
        return row
    return M


def solve_divstar(O, Rf, h, c_zero=False, rhs_map=None, verbose=True):
    """returns k (dict I -> dict J -> el) with [D, k] = rhs (default Q~) and LR block Rf, or None"""
    S, m = O.S, O.m
    rhs_map = Qtilde(O, h) if rhs_map is None else rhs_map
    degQ = (O.Qparts(frozenset())[0] * S.eI(frozenset())).degree(check_if_homogeneous=True)

    def allowed(I, J):
        if m not in I and m in J:
            return False                  # the LR block is fixed
        if c_zero and m in I and m not in J:
            return False
        return True
    t0 = time.time()
    sysm = L6.ChainMapSystem(S, S.d, S.d, S.deg, S.deg, hdeg=1, sgn=-1, shift=degQ, pairs=allowed)
    # right side: Q~ - [D, r]
    rr = lambda I: Rf.get(frozenset(I), {}) if m not in I else {}
    rhs = {}
    for I in O.V:
        row = O.add((1, rhs_map(I)), (-1, O.mul(O.d, rr, I)), (-1, O.mul(rr, O.d, I)))
        for K, el in row.items():
            rhs[(I, K)] = el
    M = sysm.matrix()
    b = sysm.rhs_vector(rhs)
    nrows = len(sysm.rows)
    if b.degree() < nrows:
        from sage.modules.free_module_element import vector
        from sage.rings.rational_field import QQ
        b = vector(QQ, list(b) + [0] * (nrows - b.degree()), sparse=True)
    if M.nrows() < nrows:
        M = sysm.matrix()
    if verbose:
        log("   system: %d unknowns, %d rows  (%.1fs)" % (len(sysm.vars), M.nrows(), time.time() - t0))
    try:
        x = M.solve_right(b)
    except ValueError:
        return None, len(sysm.vars)
    k = sysm.assemble(x)
    # add the LR block
    for I in O.CL:
        for K, el in rr(I).items():
            k.setdefault(I, {})
            k[I][K] = k[I].get(K, O.zero) + el
    return k, len(sysm.vars)


def check_blocks(O, k, h):
    """Prop. 3.6(b): read off H^X, H^Y, c and check the three equations separately; and [D,k] = Q~ directly"""
    m = O.m
    kf = lambda I: k.get(frozenset(I), {})
    HY = lambda I: {J: el for J, el in kf(I).items() if m not in J} if m not in I else {}
    HX = lambda I: {J: el for J, el in kf(I).items() if m in J} if m in I else {}
    cc = lambda I: {J: el for J, el in kf(I).items() if m not in J} if m in I else {}
    R = lambda I: {J: el for J, el in kf(I).items() if m in J} if m not in I else {}
    e = O.Qparts(frozenset())[2]
    bY = bX = bZ = bfull = 0
    for I in O.CL:
        row = O.add((1, O.mul(R, O.F, I)), (1, O.mul(O.dL, HY, I)), (1, O.mul(HY, O.dL, I)),
                    (-1, {frozenset(I): O.Qparts(I)[0] * O.S.eI(I)}))
        bY += bool(row)
    for I in O.CR:
        row = O.add((1, O.mul(O.F, R, I)), (1, O.mul(O.dR, HX, I)), (1, O.mul(HX, O.dR, I)),
                    (-1, {frozenset(I): O.Qparts(I)[0] * O.S.eI(I)}))
        bX += bool(row)
        row = O.add((1, O.mul(O.F, HY, I)), (1, O.mul(HX, O.F, I)), (1, O.mul(O.dR, cc, I)), (1, O.mul(cc, O.dL, I)),
                    (-e, h(I)))
        bZ += bool(row)
    Qt = Qtilde(O, h)
    for I in O.V:
        row = O.add((1, O.mul(O.d, kf, I)), (1, O.mul(kf, O.d, I)), (-1, Qt(I)))
        bfull += bool(row)
    ncomp = sum(1 for I in O.CR for J in cc(I))
    return dict(DivY=bY, DivX=bX, Z=bZ, full=bfull, c_components=ncomp)


def main(t, n, red, word, z=None):
    O = One([t, n], red, word)
    w = "".join(map(str, word))
    lk = [y for y in O.linkers() if O.is_free(y)]
    z = lk[0] if z is None else z
    h = O.h_F1() if not O.ppairs else O.h_H()
    st = O.star_defect(h)
    R, nd = O.edge(z)
    log("%s red %d: twin %d, free linker %d, prefix pairs %s, (star) fails %d, edge non-divisible %d"
        % (w, red, O.a, z, O.ppairs, len(st), len(nd)))
    out = {}
    for label, kw in [("full ansatz", {}), ("c = 0", dict(c_zero=True))]:
        k, nv = solve_divstar(O, R, h, **kw)
        if k is None:
            log("  (Div*) %-12s: NO solution (%d unknowns)" % (label, nv))
        else:
            res = check_blocks(O, k, h)
            log("  (Div*) %-12s: solution found (%d unknowns); block checks %s" % (label, nv, res))
            out[label] = k
    # controls
    zeroR = {}
    negR = {I: {K: -el for K, el in row.items()} for I, row in R.items()}
    for label, RR, rhs in [("NEG LR block 0", zeroR, None), ("NEG LR block -R", negR, None),
                           ("NEG rhs Q (no e h)", R, Qtilde(O, h, coeff_h=0))]:
        k, nv = solve_divstar(O, RR, h, rhs_map=rhs, verbose=False)
        log("  control %-20s: %s" % (label, "solvable (control FAILED)" if k is not None else "no solution (as expected)"))
    return O, R, h, out


if __name__ == "__main__":
    t, n, red = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    word = parse_word(sys.argv[4])
    z = int(sys.argv[5]) if len(sys.argv) > 5 else None
    main(t, n, red, word, z)
