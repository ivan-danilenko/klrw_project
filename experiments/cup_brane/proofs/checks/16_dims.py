"""
16 -- Task A: dimensions of the spaces that decide what is forced in the one-stack problems
(complete homogeneous ansatz: klrw basis braids x all monomials of the degree, 06_lib.Setup.basis).

For a stack word w (last slot m), C_L, C_R, d_L, d_R as in 14 section 0.  For a homological shift s and a degree
offset o let Hom^s_o(A, B) = maps A -> B with components I -> K, |K| = |I| + s (A, B in {C_L, C_R}), of degree o.
  * R-space:  Z_R = {R in Hom^1_o(C_L, C_R) : d_L R + R d_R = 0},  B_R = {d_L k - k d_R : k in Hom^2_o(C_L, C_R)};
              o = o_R = degree of the division edge (deg Psi - N deg(dot)).            -> dim Z_R / B_R
  * H-space:  Z_H = {X in Hom^1_o(C_L, C_L) : [d_L, X] = 0},  B_H = {[d_L, K] : K in Hom^2_o(C_L, C_L)},
              o = o_R + deg(M) for the normalisation monomial M (the ambiguity of H^Y; C_R likewise for H^X).
  * End-space: Z_0 = {Y in Hom^0_o(C_L, C_L) : [d_L, Y] = 0} mod B_0 = {[d_L, K] : K in Hom^1_o}, o = o_R + deg(M)
              (the classes that R F could have).

    python3 16_dims.py TYPE RANK RED WORD [M=<monomial>] [which=R,H,HX,E]
"""
import os
import sys
import time
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L6 = importlib.import_module("06_lib")
O14 = importlib.import_module("14_onestack")
log = O14.log


def coords(el):
    out = {}
    for braid, coeff in el:
        for exp, c in coeff.iterator_exp_coeff():
            out[(braid.left_state(), braid.right_state(), braid.word(), exp)] = c
    return out


class HomSpace:
    def __init__(self, O, A, B, s, offset):
        """A, B: lists of vertices (sources, targets); components I -> K with |K| = |I| + s"""
        S = O.S
        self.O, self.vars = O, []
        Bset = set(B)
        for I in A:
            for K in B:
                if len(K) != len(I) + s:
                    continue
                deg = S.deg(I) - S.deg(K) + offset
                for b in S.basis(I, K, deg):
                    self.vars.append((I, K, b))
        self.n = len(self.vars)


def operator_matrix(O, H, dsrc, dtgt, sign):
    """columns: images of the basis maps of H under X -> dsrc X + sign * X dtgt (first-then);
    dsrc(I) = dict I' -> el for the differential on the source complex *into* I is needed, so we use:
    (dsrc X)(I'' -> K) = sum_{I} dsrc(I'' -> I) X(I -> K); we precompute predecessors."""
    from sage.matrix.constructor import matrix
    from sage.rings.rational_field import QQ
    pred = defaultdict(list)          # I -> list of (I'', el) with dsrc(I'' -> I) = el
    sources = {I for (I, K, b) in H.vars}
    allI = set(sources)
    for I2 in O.CL() + O.CR():
        for I, el in dsrc(I2).items():
            if I in allI:
                pred[I].append((I2, el))
    rows = {}
    cols = []
    for (I, K, b) in H.vars:
        img = defaultdict(lambda: O.zero)
        for I2, el in pred[I]:
            img[(I2, K)] += el * b
        for K2, el in dtgt(K).items():
            img[(I, K2)] += sign * (b * el)
        col = {}
        for comp, x in img.items():
            for key, c in coords(x).items():
                kk = (comp, key)
                if kk not in rows:
                    rows[kk] = len(rows)
                col[rows[kk]] = c
        cols.append(col)
    M = matrix(QQ, max(len(rows), 1), max(len(cols), 1), sparse=True)
    for j, col in enumerate(cols):
        for i, c in col.items():
            M[i, j] = c
    return M, rows


def rank_of(M):
    return M.rank()


def offsets(O, M=None):
    S = O.S
    m = O.m
    I0 = frozenset()
    psi0 = O.Psi(I0)[I0 | {m}]
    off_psi = psi0.degree(check_if_homogeneous=True) - (S.deg(I0) - S.deg(I0 | {m}))
    if O.same:
        dz = (O.zeta(I0) * O.eI(I0)).degree(check_if_homogeneous=True)
        o_R = off_psi - dz
    else:
        o_R = off_psi
    if M is not None:
        dM = (S.D(M) * O.eI(I0)).degree(check_if_homogeneous=True)
        return o_R, o_R + dM
    return o_R, o_R


def ext_dim(O, A, B, s, offset, dA, dB, signs=(1, 1), label=""):
    """dim of {X in Hom^s(A,B) : dA X + signs[0] X dB = 0} / {dA K + signs[1] K dB : K in Hom^{s+1}}"""
    t0 = time.time()
    H1 = HomSpace(O, A, B, s, offset)
    H2 = HomSpace(O, A, B, s + 1, offset)
    M1, _ = operator_matrix(O, H1, dA, dB, signs[0])
    M2, rows2 = operator_matrix(O, H2, dA, dB, signs[1])
    z = H1.n - (rank_of(M1) if H1.n else 0)
    bnd = rank_of(M2) if H2.n else 0
    log("  %s: shift %d offset %s: |Hom^s| = %d, dim Z = %d, |Hom^{s+1}| = %d, dim B = %d, dim Z/B = %d [%.1fs]" % (
        label, s, offset, H1.n, z, H2.n, bnd, z - bnd, time.time() - t0))
    return z - bnd, z, bnd, H1.n, H2.n


def main(ct, red, word, M=None, which=("R", "H", "HX", "E")):
    O = O14.OneStack(ct, red, word)
    o_R, o_H = offsets(O, M)
    log("word %s red %d (N = %d): o_R = %s, o_H = %s (M = %s)" % ("".join(map(str, word)), red, len(O.same), o_R, o_H, M))
    CL, CR = O.CL(), O.CR()
    dL = lambda I: O.dL(I) if O.m not in I else {}
    dR = lambda I: O.dR(I) if O.m in I else {}
    out = {}
    if "R" in which:
        out["R"] = ext_dim(O, CL, CR, 1, o_R, dL, dR, (1, -1), "R: C_L -> C_R anti-chain mod d_L k - k d_R")
    if "H" in which:
        out["H"] = ext_dim(O, CL, CL, 1, o_H, dL, dL, (1, 1), "H^Y ambiguity: H^1(End C_L)")
    if "HX" in which:
        out["HX"] = ext_dim(O, CR, CR, 1, o_H, dR, dR, (1, 1), "H^X ambiguity: H^1(End C_R)")
    if "E" in which:
        out["E"] = ext_dim(O, CL, CL, 0, o_H, dL, dL, (1, 1), "End^0(C_L) classes at the degree of M R F")
    return out


if __name__ == "__main__":
    ct = [sys.argv[1], int(sys.argv[2])]
    red = int(sys.argv[3])
    word = [int(ch) for ch in sys.argv[4]]
    M = None
    which = ("R", "H", "HX", "E")
    for a in sys.argv[5:]:
        if a.startswith("M="):
            M = a[2:]
        if a.startswith("which="):
            which = tuple(a[6:].split(","))
    main(ct, red, word, M, which)
