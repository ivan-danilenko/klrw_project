"""
17 -- library for proofs/17_many_twins.md: the rightward edge R : C_L -> C_R of one stack word when the last slot m
has N >= 2 twins or no free linker (14 section 3.4, 16 section 5 item 1/2).

Complete homogeneous ansatz (06_lib.Setup.basis: every klrw basis braid x every monomial of the degree), over QQ:
  * edge_test(nu):   is there R in Hom^1(C_L, C_R) of degree o_R + deg(nu) with d_L R + R d_R = 0 and coefficient 1
                     on (nu * bare move  empty -> {m})?   (+ dim Z / B at that degree)
  * division(nu):    nu Psi = zeta' R + d_L k - k d_R  in the complete ansatz for (R, k)
  * bare(I):         the klrw basis braid of the identity bijection I -> I + m.
o_R = deg(Psi) - deg(zeta') (the degree offset of the bare reverse move, 16 Def. 1.1).
"""
import os
import sys
import time
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
T = importlib.import_module("16_lib")
L6 = importlib.import_module("06_lib")
DM = importlib.import_module("16_dims")
O14 = importlib.import_module("14_onestack")
log = T.log


def coords(el):
    out = {}
    for braid, coeff in el:
        for exp, c in coeff.iterator_exp_coeff():
            out[(braid.left_state(), braid.right_state(), braid.word(), exp)] = c
    return out


def wstr(word):
    return "".join(map(str, word))


class Stack:
    def __init__(self, ct, red, word):
        self.ct, self.red, self.word = list(ct), red, list(word)
        self.O = T.onestack(ct, red, word)
        self.B = T.Bigons(ct, red, word)
        O = self.O
        self.S = O.S
        self.m = O.m
        self.c = O.c
        self.same = list(O.same)
        self.N = len(self.same)
        S = self.S
        I0 = frozenset()
        self.I0 = I0
        self.Im = frozenset([self.m])
        psi0 = O.Psi(I0)[self.Im]
        self.off_psi = psi0.degree(check_if_homogeneous=True) - (S.deg(I0) - S.deg(self.Im))
        if self.same:
            dz = (O.zeta(I0) * O.eI(I0)).degree(check_if_homogeneous=True)
            self.o_R = self.off_psi - dz
        else:
            self.o_R = self.off_psi
        self._bare = {}

    # ------------------------------------------------------------------ basic pieces
    def mdeg(self, mono):
        """degree of a monomial in r, t, u (string or ring element)"""
        S = self.S
        return (S.D(mono) * S.eI(self.I0)).degree(check_if_homogeneous=True) - S.eI(self.I0).degree()

    def bare(self, I):
        I = frozenset(I)
        if I not in self._bare:
            sig = tuple(range(1, self.m + 1))
            self._bare[I] = self.S.term_element(I, I | {self.m}, sig)
        return self._bare[I]

    def bare_braid(self, I):
        (b, f), = list(self.bare(I))
        return b

    def CL(self):
        return self.O.CL()

    def CR(self):
        return self.O.CR()

    def dL(self, I):
        return self.O.dL(I) if self.m not in I else {}

    def dR(self, I):
        return self.O.dR(I) if self.m in I else {}

    # ------------------------------------------------------------------ the edge in the complete ansatz
    def edge_test(self, nu="1", dims=True, verbose=True, want_solution=True, extra_offset=None):
        """anti-chain R : C_L -> C_R of degree o_R + deg(nu) with coefficient 1 on nu * bare(empty)."""
        t0 = time.time()
        O, S = self.O, self.S
        off = self.o_R + self.mdeg(nu) if extra_offset is None else extra_offset
        H1 = DM.HomSpace(O, self.CL(), self.CR(), 1, off)
        M1, rows = DM.operator_matrix(O, H1, self.dL, self.dR, 1)
        bb = self.bare_braid(self.I0)
        nuD = S.D(nu)
        idx = None
        for j, (I, K, b) in enumerate(H1.vars):
            if I == self.I0 and K == self.Im:
                (br, f), = list(b)
                if br == bb and f == nuD:
                    idx = j
        res = dict(nu=str(nu), n=H1.n, rows=len(rows), bare_in_space=idx is not None)
        if idx is None:
            if verbose:
                log("  edge_test %s nu=%s: |Hom| = %d, bare move not in the space" % (wstr(self.word), nu, H1.n))
            res["exists"] = False
            return res
        from sage.matrix.constructor import matrix
        from sage.modules.free_module_element import vector
        from sage.rings.rational_field import QQ
        # M1 x = 0, x[idx] = 1:   M1' x' = - M1[:, idx]
        cols = [j for j in range(H1.n) if j != idx]
        A = M1.matrix_from_columns(cols)
        bvec = -M1.column(idx)
        try:
            y = A.solve_right(bvec)
            ok = True
        except ValueError:
            ok = False
        res["exists"] = ok
        if ok and want_solution:
            x = vector(QQ, H1.n, sparse=True)
            x[idx] = 1
            for j, v in zip(cols, y):
                if v:
                    x[j] = v
            Rm = defaultdict(dict)
            for j, (I, K, b) in enumerate(H1.vars):
                if x[j]:
                    Rm[I][K] = Rm[I][K] + x[j] * b if K in Rm[I] else x[j] * b
            res["R"] = {I: dict(r) for I, r in Rm.items()}
        if dims:
            rk1 = M1.rank()
            H2 = DM.HomSpace(O, self.CL(), self.CR(), 2, off)
            if H2.n:
                M2, _ = DM.operator_matrix(O, H2, self.dL, self.dR, -1)
                rk2 = M2.rank()
            else:
                rk2 = 0
            res.update(Z=H1.n - rk1, Bd=rk2, ZB=H1.n - rk1 - rk2, n2=H2.n)
        if verbose:
            log("  edge_test %s red %d nu=%s: |Hom^1| = %d, rows %d, exists with bare coeff nu: %s%s [%.1fs]" % (
                wstr(self.word), self.red, nu, H1.n, len(rows), ok,
                (", dim Z = %d, dim B = %d, dim Z/B = %d" % (res["Z"], res["Bd"], res["ZB"])) if dims else "", time.time() - t0))
        return res

    # ------------------------------------------------------------------ the division equation
    def division(self, nu="1", verbose=True, restrictR=None, restrictk=None, solve=True):
        """nu Psi = zeta' R + d_L k - k d_R  (complete ansatz for R and k).  solve=False: return the system only."""
        SV = importlib.import_module("14_solve")
        t0 = time.time()
        O, S, m = self.O, self.S, self.m
        CL, CR = self.CL(), self.CR()
        compsR = [(I, K) for I in CL for K in CR if len(K) == len(I) + 1]
        compsk = [(I, K) for I in CL for K in CR if len(K) == len(I) + 2]
        dn = self.mdeg(nu)
        R = SV.Unknown("R", S, compsR, self.o_R + dn, restrict=restrictR)
        k = SV.Unknown("k", S, compsk, self.off_psi + dn, restrict=restrictk)
        sysm = SV.System([R, k])
        zp = (-1) ** self.N
        nuD = S.D(nu)
        for I in CL:
            zpI = zp * O.zeta(I)
            for K, x in O.Psi(I).items():
                sysm.add_known((I, K), nuD * x)
            for (I2, K), b in R.basis.items():
                if I2 != I:
                    continue
                for i, el in enumerate(b):
                    sysm.add_var((I, K), sysm.var(R, (I, K), i), zpI * el, -1)
            for V, a in O.dL(I).items():
                for (V2, K), b in k.basis.items():
                    if V2 != V:
                        continue
                    for i, el in enumerate(b):
                        sysm.add_var((I, K), sysm.var(k, (V, K), i), a * el, -1)
            for (I2, V), b in k.basis.items():
                if I2 != I:
                    continue
                for K, a in O.dR(V).items():
                    for i, el in enumerate(b):
                        sysm.add_var((I, K), sysm.var(k, (I, V), i), el * a, +1)
        if not solve:
            if verbose:
                log("  division system %s red %d nu=%s: unknowns R %d, k %d, equations %d [%.1fs]" % (
                    wstr(self.word), self.red, nu, R.n, k.n, len(sysm.keys), time.time() - t0))
            return dict(nu=str(nu), nR=R.n, nk=k.n, sys=sysm, Ru=R, ku=k)
        x, A, bb = sysm.solve()
        if verbose:
            log("  division %s red %d nu=%s: unknowns R %d, k %d, equations %d, solvable: %s [%.1fs]" % (
                wstr(self.word), self.red, nu, R.n, k.n, len(sysm.keys), x is not None, time.time() - t0))
        out = dict(nu=str(nu), nR=R.n, nk=k.n, solvable=x is not None)
        if x is not None:
            out.update(sys=sysm, A=A, b=bb, x=x, Ru=R, ku=k)
        return out

    # ------------------------------------------------------------------ checks on given maps
    def anti_chain_defects(self, R, sources=None):
        O = self.O
        Rf = T.as_fn(R)
        return [I for I in (sources or self.CL())
                if T.addrows(T.compose(O.dL, Rf, I, O.zero), T.compose(Rf, O.dR, I, O.zero))]

    def RF_row(self, R, I):
        return T.compose(T.as_fn(R), self.O.F, I, self.O.zero)


def describe_row(S, I, K, el):
    KH = importlib.import_module("14_khom")
    return KH.describe(S, I, K, el)


def print_map(S, M, label="", maxlines=None, out=log):
    n = 0
    for I, row in sorted(M.items(), key=lambda t: (len(t[0]), sorted(t[0]))):
        for K, el in sorted(row.items(), key=lambda t: (len(t[0]), sorted(t[0]))):
            for line in describe_row(S, I, K, el):
                out("   %s %s -> %s : %s" % (label, sorted(I), sorted(K), line))
                n += 1
                if maxlines and n >= maxlines:
                    return n
    return n
