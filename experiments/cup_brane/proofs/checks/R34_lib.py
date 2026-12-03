#!/usr/bin/env python3
"""
R34 (referee of 34) -- the referee's own model of the candidate relation spaces (written from 34 §1 / 31 §1.2; no import
of 34_*).  Used by R34_recon.py, R34_brute.py, R34_region.py, R34_x37.py.

  * quiver: arrows = {[q^1]C' = 1} (from a cartan file; 34's cartan file was compared with R31's product data at every
    pair of all seven cases, R34_cartan_vs_r31.py, and recomputed independently in three cases, R34_cartan.py);
  * off-diagonal block (T,V), T != V, k = #2-paths, b = [q^2]C'_TV: Z (b=0), F (b=k), P (b=1, k>=2), C (b=k-1>=2),
    otherwise OUTSIDE.  Relation rows with sign bits: P: p_U - (-1)^bit p_U0 (U != U0 = min); C: p_U0 + sum (-1)^bit p_U.
  * bit numbering = 34's file convention (sorted blocks (T,V), T != V; inside a block the middles U > U0 in increasing
    order) -- needed only to READ 34's recon files.
  * degree-3 rows at a pair (T,W) over the 3-paths (U,V): R(T,V) (x) a_VW (D(T) when V = T) and a_TU (x) R(U,W)
    (D(W) when U = W).
"""
import os
import json
import gzip
import random
from fractions import Fraction
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def jl(p):
    op = gzip.open if p.endswith(".gz") else open
    with op(p, "rt") as f:
        return json.load(f)


class Model:
    def __init__(self, case, cartan_path=None):
        self.case = case
        a = jl(cartan_path or os.path.join(HERE, "34_data", "cartan_%s.json.gz" % case))
        self.n = a["ntypes"]
        self.whole = a["whole"] if "whole" in a else None
        self.arrows = sorted(tuple(x) for x in a["arrows"])
        self.aidx = {x: i for i, x in enumerate(self.arrows)}
        self.c2 = {tuple(int(x) for x in k.split(",")): v for k, v in a["c2"].items()}
        self.c3 = {tuple(int(x) for x in k.split(",")): v for k, v in a["c3"].items()}
        self.out = defaultdict(list)
        for (x, y) in self.arrows:
            self.out[x].append(y)
        for T in range(self.n):
            self.out[T].sort()
        self.N = {T: list(self.out[T]) for T in range(self.n)}
        mids = defaultdict(set)
        for T in range(self.n):
            for U in self.out[T]:
                for V in self.out[U]:
                    mids[(T, V)].add(U)
        self.mids = {k: sorted(v) for k, v in mids.items()}
        self.dimD = {T: len(self.N[T]) - self.c2.get((T, T), 0) for T in range(self.n)}
        # shapes and bit numbering
        self.shape = {}
        self.bits = []          # j -> (T, V, U, U0)
        self.bitof = {}         # (T, V, U) -> j
        self.outside = []
        for (T, V) in sorted(self.mids):
            if T == V:
                continue
            Us = self.mids[(T, V)]
            k, b = len(Us), self.c2.get((T, V), 0)
            if b == 0:
                sh = "Z"
            elif b == k:
                sh = "F"
            elif b == 1:
                sh = "P"
            elif b == k - 1:
                sh = "C"
            else:
                sh = "OUT"
                self.outside.append((T, V, k, b))
            self.shape[(T, V)] = sh
            if sh in ("P", "C"):
                for U in Us[1:]:
                    self.bitof[(T, V, U)] = len(self.bits)
                    self.bits.append((T, V, U, Us[0]))
        self.nb = len(self.bits)

    # ------------------------------------------------------------------ relation spaces
    def block_rows(self, T, V, bitval):
        """rows of R(T,V), T != V, as dicts {U: Fraction}; bitval(j) -> 0/1"""
        Us = self.mids[(T, V)]
        sh = self.shape[(T, V)]
        if sh == "Z":
            return [{U: Fraction(1)} for U in Us]
        if sh == "F":
            return []
        U0 = Us[0]
        if sh == "P":
            return [{U: Fraction(1), U0: Fraction(-1 if bitval(self.bitof[(T, V, U)]) == 0 else 1)} for U in Us[1:]]
        if sh == "C":
            row = {U0: Fraction(1)}
            for U in Us[1:]:
                row[U] = Fraction(1 if bitval(self.bitof[(T, V, U)]) == 0 else -1)
            return [row]
        raise ValueError("outside")

    def block_rows_t(self, T, V, bitval, floc):
        """as block_rows, but bits in `floc` (dict bit -> local index) are FREE: their entries are written with the bit
        at 0 and reported as flips [(row index, U, local index)]"""
        Us = self.mids[(T, V)]
        sh = self.shape[(T, V)]
        if sh == "Z":
            return [{U: Fraction(1)} for U in Us], []
        if sh == "F":
            return [], []
        U0 = Us[0]
        fl = []
        if sh == "P":
            rows = []
            for i, U in enumerate(Us[1:]):
                j = self.bitof[(T, V, U)]
                if j in floc:
                    rows.append({U: Fraction(1), U0: Fraction(-1)})
                    fl.append((i, U0, floc[j]))
                else:
                    rows.append({U: Fraction(1), U0: Fraction(-1 if bitval(j) == 0 else 1)})
            return rows, fl
        row = {U0: Fraction(1)}
        for U in Us[1:]:
            j = self.bitof[(T, V, U)]
            if j in floc:
                row[U] = Fraction(1)
                fl.append((0, U, floc[j]))
            else:
                row[U] = Fraction(1 if bitval(j) == 0 else -1)
        return [row], fl

    def pair_template(self, T, W, bitval, free, D):
        """rows at (T,W) with the bits in `free` (a set) left symbolic: returns (paths, rows with free bits at 0,
        flips [(row, col, local index)], list of the free bits of the pair (local order), missing D's)"""
        ps = self.pair_paths(T, W)
        idx = {p: i for i, p in enumerate(ps)}
        fb = [j for j in self.bits_of_pair(T, W) if j in free]
        floc = {j: t for t, j in enumerate(fb)}
        rows, flips, missing = [], [], []
        for V in sorted(set(v for _, v in ps)):
            if V == T:
                if D.get(T) is None:
                    missing.append(T)
                    continue
                R, fl = D[T], []
            else:
                R, fl = self.block_rows_t(T, V, bitval, floc)
            base = len(rows)
            for r in R:
                rows.append({idx[(U, V)]: c for U, c in r.items()})
            for (i, U, t) in fl:
                flips.append((base + i, idx[(U, V)], t))
        for U in sorted(set(u for u, _ in ps)):
            if U == W:
                if D.get(W) is None:
                    missing.append(W)
                    continue
                R, fl = D[W], []
            else:
                R, fl = self.block_rows_t(U, W, bitval, floc)
            base = len(rows)
            for r in R:
                rows.append({idx[(U, V)]: c for V, c in r.items()})
            for (i, V, t) in fl:
                flips.append((base + i, idx[(U, V)], t))
        return len(ps), rows, flips, fb, sorted(set(missing))

    def pair_paths(self, T, W):
        ps = sorted(set((U, V) for U in self.out[T] for V in self.out[U] if W in self.out[V]))
        return ps

    def pair_rows(self, T, W, bitval, D):
        """degree-3 rows at (T,W) over the 3-paths; D: dict T -> list of rows {U: Fraction} or None (unknown: rows
        omitted, reported in `missing`)."""
        ps = self.pair_paths(T, W)
        idx = {p: i for i, p in enumerate(ps)}
        rows = []
        missing = []
        Vs = sorted(set(v for _, v in ps))
        Us = sorted(set(u for u, _ in ps))
        for V in Vs:
            if V == T:
                if D.get(T) is None:
                    missing.append(T)
                    continue
                R = D[T]
            else:
                R = self.block_rows(T, V, bitval)
            for r in R:
                rows.append({idx[(U, V)]: c for U, c in r.items()})
        for U in Us:
            if U == W:
                if D.get(W) is None:
                    missing.append(W)
                    continue
                R = D[W]
            else:
                R = self.block_rows(U, W, bitval)
            for r in R:
                rows.append({idx[(U, V)]: c for V, c in r.items()})
        return ps, rows, sorted(set(missing))

    def bits_of_pair(self, T, W):
        """the sign bits occurring in the rows of the pair (T,W)"""
        out = set()
        ps = self.pair_paths(T, W)
        for V in set(v for _, v in ps):
            if V != T and self.shape.get((T, V)) in ("P", "C"):
                for U in self.mids[(T, V)][1:]:
                    out.add(self.bitof[(T, V, U)])
        for U in set(u for u, _ in ps):
            if U != W and self.shape.get((U, W)) in ("P", "C"):
                for V in self.mids[(U, W)][1:]:
                    out.add(self.bitof[(U, W, V)])
        return sorted(out)

    def pairs3(self):
        """all pairs joined by 3-paths"""
        s = set()
        for T in range(self.n):
            for U in self.out[T]:
                for V in self.out[U]:
                    for W in self.out[V]:
                        s.add((T, W))
        return sorted(s)

    # ------------------------------------------------------------------ data readers
    def read_recon(self, path):
        rec = jl(path)
        bits = rec["bits"]
        assert len(bits) == self.nb, (len(bits), self.nb)
        D = {}
        for Ts, rows in rec["D"].items():
            D[int(Ts)] = [{int(U): Fraction(c) for U, c in r} for r in rows]
        return rec, bits, D

    def read_stored(self):
        tr = jl(os.path.join(HERE, "R31_data", "rel_%s.json.gz" % self.case))
        rel = {tuple(int(x) for x in k.split(",")): [{int(U): Fraction(c) for U, c in r} for r in v]
               for k, v in tr["rel"].items()}
        mids = {tuple(int(x) for x in k.split(",")): v for k, v in tr["mids"].items()}
        return rel, mids


# ---------------------------------------------------------------------- exact linear algebra (sage)
def qrank(rows, ncols):
    from sage.all import matrix, QQ
    if not rows:
        return 0
    M = matrix(QQ, len(rows), ncols, sparse=False)
    for i, r in enumerate(rows):
        for j, c in r.items():
            M[i, j] = QQ(c)
    return M.rank()


def qrref(rows, cols):
    """RREF of rows (dicts over `cols` labels) -> list of dicts {label: Fraction}, pivot entry 1"""
    from sage.all import matrix, QQ
    if not rows:
        return []
    ci = {c: i for i, c in enumerate(cols)}
    M = matrix(QQ, len(rows), len(cols))
    for i, r in enumerate(rows):
        for c, v in r.items():
            M[i, ci[c]] = QQ(v)
    E = M.echelon_form()
    out = []
    for i in range(E.rank()):
        out.append({cols[j]: Fraction(int(E[i, j].numerator()), int(E[i, j].denominator()))
                    for j in range(len(cols)) if E[i, j] != 0})
    return out


def same_space(A, B, cols):
    if len(A) != len(B):
        return False
    r = qrank_l(A + B, cols)
    return r == qrank_l(A, cols) == qrank_l(B, cols)


def qrank_l(rows, cols):
    ci = {c: i for i, c in enumerate(cols)}
    return qrank([{ci[c]: v for c, v in r.items()} for r in rows], len(cols))


def gf2_solve(eqs, nv, want_basis=False):
    """eqs: list of (list of variable indices, rhs).  Returns (consistent, a particular solution as list of 0/1, rank)
    (and the RREF basis matrix with the rhs column if want_basis).  Sage/M4RI, chunked: keep the RREF of the rows seen
    so far."""
    from sage.all import matrix, GF
    F = GF(2)
    if not eqs:
        if want_basis:
            return True, [0] * nv, 0, matrix(F, 0, nv + 1)
        return True, [0] * nv, 0
    CH = 20000
    basis = None
    for s0 in range(0, len(eqs), CH):
        ch = eqs[s0:s0 + CH]
        M = matrix(F, len(ch), nv + 1, sparse=False)
        for i, (vs, rhs) in enumerate(ch):
            for v in vs:
                M[i, v] += 1
            if rhs:
                M[i, nv] = 1
        if basis is not None:
            M = basis.stack(M)
        M.echelonize()
        rk = M.rank()
        basis = M.matrix_from_rows(range(rk))
    piv = basis.pivots()
    consistent = not (piv and piv[-1] == nv)
    sol = [0] * nv
    if consistent:
        for i, p in enumerate(piv):
            sol[p] = int(basis[i, nv])
    if want_basis:
        return consistent, sol, len(piv) - (0 if consistent else 1), basis
    return consistent, sol, len(piv) - (0 if consistent else 1)
