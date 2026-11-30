"""
23, round 7 -- structure of the GT equations in the spinor charts (check).

In the chart of OGr(n,2n) at the sign vector s (23_gtchart.chart_Dspin: u_i = e_{s_i i} + sum_j a_ij e_{-s_j j}, A, B skew,
x = U B U^T Q), the GT conditions are "B G_F nilpotent" for the flags F, G_F = U^T Q P_F U.  This script compares the ideal
of chart_Dspin with candidate closed forms, e.g. in the top chart s = (-,...,-,+) of D_n:
    (AB)_[m] nilpotent for m = 1..n   and   A_[n-1] B_[n-1] nilpotent,
by ideal membership both ways over GF(32003).

    sage -python 23_spinchart.py N SIGNS
"""
import sys
import os
import importlib.util
from sage.all import GF, matrix

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("gc", os.path.join(HERE, "23_gtchart.py"))
GC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(GC)


def cc(M):
    k = M.nrows()
    cp = M.charpoly()
    return [cp[k - j] for j in range(1, k + 1)]


def main():
    n = int(sys.argv[1])
    signs = [1 if ch == "+" else -1 for ch in sys.argv[2]]
    R, base, fib, eqs, rep, att = GC.chart_Dspin(n, signs, False)
    Rp = R.change_ring(GF(32003))
    eqs = [Rp(e) for e in eqs]
    g = Rp.gens()
    m = n * (n - 1) // 2
    A = matrix(Rp, n, n)
    B = matrix(Rp, n, n)
    c = 0
    for i in range(n):
        for j in range(i + 1, n):
            A[i, j], A[j, i] = g[c], -g[c]
            B[i, j], B[j, i] = g[m + c], -g[m + c]
            c += 1
    C = A * B
    mine = []
    for mm in range(1, n + 1):
        mine += cc(C.submatrix(0, 0, mm, mm))
    mine += cc(A.submatrix(0, 0, n - 1, n - 1) * B.submatrix(0, 0, n - 1, n - 1))
    mine = [e for e in mine if e != 0]
    I1 = Rp.ideal(eqs)
    I2 = Rp.ideal(mine)
    a = all(I1.reduce(f) == 0 for f in mine)
    b = all(I2.reduce(f) == 0 for f in eqs)
    print("chart %s: %d chart equations, %d closed-form equations; closed form in chart ideal: %s; chart ideal in closed "
          "form: %s" % (sys.argv[2], len(eqs), len(mine), a, b))


if __name__ == "__main__":
    main()
