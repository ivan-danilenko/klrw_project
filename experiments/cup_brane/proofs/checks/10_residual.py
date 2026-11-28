"""
10 -- the residual gauge freedom of a coordinate condition: homotopies h with d h + h d satisfying
the condition (e.g. strand-monotone), modulo homotopies with d h + h d = 0.

    sage -python 10_residual.py CASE STEP [choice]

Prints a basis of the residual homotopies, each as a combination of homotopy coordinates (single
terms: target env, poset moves, monomial, dots, source vertex), and the support of its image.
"""
import sys
import os
import importlib
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("10_lib")
NF = importlib.import_module("10_nf")
SY = importlib.import_module("10_sym")
from sage.all import QQ, matrix, vector  # noqa: E402


def residual(st, pred):
    C, k = st.case, st.k
    P = [NF.props(C, k, kk) for kk in st.keys]
    zc = [i for i in range(len(st.keys)) if pred(P[i])]
    Dp = st.Dp.dense_matrix()
    K = Dp.matrix_from_rows(zc).right_kernel()
    K0 = Dp.right_kernel()
    Q = K.quotient(K0) if K0.dimension() else None
    basis = [Q.lift(b) for b in Q.basis()] if Q is not None else list(K.basis())
    return basis, P


def show(st, basis, out=print):
    C, k = st.case, st.k
    for n, y in enumerate(basis):
        y = y.denominator() * y
        out("residual homotopy #%d (%d homotopy terms):" % (n, len([c for c in y if c])))
        for j in range(len(y)):
            if y[j]:
                hk = st.hkeys[j]
                ch, s = C.describe(k, hk[2], hk[0], hk[1], hk[3])[:2]
                out("   %+d h%-3d ->S%d [%s] %s dots %s | %s" % (y[j], j, hk[0], ch, L.mono_str(hk[4]), L.mono_str(hk[5]), s))
        w = st.Dp * y
        sh = Counter()
        for i, c in w.dict().items():
            if c:
                kk = st.keys[i]
                sh[(kk[0], st.desc(kk)[0], L.mono_str(kk[4]), L.mono_str(kk[5]))] += 1
        out("   image: %d terms; shapes:" % len(w.dict()))
        for key, c in sorted(sh.items()):
            out("      x%d ->S%d [%s] %s dots %s" % (c, key[0], key[1], key[2], key[3]))


if __name__ == "__main__":
    case, k = sys.argv[1], int(sys.argv[2])
    choice = sys.argv[3] if len(sys.argv) > 3 else "mono"
    C = L.Case(case)
    gl = L.Glued.start(C, 0)
    for j in range(1, k):
        s = L.Step(C, j, gl, verbose=False)
        v = s.ext_rep()
        if choice == "mono" and s.dimB:
            P = [NF.props(C, j, kk) for kk in s.keys]
            sol, dim = L.affine_solve(v, s.Bmod.basis(), [i for i in range(len(s.keys)) if P[i]["nonmono_s"]])
            v = sol if sol is not None else v
        gl = gl.cone(j, s.element(v))
    st = L.Step(C, k, gl)
    basis, P = residual(st, lambda p: p["nonmono_s"])
    print("residual monotone gauge: dimension", len(basis))
    show(st, basis)
