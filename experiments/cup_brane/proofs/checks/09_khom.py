"""
09 §4.2: the homotopy k in   Psi = zeta' * R + (d k - k d)   for the rightward edges with a
same-colour strand (R := the true edge / its scalar).  Prints the space of k and a solution with
few terms (greedy: coordinates are dropped while the system stays solvable).

    sage -python 09_khom.py CASE K L EDGE      (EDGE = RX or RY)
"""
import sys, os, importlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("09_lib")
SQ = importlib.import_module("09_square")
DV = importlib.import_module("09_division")
from sage.all import QQ, matrix, vector  # noqa

case, k, l, name = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
B = L.Brane(case)
p, E = DV.edge_data(B, k, l)
e = E[name]
tw = DV.sign_twists(B, p, k, l, e["nat"], e["dS"], e["dT"])
twist, nat = tw[0]
Z = DV.zeta_map(B, p, e["S"], e["same"])
true = e["true"]
# scalar: true = alpha R with alpha a monomial; find alpha by solve_relation on R0 = zeta^{-1}-free test
degT = L.map_degree(B, true)
ok, R, dimR, sysR = L.divide(B, nat, Z, e["S"], e["T"], e["dS"], e["dT"])
mults = DV.scalar_multiples(B, R, degT - L.map_degree(B, R))
solv, dirs, x = L.solve_relation(B, true, [M for _, M in mults], e["S"], e["T"], e["dS"], e["dT"])
alpha = sum(c * m for (m, _), c in zip(mults, x))
print("edge", name, "p =", p, "same colour", e["same"], "twist", twist, "alpha =", alpha)
# now solve  nat - zeta * (true/alpha) = d k - k d, provided true is divisible by alpha (check)
Rt = {}
for v, row in true.items():
    for w, el in row.items():
        q = {}
        for braid, cf in el:
            qq, rem = cf.quo_rem(alpha)
            assert rem == 0, "true edge not divisible by alpha"
            q[braid] = qq
        Rt.setdefault(v, {})[w] = B.KLRW.sum_of_terms(q.items())
lhs = B.add(nat, B.compose(Z, Rt), coeffs=[1, -1])
deg = L.map_degree(B, lhs)
sysM = L.MapSystem(B, e["S"], e["T"], e["dS"], e["dT"], hshift=B.dd, shift=deg)
sysH, imgs = L._hom_images(B, e["S"], e["T"], e["dS"], e["dT"], deg, hshift=B.dd + 1)
cols = [sysM.vector_of(im)[0] for im in imgs]
rhs = sysM.vector_of(lhs)[0]
A = matrix(QQ, cols).transpose()
xk = A.solve_right(rhs)
active = [i for i in range(len(cols)) if xk[i] != 0]
# greedy sparsification
changed = True
while changed:
    changed = False
    for i in list(active):
        trial = [j for j in active if j != i]
        Asub = matrix(QQ, [cols[j] for j in trial]).transpose() if trial else matrix(QQ, len(rhs), 0)
        try:
            y = Asub.solve_right(rhs)
        except ValueError:
            continue
        active = trial
        xk = vector(QQ, len(cols))
        for j, val in zip(trial, y):
            xk[j] = val
        changed = True
        break
print("homotopy space:", len(cols), "basis homotopies; kernel dim", A.right_kernel_matrix().nrows(), "; sparse solution with", len(active), "terms:")
for i in active:
    v, w, b = sysH.vars[i]
    print("   ", B.V[v], "->", B.V[w])
    print(B.show(v, w, xk[i] * b, "        "))
