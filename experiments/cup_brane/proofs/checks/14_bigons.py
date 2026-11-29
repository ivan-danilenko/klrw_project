"""
14 section 5: renormalised bigons Q_j = quo_{x_j}(P_j, zeta_j zeta'_j) of the slots of a stack word (labelled
polynomials), and a check of the linear relation for the D_4 omega_1 step-0 prefix 12432 (red 1):
   r2^2 t23 t24 t21 (x2 + x5) = r2^2 t23 t24 P_2 - Q_5 - r2^2 t21 (t23 P_3 + t24 P_4) - 2 r2^2 t23 t24 t12 x1 .
    python3 14_bigons.py
"""
from sage.all import PolynomialRing, QQ

R = PolynomialRing(QQ, "r1,r2,t12,t21,t23,t32,t24,t42,u1,x1,x2,x3,x4,x5,x6")
r1, r2, t12, t21, t23, t32, t24, t42, u1, x1, x2, x3, x4, x5, x6 = R.gens()
P2 = t21 * x2 + t12 * x1
P3 = t42 * x3 + t24 * x2
P4 = t32 * x4 + t23 * x2
P5 = r2 ** 2 * (t21 * x5 + t12 * x1) * (t24 * x5 + t42 * x3) * (t23 * x5 + t32 * x4)
zz5 = -(x5 - x2) ** 2


def quo(f, g, x):
    S = PolynomialRing(R.remove_var(x), str(x))
    q, r = S(f).quo_rem(S(g))
    return R(q), R(r)


Q5, rho5 = quo(P5, zz5, x5)
print("Q_5 =", Q5)
lhs = r2 ** 2 * t23 * t24 * t21 * (x2 + x5)
rhs = r2 ** 2 * t23 * t24 * P2 - Q5 - r2 ** 2 * t21 * (t23 * P3 + t24 * P4) - 2 * r2 ** 2 * t23 * t24 * t12 * x1
print("relation holds:", (lhs - rhs).is_zero())
# the m-slot (6, colour 1) of the step: P_6, zeta zeta', Q_6, c_0
P6 = r1 ** 2 * u1 * x6 * (t12 * x6 + t21 * x2) * (t12 * x6 + t21 * x5)
Q6, rho6 = quo(P6, -(x6 - x1) ** 2, x6)
print("Q_6 =", Q6, "   remainder degree in x6:", rho6.degree(x6))
