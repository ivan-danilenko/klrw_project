"""R19 -- 19 Sec 3 (L0)-(L4) and the two displayed consequences, own sympy check (python3)."""
import sympy as sp
xn, xa, xz, xzp, lam, pi, t, tp, s, sp_, r = sp.symbols("x_n x_a x_z x_zp lam pi t tp s sp r")
p = lambda X: lam * X + pi
qz = lambda X: t * X + s * xz
qzp = lambda X: tp * X + sp_ * xzp
zeta, zetap = xa - xn, xn - xa
P = r ** 2 * p(xn) * qz(xn) * qzp(xn)
quo, rem = sp.div(sp.Poly(sp.expand(P), xn), sp.Poly((xn - xa) ** 2, xn))
Q = sp.expand(-quo.as_expr())
e = sp.Poly(Q, xn).coeff_monomial(xn)
chk = {}
chk["(L0) e = -r^2 lam t t'"] = sp.expand(e + r ** 2 * lam * t * tp) == 0
chk["(L0) deg rho <= 1"] = sp.Poly(sp.expand(P - zeta * zetap * Q), xn).degree() <= 1
Phi = lambda u, v, w: lam * t * qzp(u) + t * tp * p(v) + lam * tp * qz(w)
for nm, args in (("(n,a,a)", (xn, xa, xa)), ("(a,n,a)", (xa, xn, xa)), ("(a,a,n)", (xa, xa, xn))):
    chk["(L1) Q = -r^2 Phi%s" % nm] = sp.expand(Q + r ** 2 * Phi(*args)) == 0
chk["(L2) p"] = sp.expand(p(xn) - p(xa) - lam * zetap) == 0
chk["(L2) q"] = sp.expand(qz(xn) - qz(xa) - t * zetap) == 0
chk["(L2) q'"] = sp.expand(qzp(xn) - qzp(xa) - tp * zetap) == 0
q4 = tp * qz(xn) + t * qzp(xa)
chk["(L3) qa q'a - qn q'n = -zeta' q4"] = sp.expand(qz(xa) * qzp(xa) - qz(xn) * qzp(xn) + zetap * q4) == 0
chk["(L3) q4 symmetric"] = sp.expand(q4 - (tp * qz(xa) + t * qzp(xn))) == 0
chk["(L4) e/lam"] = sp.cancel(e / lam + r ** 2 * t * tp) == 0
chk["(L4) e/t"] = sp.cancel(e / t + r ** 2 * lam * tp) == 0
chk["cons. 1"] = sp.expand(p(xa) * qz(xa) - p(xn) * qz(xn) + zetap * (lam * qz(xa) + t * p(xn))) == 0 and \
    sp.expand(p(xa) * qz(xa) - p(xn) * qz(xn) + zetap * (lam * qz(xn) + t * p(xa))) == 0
chk["cons. 2"] = sp.expand(p(xa) * qz(xa) * qzp(xa) - p(xn) * qz(xn) * qzp(xn) + zetap * (lam * qz(xa) * qzp(xa) + p(xn) * q4)) == 0 and \
    sp.expand(p(xa) * qz(xa) * qzp(xa) - p(xn) * qz(xn) * qzp(xn) + zetap * (lam * qz(xn) * qzp(xn) + p(xa) * q4)) == 0
chk["delta Q = e"] = sp.cancel((Q - Q.subs({xa: xn, xn: xa}, simultaneous=True)) / zeta - e) == 0
# control: a wrong form of Q
chk["CONTROL Q = -r^2 Phi(n,n,a) must FAIL"] = not (sp.expand(Q + r ** 2 * Phi(xn, xn, xa)) == 0)
for k, v in chk.items():
    print("  %-44s %s" % (k, "OK" if v else "FAIL"))
