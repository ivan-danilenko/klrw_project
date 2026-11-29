"""
19 -- the local identities of proofs/19_div_star_F1.md, checked symbolically (sympy, generic symbols; independent of
any word and of the KLRW implementation).  Each identity is transcribed from the text: for every equation
((Div)_Y = section 4, (Div)_X = section 5, Z = e h = section 6), every source state (A, Z, Z') and every target
(type, bijection), the contributions listed in the text (coefficient of [1] resp. [x] after the product rule) are summed
and compared with the right-hand side (Q on the diagonal [1], e h on T_a [x], 0 otherwise).

Symbols: xn, xa, xz, xzp (labelled dots of n, a, z, z'), lam = lc_a, pi (constant term of p, = t_{c,c(l0)} x_{l0} or 0),
t = t_{c,c(z)}, tp = t_{c,c(z')}, sz = t_{c(z),c}, szp = t_{c(z'),c}, r = r_c; sig* = products of Koszul signs (+-1, kept
symbolic).  Negative controls: every identity is re-evaluated with one contribution's sign flipped; it must fail.
    python3 19_local.py
"""
import itertools
import sympy as sp

xn, xa, xz, xzp, lam, pi, t, tp, sz, szp, r = sp.symbols("x_n x_a x_z x_zp lam pi t tp sz szp r")
eps_a, eps_z, eps_zp = sp.symbols("eps_a eps_z eps_zp")      # Koszul signs at the source (only products enter)
s_az, s_azp, s_zzp = eps_a * eps_z, eps_a * eps_zp, eps_z * eps_zp

p = lambda u: lam * u + pi
qz = lambda u: t * u + sz * xz           # q(u, z)
qzp = lambda u: tp * u + szp * xzp       # q(u, z')
pn, pa = p(xn), p(xa)
qn, qa, qpn, qpa = qz(xn), qz(xa), qzp(xn), qzp(xa)
zp_ = xn - xa                            # zeta'
ze = -zp_                                # zeta
P = r ** 2 * pn * qn * qpn
e = -r ** 2 * lam * t * tp
Q = -r ** 2 * (lam * t * qpn + t * tp * pa + lam * tp * qa)
e_lam, e_t = sp.cancel(e / lam), sp.cancel(e / t)
q4b = tp * qn + t * qpa                  # = t q'_n + t' q_a  (L3)

results = []


def check(name, terms, rhs):
    """terms: list of (label, expression); identity sum(terms) == rhs.  Negative control: flip each term."""
    lhs = sum(e_ for _, e_ in terms)
    ok = sp.simplify(sp.together(lhs - rhs)) == 0
    neg = []
    for i, (lab, ex) in enumerate(terms):
        if sp.simplify(ex) == 0:
            continue
        l2 = lhs - 2 * ex
        neg.append(sp.simplify(sp.together(l2 - rhs)) != 0)
    results.append((name, ok, all(neg), len(neg)))


# ------------------------------------------------------------------ section 3: the basic identities
check("(L0) Q = floor(P / zeta zeta'): P + zeta'^2 Q has degree <= 1 in x_n",
      [("deg", sp.Integer(1 if sp.degree(sp.expand(P + zp_ ** 2 * Q), xn) <= 1 else 0))], 1)
for nm, (u, v, w) in (("(n,a,a)", (xn, xa, xa)), ("(a,n,a)", (xa, xn, xa)), ("(a,a,n)", (xa, xa, xn))):
    check("(L1) Q-form %s" % nm, [("f", -r ** 2 * (lam * t * qzp(u) + t * tp * p(v) + lam * tp * qz(w)))], Q)
check("(L2) p_n - p_a = lam zeta'", [("a", pn - pa)], lam * zp_)
check("(L2) q_n - q_a = t zeta'", [("a", qn - qa)], t * zp_)
check("(L2) q'_n - q'_a = t' zeta'", [("a", qpn - qpa)], tp * zp_)
check("(L3) q_a q'_a - q_n q'_n = -zeta'(t q'_a + t' q_n)", [("a", qa * qpa - qn * qpn)], -zp_ * q4b)
check("(L3) t q'_a + t' q_n = t q'_n + t' q_a", [("a", t * qpa + tp * qn)], t * qpn + tp * qa)
check("(L4) e/lam", [("a", e_lam)], -r ** 2 * t * tp)
check("(L4) e/t", [("a", e_t)], -r ** 2 * lam * tp)

# ------------------------------------------------------------------ section 4: (Div)_Y
W2 = lambda A, Z, Zp: pn ** (1 - A) * qn ** Z * qpn ** Zp
W3 = lambda A, Z, Zp: pa ** (1 - A) * qa ** Z * qpa ** Zp
W4 = lambda A, Z, Zp: pn ** A * pa ** (1 - A) * qn ** (1 - Z) * qa ** Z * qpn ** (1 - Zp) * qpa ** Zp
RF1_1 = lambda A, Z, Zp: (-P + r ** 2 * W4(A, Z, Zp)) / zp_ ** 2
RF1_x = lambda A, Z, Zp: r * (W3(A, Z, Zp) - W2(A, Z, Zp)) / zp_ ** 2

Y = {}
# Y000
Y["Y000 I [x]"] = ([("RF.1", RF1_x(0, 0, 0)), ("D3 ret", r * lam / zp_)], 0)
Y["Y000 I [1]"] = ([("RF.1", RF1_1(0, 0, 0)), ("D1 ret", e_lam * pa), ("D2 ret", e_t * qa),
                    ("D3 ret", r ** 2 * lam * qpn * qa / zp_)], Q)
# Y001
Y["Y001 I [x]"] = ([("RF.1", RF1_x(0, 0, 1)), ("D3 ret", r * lam * qpa / zp_), ("D4 ret", r * tp * pn / zp_)], 0)
Y["Y001 I [1]"] = ([("RF.1", RF1_1(0, 0, 1)), ("D1 ret", e_lam * pa), ("D3 ret", r ** 2 * lam * qpa * qa / zp_),
                    ("D4 ret", r ** 2 * tp * qn * pa / zp_)], Q)
Y["Y001 I+a-z' [x]"] = ([("RF.2", -r * tp * s_azp / zp_), ("D4.L", r * tp * s_azp / zp_)], 0)
Y["Y001 I+a-z' [1]"] = ([("RF.2", -r ** 2 * tp * s_azp * qn / zp_), ("D4.L", r ** 2 * tp * s_azp * qn / zp_)], 0)
Y["Y001 I+z-z' [x]"] = ([("D3.L", r * lam * qpa * s_zzp / zp_), ("L.D3", -r * lam * s_zzp * qpa / zp_)], 0)
Y["Y001 I+z-z' [1]"] = ([("D3.L", r ** 2 * lam * qpa * s_zzp / zp_), ("L.D2", -e_t * s_zzp),
                         ("L.D3", -r ** 2 * lam * s_zzp * qpn / zp_)], 0)
# Y010
Y["Y010 I [x]"] = ([("RF.1", RF1_x(0, 1, 0)), ("D4 ret", r * t * pn / zp_), ("L.D3", r * lam * qa / zp_)], 0)
Y["Y010 I [1]"] = ([("RF.1", RF1_1(0, 1, 0)), ("D1 ret", e_lam * pa), ("D4 ret", r ** 2 * t * qpn * pa / zp_),
                    ("L.D2", e_t * qa), ("L.D3", r ** 2 * lam * qa * qpn / zp_)], Q)
Y["Y010 I+a-z [x]"] = ([("RF.2", -r * t * s_az / zp_), ("D4.L", r * t * s_az / zp_)], 0)
Y["Y010 I+a-z [1]"] = ([("RF.2", -r ** 2 * t * s_az * qpn / zp_), ("D4.L", r ** 2 * t * s_az * qpn / zp_)], 0)
# Y011
q4 = tp * qn + t * qpa
Y["Y011 I [x]"] = ([("RF.1", RF1_x(0, 1, 1)), ("D4 ret", r * q4 * pn / zp_), ("L.D3", r * lam * qpa * qa / zp_)], 0)
Y["Y011 I [1]"] = ([("RF.1", RF1_1(0, 1, 1)), ("D1 ret", e_lam * pa), ("D4 ret", r ** 2 * q4 * pa / zp_),
                    ("L.D3", r ** 2 * lam * qpa * qa / zp_)], Q)
Y["Y011 I+a-z [x]"] = ([("RF.2", -r * t * s_az * qpn / zp_), ("D4.L", r * q4 * s_az / zp_), ("L.D4", -r * tp * s_az * qa / zp_)], 0)
Y["Y011 I+a-z [1]"] = ([("RF.2", -r ** 2 * t * s_az * qpa / zp_), ("D4.L", r ** 2 * q4 * s_az / zp_),
                        ("L.D4", -r ** 2 * tp * s_az * qn / zp_)], 0)
Y["Y011 I+a-z' [x]"] = ([("RF.2", -r * tp * s_azp * qn / zp_), ("D4.L", r * q4 * s_azp / zp_), ("L.D4", -r * t * s_azp * qpa / zp_)], 0)
Y["Y011 I+a-z' [1]"] = ([("RF.2", -r ** 2 * tp * s_azp * qa / zp_), ("D4.L", r ** 2 * q4 * s_azp / zp_),
                         ("L.D4", -r ** 2 * t * s_azp * qpn / zp_)], 0)
# Y100
Y["Y100 I [x]"] = ([("RF.1", RF1_x(1, 0, 0))], 0)
Y["Y100 I [1]"] = ([("RF.1", RF1_1(1, 0, 0)), ("RF.4", -r ** 2 * lam * t * qpn), ("D2 ret", e_t * qa),
                    ("L.D1", e_lam * pa)], Q)
Y["Y100 I-a+z [x]"] = ([("RF.3", -r * lam * s_az / zp_), ("L.D3", r * lam * s_az / zp_)], 0)
Y["Y100 I-a+z [1]"] = ([("RF.3", -r ** 2 * lam * s_az * qpn / zp_), ("L.D3", r ** 2 * lam * s_az * qpn / zp_)], 0)
# Y101
Y["Y101 I [x]"] = ([("RF.1", RF1_x(1, 0, 1)), ("L.D4", r * tp / zp_)], 0)
Y["Y101 I [1]"] = ([("RF.1", RF1_1(1, 0, 1)), ("RF.4", -r ** 2 * lam * t * qpa), ("L.D1", e_lam * pa),
                    ("L.D4", r ** 2 * tp * qn * pa / zp_)], Q)
Y["Y101 I-a+z [x]"] = ([("RF.3", -r * lam * s_az * qpa / zp_), ("L.D3", r * lam * s_az * qpa / zp_)], 0)
Y["Y101 I-a+z [1]"] = ([("RF.3", -r ** 2 * lam * s_az * qpa / zp_), ("L.D3", r ** 2 * lam * s_az * qpa / zp_)], 0)
Y["Y101 I-z'+z [1]"] = ([("RF.5", -r ** 2 * lam * tp * s_zzp), ("L.D2", -e_t * s_zzp)], 0)
# Y110
Y["Y110 I [x]"] = ([("RF.1", RF1_x(1, 1, 0)), ("L.D4", r * t / zp_)], 0)
Y["Y110 I [1]"] = ([("RF.1", RF1_1(1, 1, 0)), ("L.D1", e_lam * pa), ("L.D4", r ** 2 * t * qpn * pa / zp_),
                    ("L.D2", e_t * qa)], Q)
# Y111
Y["Y111 I [x]"] = ([("RF.1", RF1_x(1, 1, 1)), ("L.D4", r * q4 / zp_)], 0)
Y["Y111 I [1]"] = ([("RF.1", RF1_1(1, 1, 1)), ("L.D1", e_lam * pa), ("L.D4", r ** 2 * q4 * pa / zp_)], Q)

# ------------------------------------------------------------------ section 5: (Div)_X
V2 = lambda A, Z, Zp: pn ** A * qn ** (1 - Z) * qpn ** (1 - Zp)
V3 = lambda A, Z, Zp: pa ** A * qa ** (1 - Z) * qpa ** (1 - Zp)
V4 = lambda A, Z, Zp: pn ** (1 - A) * pa ** A * qn ** Z * qa ** (1 - Z) * qpn ** Zp * qpa ** (1 - Zp)
FR1_1 = lambda A, Z, Zp: (-P + r ** 2 * V4(A, Z, Zp)) / ze ** 2
FR1_x = lambda A, Z, Zp: r * (V3(A, Z, Zp) - V2(A, Z, Zp)) / ze ** 2
X = {}
X["X000 I [x]"] = ([("FR.1", FR1_x(0, 0, 0)), ("X3 ret", -r * q4b / ze)], 0)
X["X000 I [1]"] = ([("FR.1", FR1_1(0, 0, 0)), ("X1 ret", e_lam * pa), ("X3 ret", -r ** 2 * q4b * pa / ze)], Q)
X["X001 I [x]"] = ([("FR.1", FR1_x(0, 0, 1)), ("X3 ret", -r * t / ze)], 0)
X["X001 I [1]"] = ([("FR.1", FR1_1(0, 0, 1)), ("X2 ret", e_t * qa), ("X3 ret", -r ** 2 * t * qpa * pa / ze)], Q)
X["X001 I-z'+a [x]"] = ([("FR.2", -r * tp * s_azp * qa / ze), ("X3.L", -r * t * s_azp * qpn / ze),
                         ("L.X3", r * q4b * s_azp / ze)], 0)
X["X001 I-z'+a [1]"] = ([("FR.2", -r ** 2 * tp * s_azp * qa / ze), ("X3.L", -r ** 2 * t * s_azp * qpa / ze),
                         ("L.X1", -e_lam * s_azp), ("L.X3", r ** 2 * q4b * s_azp / ze)], 0)
X["X001 I-z'+z [1]"] = ([("FR.5", r ** 2 * lam * tp * s_zzp), ("X2.L", e_t * s_zzp)], 0)
X["X010 I [x]"] = ([("FR.1", FR1_x(0, 1, 0)), ("X3 ret", -r * tp / ze)], 0)
X["X010 I [1]"] = ([("FR.1", FR1_1(0, 1, 0)), ("X3 ret", -r ** 2 * tp * qa * pa / ze), ("FR.4", -r ** 2 * lam * t * qpa)], Q)
X["X010 I-z+a [x]"] = ([("FR.2", -r * t * s_az * qpa / ze), ("X3.L", -r * tp * s_az * qn / ze), ("L.X3", r * q4b * s_az / ze)], 0)
X["X010 I-z+a [1]"] = ([("FR.2", -r ** 2 * t * s_az * qpa / ze), ("X3.L", -r ** 2 * tp * s_az * qa / ze),
                        ("L.X1", -e_lam * s_az), ("L.X3", r ** 2 * q4b * s_az / ze)], 0)
X["X011 I [1]"] = ([("FR.1", FR1_1(0, 1, 1)), ("X1 ret", e_lam * pa), ("L.X2", e_t * qa), ("FR.4", -r ** 2 * lam * t * qpn)], Q)
X["X011 I [x]"] = ([("FR.1", FR1_x(0, 1, 1))], 0)
X["X011 I-z+a [x]"] = ([("FR.2", -r * t * s_az / ze), ("L.X3", r * t * s_az / ze)], 0)
X["X011 I-z+a [1]"] = ([("FR.2", -r ** 2 * t * s_az * qpn / ze), ("X1.L", e_lam * s_az), ("L.X3", r ** 2 * t * s_az * qpa / ze)], 0)
X["X011 I-z'+a [x]"] = ([("FR.2", -r * tp * s_azp / ze), ("L.X3", r * tp * s_azp / ze)], 0)
X["X011 I-z'+a [1]"] = ([("FR.2", -r ** 2 * tp * s_azp * qn / ze), ("X1.L", e_lam * s_azp), ("L.X3", r ** 2 * tp * s_azp * qa / ze)], 0)
X["X100 I [x]"] = ([("FR.1", FR1_x(1, 0, 0)), ("X4 ret", -r * lam * qpn * qn / ze), ("L.X3", -r * q4b * pa / ze)], 0)
X["X100 I [1]"] = ([("FR.1", FR1_1(1, 0, 0)), ("X2 ret", e_t * qa), ("X4 ret", -r ** 2 * lam * qpn * qa / ze),
                    ("L.X1", e_lam * pa), ("L.X3", -r ** 2 * q4b * pa / ze)], Q)
X["X100 I-a+z [x]"] = ([("FR.3", -r * lam * s_az * qpn / ze), ("X4.L", r * lam * qpn * s_az / ze)], 0)
X["X100 I-a+z [1]"] = ([("FR.3", -r ** 2 * lam * s_az * qpa / ze), ("X2.L", -e_t * s_az), ("X4.L", r ** 2 * lam * qpn * s_az / ze)], 0)
X["X101 I [x]"] = ([("FR.1", FR1_x(1, 0, 1)), ("X4 ret", -r * lam * qn / ze), ("L.X3", -r * t * pa / ze)], 0)
X["X101 I [1]"] = ([("FR.1", FR1_1(1, 0, 1)), ("X4 ret", -r ** 2 * lam * qpa * qa / ze), ("L.X3", -r ** 2 * t * pa * qpa / ze)], Q)
X["X101 I-a+z [x]"] = ([("FR.3", -r * lam * s_az / ze), ("X4.L", r * lam * s_az / ze)], 0)
X["X101 I-a+z [1]"] = ([("FR.3", -r ** 2 * lam * s_az * qpn / ze), ("X4.L", r ** 2 * lam * s_az * qpa / ze), ("L.X2", e_t * s_az)], 0)
X["X101 I-z'+z [x]"] = ([("X4.L", -r * lam * s_zzp * qpn / ze), ("L.X4", r * lam * qpn * s_zzp / ze)], 0)
X["X101 I-z'+z [1]"] = ([("X4.L", -r ** 2 * lam * s_zzp * qpa / ze), ("L.X2", -e_t * s_zzp), ("L.X4", r ** 2 * lam * qpn * s_zzp / ze)], 0)
X["X110 I [x]"] = ([("FR.1", FR1_x(1, 1, 0)), ("L.X3", -r * tp * pa / ze), ("L.X4", -r * lam * qpn / ze)], 0)
X["X110 I [1]"] = ([("FR.1", FR1_1(1, 1, 0)), ("L.X3", -r ** 2 * tp * pa * qa / ze), ("L.X2", e_t * qa),
                    ("L.X4", -r ** 2 * lam * qpn * qa / ze)], Q)
X["X111 I [x]"] = ([("FR.1", FR1_x(1, 1, 1)), ("L.X4", -r * lam / ze)], 0)
X["X111 I [1]"] = ([("FR.1", FR1_1(1, 1, 1)), ("L.X1", e_lam * pa), ("L.X4", -r ** 2 * lam * qpa * qa / ze)], Q)

# ------------------------------------------------------------------ section 6: Z = e h
eh = r * e * eps_a                       # coefficient of [x] on T_a (A = 0)
Z1_1, Z1_x = -e_lam * eps_a / ze, -e_lam * eps_a * r * pn / ze
Z2_1, Z2_x = -e_t * eps_z / ze, -e_t * eps_z * r / ze
Z3 = lambda Zp: (-1) ** (1 - Zp) * r ** 2 * lam * tp * eps_z / ze      # times ([1] + r [x])
def Z4(Z, Zp):
    q4_ = {(1, 0): t, (0, 1): tp, (1, 1): q4}[(Z, Zp)]
    swap = {xa: xn, xn: xa}
    q4x = q4_.subs(swap, simultaneous=True) if not isinstance(q4_, sp.Symbol) else q4_
    qh = qn ** (1 - Z) * qpn ** (1 - Zp)
    qhx = qa ** (1 - Z) * qpa ** (1 - Zp)
    return r ** 2 * eps_a * (q4_ * qh - q4x * qhx) / ze ** 2            # times ([1] + r p_n [x])
Zs = {}
Zs["Z000 T_a [1]"] = ([("Z.1", Z1_1), ("Z.7", e_lam * eps_a / ze)], 0)
Zs["Z000 T_a [x]"] = ([("Z.1", Z1_x), ("Z.7", e_lam * eps_a * r * pa / ze)], eh)
Zs["Z000 T_z [1]"] = ([("Z.2", Z2_1), ("Z.3", Z3(0))], 0)
Zs["Z000 T_z [x]"] = ([("Z.2", Z2_x), ("Z.3", r * Z3(0))], 0)
Zs["Z001 T_a [1]"] = ([("Z.1", Z1_1), ("Z.4", Z4(0, 1))], 0)
Zs["Z001 T_a [x]"] = ([("Z.1", Z1_x), ("Z.4", Z4(0, 1) * r * pn), ("Z.9", r * e * eps_a)], eh)
Zs["Z001 T_z [1]"] = ([("Z.3", Z3(1)), ("Z.8", e_t * eps_z / ze)], 0)
Zs["Z001 T_z [x]"] = ([("Z.3", r * Z3(1)), ("Z.8", e_t * eps_z * r / ze)], 0)
Zs["Z001 T_z'a [x]"] = ([("Z.6", -r * e * tp / t * eps_a * eps_z * eps_zp), ("Z.10", r * e * tp / t * eps_a * eps_z * eps_zp)], 0)
Zs["Z010 T_a [1]"] = ([("Z.1", Z1_1), ("Z.4", Z4(1, 0))], 0)
Zs["Z010 T_a [x]"] = ([("Z.1", Z1_x), ("Z.4", Z4(1, 0) * r * pn), ("Z.5", r * e * eps_a)], eh)
Zs["Z011 T_a [1]"] = ([("Z.1", Z1_1), ("Z.4", Z4(1, 1)), ("Z.7", e_lam * eps_a / ze)], 0)
Zs["Z011 T_a [x]"] = ([("Z.1", Z1_x), ("Z.4", Z4(1, 1) * r * pn), ("Z.7", e_lam * eps_a * r * pa / ze)], eh)
Zs["Z100 T_z [1]"] = ([("Z.2", Z2_1), ("Z.8", e_t * eps_z / ze)], 0)
Zs["Z100 T_z [x]"] = ([("Z.2", Z2_x), ("Z.8", e_t * eps_z * r / ze)], 0)
# Z.11 (X3 . F^psi) and Z.12 (X4 . F^psi) vanish identically:
for Zz, Zzp in ((0, 0), (0, 1), (1, 0)):
    qh = qa ** Zz * qpa ** Zzp
    Zs["Z.11 X3.F = 0 (Z,Z')=(%d,%d) [x]" % (Zz, Zzp)] = ([("x.1", -(r ** 2 * pa * qh) / ze), ("1.x", r * qh * r * pa / ze)], 0)
    Zs["Z.11 X3.F = 0 (Z,Z')=(%d,%d) [1]" % (Zz, Zzp)] = ([("x.x", -(r * qh) / ze), ("1.1", r * qh / ze)], 0)
for Zzp in (0, 1):
    Zs["Z.12 X4.F = 0 Z'=%d [x]" % Zzp] = ([("x.1", -(r ** 2 * qpa ** Zzp) / ze), ("1.x", r * qpa ** Zzp * r / ze)], 0)
    Zs["Z.12 X4.F = 0 Z'=%d [1]" % Zzp] = ([("x.x", -(r * qpa ** Zzp) / ze), ("1.1", r * qpa ** Zzp / ze)], 0)

for D in (Y, X, Zs):
    for name, (terms, rhs) in D.items():
        check(name, terms, rhs)

nbad = 0
for name, ok, negok, nneg in results:
    print("  %-48s %s   negative controls (one term's sign flipped) detected: %s (%d)" % (name, "OK" if ok else "FAIL", negok, nneg))
    nbad += (not ok)
print("SUMMARY: %d identities, %d fail; all controls detected: %s" % (len(results), nbad, all(r_[2] for r_ in results if r_[3])))
