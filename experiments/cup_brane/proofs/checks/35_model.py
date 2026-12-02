"""
35 -- the smallest model: sl_3, black strands 1, 2, 1 (no red strand), state x = (1, 2, 1).  All parameters kept.
Checks (polynomial representation of 01 Def. A.2 through R32_lib.Rep; faithful):
  * the delta = 0 coset x -> t = (1, 1, 2) is unique, inversion-free; lambda = -r_1 t_12 (Gysin formula and operator);
  * g_T := e_x - a b / lambda  equals  psi_1 psi_2 psi_1 / (r_1 t_12),  eps = a b / lambda equals -psi_2 psi_1 psi_2/(r_1 t_12);
  * both idempotent, orthogonal;
  * negative controls: lambda replaced by +r_1 t_12, and the summand through t' = (2, 1, 1) used instead of t: detected.
The case "A2" is registered in R32_lib.CT at run time (in memory only; no file is changed).

    sage -python 35_model.py
"""
import os
import sys
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
X = importlib.import_module("35_lib")
RL = X.RL
RL.CT["A2_model"] = ("A", 2)


def main():
    O = X.Ops("A2_model", 3, keep=True)
    R = O.rep
    x, t, t2 = (1, 2, 1), (1, 1, 2), (2, 1, 1)
    cos = RL.double_cosets(O.adj, x, t)
    print("cosets x -> t: deltas", sorted(c["delta"] for c in cos))
    c0 = [c for c in cos if c["delta"] == 0]
    assert len(c0) == 1 and min(c["delta"] for c in cos) == 0
    d = c0[0]["d"]
    print("move d =", d, "ncc =", X.ncc_of(x, d))
    a = O.phi_M(x, t, d)
    b = O.phi_M(t, x, X.inverse(d))
    lam = O.scalar_on(R.comp(b, a), t)
    lam_closed = X.make_move(R, t, x, X.inverse(d)).id_formula()
    print("lambda (operator) =", lam, "; Gysin formula =", lam_closed, "; equal:", lam == lam_closed)
    rt = R.r(1) * R.t(1, 2)
    print("lambda == -r_1 t_12:", lam == -rt)
    eps = {k: v / lam for k, v in R.comp(a, b).items()}
    gT = R.lin((1, {R.ident: R.one}), (-1, eps))
    w121 = R.word(x, [1, 2, 1])[0]
    w212 = R.word(x, [2, 1, 2])[0]
    print("g_T == psi1 psi2 psi1/(r_1 t_12):", R.equal(gT, {k: v / rt for k, v in w121.items()}))
    print("eps == -psi2 psi1 psi2/(r_1 t_12):", R.equal(eps, {k: -v / rt for k, v in w212.items()}))
    print("g_T idempotent:", R.equal(R.comp(gT, gT), gT), "; eps idempotent:", R.equal(R.comp(eps, eps), eps),
          "; orthogonal:", R.comp(gT, eps) == {} and R.comp(eps, gT) == {})
    # negative controls
    bad = R.lin((1, {R.ident: R.one}), (1, eps))
    print("control (wrong sign of lambda) detected:", not R.equal(bad, {k: v / rt for k, v in w121.items()})
          and not R.equal(R.comp(bad, bad), bad))
    cos2 = [c for c in RL.double_cosets(O.adj, x, t2) if c["delta"] == 0]
    d2 = cos2[0]["d"]
    a2 = O.phi_M(x, t2, d2)
    b2 = O.phi_M(t2, x, X.inverse(d2))
    lam2 = O.scalar_on(R.comp(b2, a2), t2)
    eps2 = {k: v / lam2 for k, v in R.comp(a2, b2).items()}
    g2 = R.lin((1, {R.ident: R.one}), (-1, eps2))
    print("other summand (through 2 1 1): lambda =", lam2, "; e - eps' == psi2 psi1 psi2/(-r_1 t_12):",
          R.equal(g2, {k: -v / rt for k, v in w212.items()}))
    print("control (summand through 2 1 1 in place of 1 1 2) detected:",
          not R.equal(g2, {k: v / rt for k, v in w121.items()}))


if __name__ == "__main__":
    main()
