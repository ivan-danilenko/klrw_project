"""
R32 -- the coefficient-2 example of 32 §4(4): D_4 omega_1, T = W1 W1 1 1 2 3 4 2.  Own code: for every neighbour U the
identity component Id_U (closed formula, or Phi_TU Phi_UT where d has inversions), the full operator of Phi_TU Phi_UT on
M_s (components), the relation space from the rule, and R31's D(T) (read-only).  Also checks the individual claims:
  * the four merges of the two 2's have Id = N_U/(y_4 - y_7), alternating sum of numerators (y_4 - y_7)^2;
  * the pure-dot 2-cycles c_6 = -(e_1(11) + y_4 + y_7), c_56 = e_1(11), c_21 = y_4;
  * the relation c_0 - c_2 + c_3 - c_4 - c_6 - 2 c_21 - c_56 = 0 (as OPERATORS, not only identity components).

    sage -python R32_two.py
"""
import os
import sys
from fractions import Fraction
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R32_lib as L  # noqa: E402


def main():
    case = "D4_w1"
    P0, whole = L.load_case(case)
    st = [L.parse_state(x) for x in P0["states"]]
    T = [i for i, s in enumerate(st) if L.state_text(s) == "W1 W1 1 1 2 3 4 2"][0]
    aset = set(tuple(a) for a in P0["arrows"])
    Us = sorted(b for (a, b) in aset if a == T and (b, a) in aset)
    print("T =", T, L.state_text(st[T]), "neighbours", Us)
    R = L.Rep(case, len(st[T]), keep=False)
    y = R.y

    def G(X):
        return R.from_json(st[X], P0["g_json"][X])

    def Phi(X, Y, M):
        opd, _ = R.word(st[X], L.bubble(M.d))
        opw, _ = R.word(st[Y], L.bubble(M.wU))
        return R.comp(R.comp(G(X), opd), R.comp(opw, G(Y)))
    s = st[T]
    cyc = {}
    for U in Us:
        M = L.Move(R, s, st[U])
        MU = L.Move(R, st[U], s)
        c = R.sym(R.comp(Phi(T, U, M), Phi(U, T, MU)), s)
        cyc[U] = c
        idc = c.get(R.ident, R.zero)
        al = R.sym(R.from_json(s, P0["arrow_json"]["%d->%d" % (T, U)]), s)
        lam = R.ratio_const(al, R.sym(Phi(T, U, M), s))
        print("U=%3d %-22s ncc=%d fT=%d fU=%d lambda=%s  Id = %s   other components: %s" % (
            U, L.state_text(st[U]), M.ncc, M.fT, M.fU, lam, idc.factor() if idc else 0,
            sorted(str(k) for k in c if k != R.ident)))
        if not M.ncc:
            assert M.id_formula() == idc
    rel = L.jload(os.path.join(HERE, "R31_data", "rel_%s.json.gz" % case))
    print("R31 D(T):", rel["rel"].get("%d,%d" % (T, T)))
    # the claimed relation, as operators
    claim = {0: 1, 2: -1, 3: 1, 4: -1, 6: -1, 21: -2, 56: -1}
    if set(claim) <= set(Us):
        tot = R.lin(*[(c, cyc[U]) for U, c in claim.items()])
        print("claimed relation c_0 - c_2 + c_3 - c_4 - c_6 - 2c_21 - c_56 as operators:", "ZERO" if not tot else tot)
        # negative control: coefficient 1 instead of 2
        claim2 = dict(claim)
        claim2[21] = -1
        tot2 = R.lin(*[(c, cyc[U]) for U, c in claim2.items()])
        print("control (coefficient 1 at c_21):", "ZERO (not detected)" if not tot2 else "non-zero (detected)")
        merges = [U for U in (0, 2, 3, 4)]
        nums = [cyc[U].get(R.ident) * (y[4] - y[7]) for U in merges]
        print("numerators N_0, N_2, N_3, N_4:", [n.factor() for n in nums])
        print("N_0 - N_2 + N_3 - N_4 =", (nums[0] - nums[1] + nums[2] - nums[3]).factor())
        print("c_0 - c_2 + c_3 - c_4 (operator):", R.lin((1, cyc[0]), (-1, cyc[2]), (1, cyc[3]), (-1, cyc[4])))
        for U in (6, 21, 56):
            print("c_%d:" % U, cyc[U])


if __name__ == "__main__":
    main()
