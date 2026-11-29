"""
F09: the explicit vertex twists of the restated 09 Corollary 11.2 equal 12's ext_sign (12_lib.ext_sign):
  (i)  U in a:        (-1)^{|U|}
  (ii) U in b':       (-1)^{|U| + |U_Y|}
  (iii y), y in J:    (-1)^{|U|} (-1)^{#{z in U_X outer to y}}        (y not in U, target U - p + y)
  (iii y), y in K':   (-1)^{|U|} (-1)^{#{z in U_Y inner to y}}
at every vertex of every adjacent step (any colour multiplicities) of the cases given.
    python3 F09_extsign.py A 3 2  D 4 1 ...
"""
import sys, os, importlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("12_lib")


def run(t, rank, node):
    P = L.Poset.minuscule(t, rank, node)
    ctx = L.Ctx(P)
    n_ok = n_all = 0
    for (J, p) in P.adjacent_steps():
        st = L.StepData(ctx, J, p)
        S, T = st.S, st.T
        J = frozenset(J); Kp = st.Kp
        for U in S.vertices():
            if p not in U:
                n_all += 1; n_ok += L.ext_sign(S, U, T, U) == (-1) ** len(U)
                continue
            n_all += 1; n_ok += L.ext_sign(S, U, T, U) == (-1) ** (len(U) + len(U & Kp))
            for y in J | Kp:
                if y in U:
                    continue
                U2 = (U - {p}) | {y}
                if y in J:
                    mine = (-1) ** len(U) * (-1) ** sum(1 for z in U & J if S.slot_of[z] > S.slot_of[y])
                else:
                    mine = (-1) ** len(U) * (-1) ** sum(1 for z in U & Kp if S.slot_of[z] < S.slot_of[y])
                n_all += 1; n_ok += L.ext_sign(S, U, T, U2, {p: y}) == mine
    print("%s%d w%d: %d of %d signs agree" % (t, rank, node, n_ok, n_all), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    for i in range(0, len(a), 3):
        run(a[i], int(a[i + 1]), int(a[i + 2]))
