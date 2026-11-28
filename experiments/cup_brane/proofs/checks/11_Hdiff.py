"""
Where Conjecture H fails and H+ holds: the failing components of the chain-map equation for the formula
H at step k, and the terms of H+ that are not in H (06 Def. 8.1).

    sage -python 11_Hdiff.py TYPE RANK RED WORD [k]
"""
import sys, os, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L6 = importlib.import_module("06_lib")

ct = [sys.argv[1], int(sys.argv[2])]; red = int(sys.argv[3]); word = tuple(int(c) for c in sys.argv[4])
S = L6.Setup(ct, red, word)
k = int(sys.argv[5]) if len(sys.argv) > 5 else S.m
for plus in (False, True):
    L6.SHARED = plus
    cache = {}
    def G(I):
        if I not in cache:
            cache[I] = L6.step_formula_row(S, I, k)
        return cache[I]
    bad = L6.is_chain_map(S, L6.d_mixed(S, k - 1), G, L6.d_mixed(S, k))
    print("formula", "H+" if plus else "H", ": failing components", len(bad), [(L6.fmt_set(I), L6.fmt_set(K)) for I, K in bad][:12])
L6.SHARED = False
H = {I: L6.step_formula_row(S, I, k) for I in L6.subsets(S.m) if k in I}
L6.SHARED = True
Hp = {I: L6.step_formula_row(S, I, k) for I in L6.subsets(S.m) if k in I}
print("terms of H+ - H:")
for I in sorted(H, key=lambda I: (len(I), sorted(I))):
    for J in sorted(set(H[I]) | set(Hp[I]), key=sorted):
        dif = Hp[I].get(J, S.KLRW.zero()) - H[I].get(J, S.KLRW.zero())
        if not dif.is_zero():
            for sigma, w, coeff in L6.terms_of(S, I, J, dif):
                print("   {:>12} -> {:<12} sigma {:<22} len {:2d}  {}".format(L6.fmt_set(I), L6.fmt_set(J), L6.cycles_str(sigma), len(w), coeff.factor()))
