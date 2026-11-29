"""
R19 -- 18 Cor. 3.0' (06 Conjecture H for every word with every colour at most twice): for every slot k with a twin,
(*) for the prefix w_{<=k} with my h_H (R19_prop30), i.e. the one-step map Gamma^(k) is a chain map; at slots without twin
(*) is Phi_k = F_k (h = 0), checked too.  Words: arbitrary (M2) words (any number of twin slots).
    sage -python R19_conjH.py TYPE RANK RED WORD [WORD ...]
"""
import sys, os, importlib
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
P30 = importlib.import_module("R19_prop30")
L = P30.L


def star_no_twin(ct, red, w):
    S = L.Setup(ct, red, w)
    m = len(w)
    nb = 0
    for I in L.subsets(m):
        if m not in I:
            continue
        F = {J: v for J, v in S.d(I).items() if m not in J}
        lhs = {I - {m}: S.Phi(I, m)}
        if P30.add(S, (1, lhs), (-1, F)):
            nb += 1
    return nb


def main(ct, red, word):
    out = []
    for k in range(1, len(word) + 1):
        w = word[:k]
        twins = [s for s in range(1, k) if w[s - 1] == w[k - 1]]
        if not twins:
            if any(w[s - 1] in [w[x - 1] for x in range(1, s)] for s in range(1, k + 1)) or k == len(word):
                nb = star_no_twin(ct, red, w)
                out.append("k=%d (no twin) Phi_k = F_k: %d failing" % (k, nb))
            continue
        res = P30.run(ct, red, w)
        out.append("k=%d (twin %d) (*) with h_H: %d failing; G = E Gamma_H (RL): %d failing" % (
            k, twins[0], res["(*) with h_H"], res["block RL: G(w)_RL = (G'(x)1) h_H  [Prop 3.0(b)]"]))
    print("WORD %s (%s red %d): %s" % ("".join(map(str, word)), "".join(map(str, ct)), red, " ; ".join(out)))


if __name__ == "__main__":
    t, rank, red = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    for wd in sys.argv[4:]:
        main([t, rank], red, tuple(int(ch) for ch in wd))
