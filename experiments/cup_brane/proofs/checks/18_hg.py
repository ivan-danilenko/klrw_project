"""
18 -- is [h, g] = 0 (16 Lemma 3.3's hypothesis)?  h = 11's transport row at the last slot (via 14_onestack),
g = x_a (the labelled dot of the twin; central on C(w') since c(a) occurs once in w').  Also tests
[h, g] = h * (x_a - x_m)  (target dots), i.e. divisibility by zeta.
    sage -python 18_hg.py TYPE RANK RED WORD
"""
import os, sys, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
O14 = importlib.import_module("14_onestack")
L18 = importlib.import_module("18_lib")
log = L18.log


def main(ct, red, word):
    O = O14.OneStack(ct, red, word)
    S, m = O.S, O.m
    (a,) = O.same
    def xd(I, s):
        lab = S.labels(I)
        return S.dotvar(lab, list(lab).index(s) + 1)
    nz, ok = 0, 0
    for I in O.CR():
        row = O.h(I)
        for K, el in row.items():
            hg = el * (xd(K, a) * S.eI(K))          # first h, then g at the target (C_L: slot a)
            gh = (xd(I, a) * S.eI(I)) * el          # g at the source (C_R: slot a), then h
            diff = hg - gh
            if not diff.is_zero():
                nz += 1
                pred = el * ((xd(K, a) - xd(K, m)) * S.eI(K))
                if (diff - pred).is_zero():
                    ok += 1
    log("  %s red %d: components of h with [h, x_a] != 0: %d ; of these equal to h*(x_a - x_m)|target: %d" % ("".join(map(str, word)), red, nz, ok))


if __name__ == "__main__":
    main([sys.argv[1], int(sys.argv[2])], int(sys.argv[3]), [int(ch) for ch in sys.argv[4]])
