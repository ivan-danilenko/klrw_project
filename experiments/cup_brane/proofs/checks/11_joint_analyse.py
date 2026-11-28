"""
Analysis of the joint solutions (11_data/joint_*.json from 11_joint.py): the correction dh of the
homotopy (relative to the transport of the tree terms of the prefix) at a step after a cyclic step,
compared with the non-tree ("cyclic") terms of the prefix differential d' (the prefix file):

  for every dh bijection sigma at I -> J and every j in Same - I with sigma(j) = m (the left strand of j
  goes to -m): the candidate prefix term is the bijection tau = sigma o (j m) at V = I - m + j -> K = J - sigma(m)
  ... and we list whether the prefix differential has a term (tree or extra) with that bijection.

Coefficients are printed in labelled source dots (x<slot>).

    sage -python 11_joint_analyse.py JOINTFILE PREFIXFILE
"""
import sys, os, json, importlib
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L6 = importlib.import_module("06_lib")
L11 = importlib.import_module("11_lib")


def lab_poly(C, I, mono, coeff):
    """klrw monomial (positional names at std I) -> labelled polynomial (Lab ring)."""
    S = C.S
    e = S.D(int(coeff))
    for nm, p in mono.items():
        e *= S.D(nm) ** p
    return C.conv_poly(C.Lb.std(frozenset(I)), e)


def main(jpath, ppath):
    J = json.load(open(jpath))
    ct, red, word = J["type"], J["red"], tuple(int(c) for c in J["word"])
    C = L11.Ctx(ct, red, word)
    m = len(word)
    c = word[-1]
    same = [a for a in range(1, m) if word[a - 1] == c]
    P = json.load(open(ppath))
    Cp = L11.Ctx(ct, red, word[:-1])
    # prefix terms grouped by (V, K, tau), with labelled coefficients
    pre = defaultdict(lambda: Cp.P.zero())
    for src, tgt, sg, mono, cf in P["terms"]:
        pre[(frozenset(src), frozenset(tgt), tuple(sg))] += lab_poly(Cp, src, mono, cf)
    tree = set()
    for I in L6.subsets(m - 1):
        for K, sigma, mono, sign in Cp.S.stack.terms_from(I):
            tree.add((I, K, tuple(sigma)))
    dh = defaultdict(lambda: C.P.zero())
    for I, Jt, sg, mono, cf in J["dh_terms"]:
        dh[(frozenset(I), frozenset(Jt), tuple(sg))] += lab_poly(C, I, mono, cf)
    print("{} red {}: {} correction bijections; prefix: {} terms, {} non-tree bijections".format(
        "".join(map(str, word)), red, len(dh), len(pre), sum(1 for k in pre if k not in tree)))
    for (I, Jt, sg), f in sorted(dh.items(), key=lambda kv: (sorted(kv[0][0]), sorted(kv[0][1]))):
        js = [j for j in same if j not in I and sg[j - 1] == m]
        line = "  dh {:>14} -> {:<14} {:<24} {}".format(L11.fmt(I), L11.fmt(Jt), L11.cyc(sg), L11.poly_str(f))
        print(line)
        for j in js:
            V = (I - {m}) | {j}
            tau = list(sg[:m - 1])
            tau[j - 1] = sg[m - 1]
            tau = tuple(tau)
            K = frozenset(tau[x - 1] for x in V) - {tau[j - 1]}
            key = (V, K, tau)
            if key in pre:
                kind = "tree" if key in tree else "EXTRA"
                print("      <- j={}: prefix term {} {} -> {} {} : {}".format(j, kind, L11.fmt(V), L11.fmt(K), L11.cyc(tau), L11.poly_str(pre[key])))
            else:
                print("      <- j={}: no prefix term with bijection {} at {} -> {}".format(j, L11.cyc(tau), L11.fmt(V), L11.fmt(K)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
