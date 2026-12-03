"""
37 -- POST HOC (written after the outcome of P37.2 on sl_6 w3, where the orbit rule with disjoint excursion pairs failed at
1248 coordinates): the generalised orbit rule.

For an inversion-free 2-path T -> U -> V at a pair all of whose delta=2 cosets are inversion-free, and D in Delta_2:
let t_0 be the identity Mackey term (composite d2 o d1) and S_{K_D} the group of permutations of the positions of v
inside the pieces of D (strands of one run of s_T ending in one run of s_V).  Generalised orbit rule: the Mackey terms
landing at D are exactly the DISTINCT images w(t_0), w in S_{K_D} (distinct as products of linear factors up to sign),
so x_D(U) = (sum of the distinct images)/c_D(Psi_D).  Reported: #distinct images vs #Mackey terms, and the sum vs x.

    sage -python 37_orbit2.py CASE
"""
import os
import sys
import time
import random
import itertools
import importlib
from collections import Counter, defaultdict
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("37_lib")
RL = L.RL
T0 = time.time()


def canon_term(num, den):
    """a canonical form of the rational function num/den (products of linear factors): sorted unordered factors and the
    sign from orienting every Euler factor increasingly"""
    sg = 1
    fn, fd = [], []
    for f in num:
        if f[0] == "-":
            sg *= 1 if f[1] < f[2] else -1
            fn.append(("-", min(f[1], f[2]), max(f[1], f[2])))
        elif f[0] == "+":
            fn.append(("+", min(f[1], f[2]), max(f[1], f[2])))
        else:
            fn.append(f)
    for f in den:
        if f[0] == "-":
            sg *= 1 if f[1] < f[2] else -1
            fd.append(("-", min(f[1], f[2]), max(f[1], f[2])))
        elif f[0] == "+":
            fd.append(("+", min(f[1], f[2]), max(f[1], f[2])))
        else:
            fd.append(f)
    return (sg, tuple(sorted(fn)), tuple(sorted(fd)))


def main():
    case = sys.argv[1]
    C = L.Case(case, need_rel=False)
    P = C.pairs()
    rnd = random.Random(55)
    stat = Counter()
    for (T, V), Us in sorted(P.items()):
        if not (C.whole[T] and C.whole[V] and all(C.whole[U] for U in Us)):
            continue
        s, v = C.st[T], C.st[V]
        cos = L.Cosets(C.adj, s, v)
        D2 = cos.delta2()
        if not D2:
            continue
        fD = [L.FastMove(C.adj, s, v, c["d"]) for c in D2]
        if any(f.ncc for f in fD):
            continue
        keys = [tuple(c["d"]) for c in D2]
        kidx = {k: j for j, k in enumerate(keys)}
        rid_s, rid_v = RL.run_id(s), RL.run_id(v)
        for U in Us:
            M1, M2 = C.move(T, U), C.move(U, V)
            if M1.ncc or M2.ncc:
                continue
            m1 = L.FastMove(C.adj, s, C.st[U], M1.d)
            m2 = L.FastMove(C.adj, C.st[U], v, M2.d)
            terms = defaultdict(list)
            for (k1, n1, e1) in m1.terms:
                for (k2, n2, e2) in m2.terms:
                    k = L.norm_key(tuple(k2[k1[p]] for p in range(len(k1))), s)
                    if k in kidx:
                        terms[k].append(([L._relabel(f, k2) for f in n1] + n2, [L._relabel(f, k2) for f in e1] + e2))
            n0 = [L._relabel(f, m2.d) for f in m1.num] + m2.num
            e0 = [L._relabel(f, m2.d) for f in m1.den] + m2.den
            idk = L.norm_key(tuple(m2.d[m1.d[p]] for p in range(len(s))), s)
            pt = rnd.sample(range(1, 10 ** 6), len(s))
            for j, (kk, f, c) in enumerate(zip(keys, fD, D2)):
                if idk != kk:
                    continue
                tl = terms.get(kk, [])
                x = sum((L.term_value(nn, dd, pt) for nn, dd in tl), Fraction(0)) / \
                    L.term_value(f.id_term[1], f.id_term[2], pt)
                # pieces of D in v-positions
                pieces = defaultdict(list)
                for p in range(len(s)):
                    if s[p] > 0:
                        pieces[(rid_s[p], rid_v[c["d"][p]])].append(c["d"][p])
                groups = [sorted(g) for g in pieces.values() if len(g) > 1]
                imgs = {}
                for combo in itertools.product(*[list(itertools.permutations(g)) for g in groups]):
                    w = list(range(len(s)))
                    for g, img in zip(groups, combo):
                        for a, b_ in zip(g, img):
                            w[a] = b_
                    nn = [L._relabel(ff, w) for ff in n0]
                    dd = [L._relabel(ff, w) for ff in e0]
                    key = canon_term(nn, dd)
                    imgs.setdefault(key, (nn, dd))
                tot = sum((L.term_value(nn, dd, pt) for nn, dd in imgs.values()), Fraction(0)) / \
                    L.term_value(f.id_term[1], f.id_term[2], pt)
                mset = Counter(canon_term(nn, dd) for nn, dd in tl)
                same = (set(mset) == set(imgs) and all(v_ == 1 for v_ in mset.values()))
                stat["generalised orbit rule: terms = distinct images %s, sum = x %s, |orbit| %d" % (
                    same, tot == x, len(imgs))] += 1
    print("[%.1fs] RESULT %s (POST HOC):" % (time.time() - T0, case))
    for k, v_ in sorted(stat.items()):
        print("   %s: %d" % (k, v_))


if __name__ == "__main__":
    main()
