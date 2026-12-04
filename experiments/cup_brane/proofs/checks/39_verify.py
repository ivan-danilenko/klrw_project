"""
39 -- stage (d): verification of the complex to the standard of 26 Lemma 26.15, block by block for a range of first
types, with an engine of a DIFFERENT seed (new random value sets) than the construction:

  (1) components: every arrow element Z_TU used is non-zero (a non-zero value mod P proves it), lies in g_T A g_U
      (g_T Z = Z = Z g_U checked on M_{x_T}), and has the arrow degree 1 + N_{x_T} - N_{x_U} (delta = 1 coset);
  (R) the relations of 39_data/rel_CASE.json.gz HOLD among the explicit elements: for every block (T, V) and every row mu,
      sum_U mu_U Z_TU Z_UV vanishes at all classes at the Q base points; and the relation space is the whole relation
      space: rank of the 2-paths (compressed, mod P) = k - dim R (a lower bound of the rank over Q);
  (d2) d^2 = 0: for every source summand x (of a type T0 in the range) and every target z two levels down, the vector
      v(T1) = sum_{y of type T1} c_xy c_yz (over the middles) (i) lies in R(T0, T2) EXACTLY (rational arithmetic: its
      image in Q^{mids}/R is zero, with the quotient coordinates of 39_koszul.quotient_coords), and (ii) the element
      sum_T1 v(T1) Z_T0T1 Z_T1T2 vanishes at all classes at the Q base points (evaluation form, new seed);
  negative controls: one relation coefficient flipped (must fail (R)); one component doubled (must fail (d2)).
Conditions (3) (injective generator maps, exact) and (4) (counts = (26.6)) are checked by 39_koszul.py on the written file.

    sage -python 39_verify.py CASE --types a:b [--seed S] [--ctl-flip] [--ctl-double] [--pred FILE]
Output: PARTS/<case>_verify/<a>_<b>.json.gz (statistics) and the log.
"""
import os
import sys
import time
import random
import importlib
from fractions import Fraction
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
X = importlib.import_module("39_lib")
I = importlib.import_module("39_idem")
R_ = importlib.import_module("39_rel")
P = X.P


def main():
    a = sys.argv[1:]
    case = a[0]
    if "--pred" in a:
        X.print_pred(a[a.index("--pred") + 1])
    lo, hi = (int(x) for x in a[a.index("--types") + 1].split(":"))
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 4039
    ctl_flip = "--ctl-flip" in a
    ctl_double = "--ctl-double" in a
    C = X.Case(case, Q=8, seed=seed)
    E = C.E
    hi = min(hi, C.n)
    arr = R_.load_arrow_table(case)
    relf = X.jload(os.path.join(X.DATA, "rel_%s.json.gz" % case))
    kz = X.jload(os.path.join(X.DATA, "kosz_%s.json.gz" % case))
    summ = [tuple(s) for s in kz["summands"]]
    comps = kz["components"]
    X.log("%s: types %d..%d, seed %d (construction used seed 39), %d summands, %d components" % (
        case, lo, hi, seed, len(summ), len(comps)))
    # complement idempotents with THIS seed (39_idem.py CASE --seed S writes them to PARTS/<case>_s<S>_G/)
    Gnew = I.Gstore("%s_s%d" % (case, seed)) if C.n > C.nW else None
    outc = defaultdict(list)          # src -> [(tgt, coeff)]
    for (s, t, c, T0, T1) in comps:
        outc[s].append((t, Fraction(c)))
    if ctl_double:
        # double the first component whose source has a type in the range and level >= 2
        for i, (s, t, c, T0, T1) in enumerate(comps):
            if lo <= T0 < hi and summ[s][1] >= 2:
                outc[s] = [(tt, cc * 2 if tt == t else cc) for tt, cc in outc[s]]
                X.log("CONTROL: component %d -> %d (types %d -> %d) doubled" % (s, t, T0, T1))
                break
    srcs_by_type = defaultdict(list)
    for x, (T, h, r) in enumerate(summ):
        srcs_by_type[T].append(x)
    stat = Counter()
    base_cache = R_.LRU(60000)
    rnd = random.Random(seed)
    flipped = False

    def Zfull(T, U):
        return X.arrow_op(C, T, U, arr[(T, U)][0], Gnew)

    def Zbase(U, V):
        z = base_cache.get2((U, V))
        if z is None:
            z = E.base(Zfull(U, V))
            base_cache.put((U, V), z)
        return z
    t0 = time.time()
    for T in range(lo, hi):
        s = C.st[T]
        A = {}
        for U in C.out[T]:
            Z = Zfull(T, U)
            A[U] = Z
            # (1) components
            stat["(1) Z_TU != 0 (exact: a non-zero value): %s" % bool(Z)] += 1
            if not C.whole[T]:
                GZ = E.sym(E.comp(Gnew(T), Z), s)
                stat["(1) g_T Z = Z: %s" % (set(GZ) == set(Z) and all((GZ[k] == Z[k]).all() for k in Z))] += 1
            if not C.whole[U]:
                ZG = E.sym(E.comp(Z, Gnew(U)), s)
                stat["(1) Z g_U = Z: %s" % (set(ZG) == set(Z) and all((ZG[k] == Z[k]).all() for k in Z))] += 1
            d = arr[(T, U)][0]
            cos = [c for c in X.cosets(E.adj, s, C.st[U]) if c["d"] == d]
            stat["(1) the coset of Z has delta = 1 (degree 1 + o_T - o_U): %s" % (len(cos) == 1 and cos[0]["delta"] == 1)] += 1
        mids = defaultdict(list)
        for U in C.out[T]:
            for V in C.out[U]:
                mids[V].append(U)
        vecs = {}
        for V in sorted(mids):
            Us = sorted(mids[V])
            key = "%d,%d" % (T, V)
            assert relf["mids"][key] == Us
            if V == T:
                # diagonal block: the identity class needs more points than the Q base points (its coefficient is a
                # linear form in up to 12 run sums): all classes at 24 random points of the full orbits
                fulls = [E.sym(E.comp(A[U], Zfull(U, V)), s) for U in Us]
                keys = sorted(set(kk for f_ in fulls for kk in f_))
                # 4 points on each of the Q orbits (the base point and 3 random ones): the colour-symmetric parts of
                # the identity coefficient are constant on an orbit, so every orbit must be met
                pts = []
                for q in range(E.Q):
                    pts += [q * E.nG + E.e] + [q * E.nG + g for g in rnd.sample(range(E.nG), 3)]
                vec = {U: np.concatenate([f_[kk].reshape(-1)[pts] if kk in f_ else np.zeros(len(pts), dtype=np.int64)
                                          for kk in keys]) for U, f_ in zip(Us, fulls)}
            else:
                cbs = [E.comp_base(A[U], Zbase(U, V), s, None) for U in Us]
                keys = sorted(set(kk for cb in cbs for kk in cb))
                vec = {U: np.concatenate([cb[kk] if kk in cb else np.zeros(E.Q, dtype=np.int64) for kk in keys])
                       for U, cb in zip(Us, cbs)}
            vecs[V] = vec
            rows = relf["rel"][key]
            ok = True
            for ir, row in enumerate(rows):
                acc = np.zeros_like(next(iter(vec.values())))
                for U, c in row:
                    cm = X.fr_mod(c)
                    if ctl_flip and not flipped and ir == 0 and len(row) >= 2 and U == row[1][0]:
                        cm = (P - cm) % P
                        flipped = True
                        X.log("CONTROL: block %s, first relation, the coefficient of the path through %d flipped" % (
                            key, U))
                        stat["control flip applied at block %s" % key] += 1
                    acc = (acc + cm * vec[U]) % P
                if acc.any():
                    ok = False
            stat["(R) all relations of the block hold: %s" % ok] += 1
            # completeness: rank of the 2-paths = k - dim R
            m = len(Us) + 4
            cm_ = R_.compress([vec[U] for U in Us], m, rnd)
            rk, _ = X.rank_mod(cm_)
            okr = (rk == len(Us) - len(rows))
            stat["(R) rank of the 2-paths = k - dim R: %s" % okr] += 1
            if not okr and stat["printed rank failures"] < 5:
                stat["printed rank failures"] += 1
                X.log("   rank failure at block %s (diagonal %s): rank %d, k %d, dim R %d" % (key, V == T, rk, len(Us),
                                                                                         len(rows)))
        # (d2) for every source summand of type T
        qc = {}
        for x in srcs_by_type[T]:
            h = summ[x][1]
            if h < 2:
                continue
            acc = defaultdict(lambda: defaultdict(Fraction))    # z -> {T1: coeff}
            for (y, c1) in outc[x]:
                T1 = summ[y][0]
                for (z, c2) in outc[y]:
                    acc[z][T1] += c1 * c2
            for z, v in acc.items():
                T2 = summ[z][0]
                key = "%d,%d" % (T, T2)
                v = {T1: c for T1, c in v.items() if c != 0}
                stat["(d2) components (source, target)"] += 1
                if not v:
                    stat["(d2) coefficient vector zero"] += 1
                    continue
                Us = relf["mids"][key]
                if key not in qc:
                    fr = []
                    ui = {U: i for i, U in enumerate(Us)}
                    for row in relf["rel"][key]:
                        r = [Fraction(0)] * len(Us)
                        for U, c in row:
                            r[ui[U]] = Fraction(c)
                        fr.append(r)
                    qc[key] = quotient(Us, fr)
                coords = qc[key]
                img = defaultdict(Fraction)
                for T1, c in v.items():
                    for j, cc in coords[Us.index(T1)]:
                        img[j] += c * cc
                exact = not any(c != 0 for c in img.values())
                stat["(d2) (i) the coefficient vector lies in R(T0,T2) (exact): %s" % exact] += 1
                vec = vecs[T2]
                tot = np.zeros_like(next(iter(vec.values())))
                for T1, c in v.items():
                    tot = (tot + X.fr_mod(c) * vec[T1]) % P
                stat["(d2) (ii) d^2 vanishes in the evaluation form: %s" % (not tot.any())] += 1
        if (T - lo + 1) % 50 == 0 or T + 1 == hi:
            el = time.time() - t0
            X.log("  types %d..%d done (%.1f s, %.3f s/type); %s" % (lo, T + 1, el, el / (T - lo + 1),
                                                                    {k: v for k, v in stat.items() if v}))
    X.log("RESULT %s verify types %d..%d (seed %d)%s:" % (case, lo, hi, seed,
                                                       " CONTROL" if (ctl_flip or ctl_double) else ""))
    for k, v in sorted(stat.items()):
        X.log("   %9d  %s" % (v, k))
    od = os.path.join(X.PARTS, "%s_verify%s" % (case, "_ctl" if (ctl_flip or ctl_double) else ""))
    os.makedirs(od, exist_ok=True)
    X.jdump(dict(case=case, lo=lo, hi=hi, seed=seed, stat=dict(stat)), os.path.join(od, "%d_%d.json.gz" % (lo, hi)))


def quotient(Us, rows):
    """quotient coordinates of Q^{Us}/R (copy of 39_koszul.quotient_coords, Fractions only)"""
    k = len(Us)
    M = [r[:] for r in rows]
    piv = []
    r = 0
    for c in range(k):
        pr = next((i for i in range(r, len(M)) if M[i][c] != 0), None)
        if pr is None:
            continue
        M[r], M[pr] = M[pr], M[r]
        iv = 1 / M[r][c]
        M[r] = [x * iv for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [x - f * y for x, y in zip(M[i], M[r])]
        piv.append(c)
        r += 1
    npv = [j for j in range(k) if j not in piv]
    cidx = {j: t for t, j in enumerate(npv)}
    out = []
    for j in range(k):
        if j in cidx:
            out.append([(cidx[j], Fraction(1))])
        else:
            rr = piv.index(j)
            out.append([(cidx[jj], -M[rr][jj]) for jj in npv if M[rr][jj] != 0])
    return out


if __name__ == "__main__":
    main()
