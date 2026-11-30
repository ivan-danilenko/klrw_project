"""
23, round 2 -- block ranks of the differential of the minimal resolution (Koszul complex at the cover; copy of 23_dualall.py)
plus the arrow list and, for every type, its envelope set (-> fixed points) and its cup-Ext polynomial.

    sage -python 23_dualall.py 15_data/brane_CASE.json OUT.json [--seed S] [--p P] [--hmax H] [--targets all|cover]

The arrow / relation / recursive Koszul code is copied from 21_dual.py (main(), koszul_rec) without change of method;
21_dual.ModP and 21_top.run are imported.  By 21 Lemma 4.4, dim e_T K_h e_c = number of degree-h generators at T of the
minimal resolution of L_c that are linear, i.e. the diagonal part of Ext^h(L_c, L_T); it is dim Ext^h(L_c, L_T) when
L_c has a linear resolution (B Koszul).  Compared by 23_dualcmp.py with the localisation prediction of 23_dimdual.py.
"""
import os
import sys
import json
import ast
import time
import importlib
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TOP = importlib.import_module("21_top")
DU = importlib.import_module("21_dual")
FX = importlib.import_module("23_fixed")
log = TOP.log
from sage.all import matrix  # noqa: E402


def main():
    path, out = sys.argv[1], sys.argv[2]
    a = sys.argv
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 11
    p = int(a[a.index("--p") + 1]) if "--p" in a else 2147483629
    hmax = int(a[a.index("--hmax") + 1]) if "--hmax" in a else 16
    t0 = time.time()
    R = TOP.run(path, seed=seed, p=p)
    Lx, types, result = R["Lx"], R["types"], R["result"]
    F = Lx.F
    tl = sorted(set(T for (T, a_) in result))
    shift = R["shift"]
    mult = defaultdict(Counter)
    for (T, a_), c in result.items():
        for h, m in c.items():
            mult[T][h] += m
    cover = [T for T in tl if mult[T][0]][0]
    # envelope sets
    br = json.load(open(path))
    ct = ast.literal_eval(br["cartan"]) if isinstance(br["cartan"], str) else br["cartan"]
    elements = dict(ast.literal_eval(br["elements"]) if isinstance(br["elements"], str) else br["elements"])
    ideals = ast.literal_eval(br["ideals"]) if isinstance(br["ideals"], str) else br["ideals"]
    wt = {int(k): FX.wlabel(FX.weight_of_ideal(ct, int(br["kL"]), [elements[q] for q in J]), ct) for k, J in ideals.items()}
    env = defaultdict(set)
    for v in R["verts"]:
        for (_, T, a_) in R["summ"][v]:
            env[T].add(v[0])

    def sandwich(T1, T2, m):
        s1, g1 = types[T1]
        s2, g2 = types[T2]
        X = Lx.basis(s1, s2, m)[0]
        vs = []
        for j in range(len(X)):
            ej = [F(0)] * len(X)
            ej[j] = F(1)
            vs.append(Lx.mul(Lx.mul(g1, ej, s1, s1, s2, 0, m), g2, s1, s2, s2, m, 0))
        return vs
    arrow = {}
    for T1 in tl:
        for T2 in tl:
            vs = [v for v in sandwich(T1, T2, 1 + shift[T1] - shift[T2]) if any(v)]
            if not vs:
                continue
            arrow[(T1, T2)] = [list(r) for r in matrix(F, vs).row_space().basis()]
    letters = defaultdict(list)
    for (T1, T2), vs in arrow.items():
        for i in range(len(vs)):
            letters[(T1, T2)].append((T1, T2, i))
    out_arrows = defaultdict(list)
    for (T1, T2) in arrow:
        out_arrows[T1].append(T2)
    log("  arrows: %d pairs, dims %s [%.0fs]" % (len(arrow), dict(Counter(len(v) for v in arrow.values())), time.time() - t0))

    def vec_of(l):
        return arrow[(l[0], l[1])][l[2]]
    pcache = {}

    def mul_lazy(x, y, s1, s2, s3, m1, m2):
        e1 = Lx.basis(s1, s2, m1)[0]
        e2 = Lx.basis(s2, s3, m2)[0]
        nout = len(Lx.basis(s1, s3, m1 + m2)[0])
        o = [F(0)] * nout
        for i, x_ in enumerate(x):
            if not x_:
                continue
            for j, y_ in enumerate(y):
                if not y_:
                    continue
                key = (s1, s2, s3, m1, m2, i, j)
                if key not in pcache:
                    v = Lx.vec(e1[i] * e2[j], s1, s3, m1 + m2)
                    pcache[key] = [(k, c) for k, c in enumerate(v) if c]
                ab = x_ * y_
                for k, c in pcache[key]:
                    o[k] += ab * c
        return o

    def mdeg(T1, T2, k):
        return k + shift[T1] - shift[T2]
    MP = DU.ModP(p)
    Rel = defaultdict(list)
    for T1 in tl:
        for T3 in tl:
            paths = [(l1, l2) for T2 in out_arrows[T1] if (T2, T3) in arrow
                     for l1 in letters[(T1, T2)] for l2 in letters[(T2, T3)]]
            if not paths:
                continue
            s1, s3 = types[T1][0], types[T3][0]
            imgs = [mul_lazy(vec_of(l1), vec_of(l2), s1, types[l1[1]][0], s3, mdeg(T1, l1[1], 1), mdeg(l1[1], T3, 1))
                    for (l1, l2) in paths]
            M = matrix(F, imgs)
            for kv in M.left_kernel().basis():
                Rel[(T1, T3)].append({pq: int(c) for pq, c in zip(paths, kv) if c})
    pcache.clear()
    log("  relations: %d [%.0fs]" % (sum(len(v) for v in Rel.values()), time.time() - t0))
    p_ = MP.p
    perp = {}
    for T0 in tl:
        for T2 in tl:
            paths = [(l1, l2) for T1 in out_arrows[T0] if (T1, T2) in arrow
                     for l1 in letters[(T0, T1)] for l2 in letters[(T1, T2)]]
            if not paths:
                continue
            idx = {pq: i for i, pq in enumerate(paths)}
            rows = [{idx[pq]: c for pq, c in r.items()} for r in Rel.get((T0, T2), [])]
            kp = MP.rref(rows)
            ann = []
            for f in range(len(paths)):
                if f in kp:
                    continue
                w = {f: 1}
                for q, pr in kp.items():
                    if f in pr:
                        w[q] = (-pr[f]) % p_
                ann.append(w)
            perp[(T0, T2)] = (idx, ann)

    def koszul_rec(target):
        """copied from 21_dual.koszul_rec (perp precomputed once)"""
        K = {0: {target: [None]}}
        K[1] = {}
        for T0 in tl:
            ls = letters.get((T0, target), [])
            if ls:
                K[1][T0] = [{(l, 0): 1} for l in ls]
        for h in range(2, hmax + 1):
            Kh = {}
            prev, prev2 = K[h - 1], K[h - 2]
            for T0 in tl:
                unk = [(l, i) for T1 in out_arrows[T0] for l in letters[(T0, T1)] for i in range(len(prev.get(T1, [])))]
                if not unk:
                    continue
                uidx = {u: t for t, u in enumerate(unk)}
                cond = defaultdict(dict)
                for (l, i), t in uidx.items():
                    T1 = l[1]
                    for (l2, j), c in prev[T1][i].items():
                        T2 = l2[1]
                        idx, ann = perp[(T0, T2)]
                        q = idx[(l, l2)]
                        for ai, w in enumerate(ann):
                            if q in w:
                                key = (T2, j, ai)
                                cond[key][t] = (cond[key].get(t, 0) + c * w[q]) % p_
                piv = MP.rref(list(cond.values()))
                sols = []
                for f in range(len(unk)):
                    if f in piv:
                        continue
                    v = {unk[f]: 1}
                    for q, pr in piv.items():
                        if f in pr:
                            v[unk[q]] = (-pr[f]) % p_
                    sols.append(v)
                if sols:
                    Kh[T0] = sols
            if not Kh:
                break
            K[h] = Kh
        return K
    # ---- 23 round 2: block ranks of the Koszul differential at the cover (= of the minimal resolution, 21 Lemma 4.4(b))
    K = koszul_rec(cover)
    ok = all({h: len(K[h][T]) for h in K if T in K[h]} == {h: m for h, m in mult[T].items()} for T in tl)
    log("  check: Koszul spaces at the cover = minimal-resolution multiplicities: %s" % ok)
    blocks = []
    for h in sorted(K):
        if h == 0:
            continue
        for T0, sols in K[h].items():
            for l in [l for T1 in out_arrows[T0] for l in letters[(T0, T1)]]:
                T1 = l[1]
                n1 = len(K[h - 1].get(T1, []))
                if not n1:
                    continue
                M = matrix(F, len(sols), n1)
                for r, v in enumerate(sols):
                    for (ll, i), c in v.items():
                        if ll == l:
                            M[r, i] += c
                blocks.append((T0, T1, h, len(sols), n1, M.rank()))
    from collections import Counter as _C
    full = sum(1 for b in blocks if b[5] == min(b[3], b[4]))
    zero = sum(1 for b in blocks if b[5] == 0)
    log("  blocks (arrow T0 -> T1, degree h): %d; of maximal rank min(dims) %d; zero %d; other %d" % (
        len(blocks), full, zero, len(blocks) - full - zero))
    log("  (m0, m1, rank) distribution: %s" % dict(_C((b[3], b[4], b[5]) for b in blocks)))
    typed = {}
    for T in tl:
        h0 = min(mult[T])
        co = [0] * ((max(mult[T]) - h0) // 2 + 1)
        for h, m in mult[T].items():
            co[(h - h0) // 2] += m
        typed[str(T)] = {"fixed": sorted(wt[k] for k in env[T]), "ext": [h0, co]}
    for b in blocks:
        if b[5] != min(b[3], b[4]):
            log("    non-maximal: %s %s %s" % (b, typed[str(b[0])], typed[str(b[1])]))
    json.dump({"types": typed, "blocks": blocks}, open(out, "w"))
    log("total %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
