"""
21 -- Task C: the quadratic dual of the basic algebra on the types of the minimal resolution, and the Koszul complex.

    sage -python 21_dual.py 15_data/brane_A3_w2.json [--seed S] [--hmax H]

Uses 21_top.run (decomposition into types, normalisation of the representatives, positivity checked there).
With e = sum of the representatives g_T of the types occurring in the minimal resolution, B = eAe (basic, graded by q):
  V   = B_1  : for each ordered pair (T, T') with Hom(P_T, P_T')_1 != 0 one arrow a_{TT'} (the space is 0- or 1-dim.,
               checked in 21_top);
  R   = ker(B_1 (x)_{B_0} B_1 -> B_2), computed by klrw products mod p;
  K_h = intersection of V^i R V^j (the Koszul spaces = (B^!_h)^*), computed blockwise by (start, end);
and dim e_T K_h e_cover is compared with the multiplicities of the minimal resolution (P_T in degree h).
Negative control: the same with R replaced by 0 in the 2-cycle blocks (start = end).
Also: shortest-path distance z_T from T to the cover in the arrow quiver, against the lowest degree of Ext(L, L_T).
"""
import os
import sys
import importlib
from collections import defaultdict, Counter, deque

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TOP = importlib.import_module("21_top")
log = TOP.log
from sage.all import matrix  # noqa: E402


# ------------------------------------------------------------------------------------------ mod-p sparse linear algebra
class ModP:
    def __init__(self, p):
        self.p = p

    def rref(self, rows):
        """rows: list of dicts col -> int; returns dict pivot -> normalised row (fully reduced)"""
        p = self.p
        piv = {}
        for r in rows:
            r = {k: v % p for k, v in r.items() if v % p}
            for q, pr in piv.items():
                if q in r:
                    c = r[q]
                    for k, v in pr.items():
                        r[k] = (r.get(k, 0) - c * v) % p
                    r = {k: v for k, v in r.items() if v}
            if not r:
                continue
            q = min(r)
            inv = pow(r[q], p - 2, p)
            r = {k: v * inv % p for k, v in r.items()}
            for q2 in list(piv):
                if q in piv[q2]:
                    c = piv[q2][q]
                    nr = dict(piv[q2])
                    for k, v in r.items():
                        nr[k] = (nr.get(k, 0) - c * v) % p
                    piv[q2] = {k: v for k, v in nr.items() if v}
            piv[q] = r
        return piv

    def intersection(self, B1, B2):
        if not B1 or not B2:
            return []
        p = self.p
        rows = defaultdict(dict)
        n1 = len(B1)
        for i, v in enumerate(B1):
            for k, c in v.items():
                rows[k][i] = (rows[k].get(i, 0) + c) % p
        for j, v in enumerate(B2):
            for k, c in v.items():
                rows[k][n1 + j] = (rows[k].get(n1 + j, 0) - c) % p
        piv = self.rref(list(rows.values()))
        nun = n1 + len(B2)
        free = [t for t in range(nun) if t not in piv]
        out = []
        for f in free:
            sol = {f: 1}
            for q, pr in piv.items():
                if f in pr:
                    sol[q] = (-pr[f]) % p
            vec = defaultdict(int)
            for t, c in sol.items():
                if t < n1 and c:
                    for k, x in B1[t].items():
                        vec[k] = (vec[k] + c * x) % p
            vec = {k: v for k, v in vec.items() if v}
            if vec:
                out.append(vec)
        return list(self.rref(out).values())


def main(path, seed=11, hmax=10, p=2147483629, gencheck=True):
    R = TOP.run(path, seed=seed, p=p)
    Lx, types, result = R["Lx"], R["types"], R["result"]
    F = Lx.F
    tl = sorted(set(T for (T, a) in result))
    shift = R["shift"]
    mult = defaultdict(Counter)
    for (T, a), c in result.items():
        for h, m in c.items():
            assert a - shift[T] == h
            mult[T][h] += m
    cover = [T for T in tl if mult[T][0]]
    assert len(cover) == 1, cover
    cover = cover[0]
    log("  cover type: %d (state %s)" % (cover, types[cover][0]))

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
    # arrows
    arrow = {}
    for T1 in tl:
        for T2 in tl:
            vs = [v for v in sandwich(T1, T2, 1 + shift[T1] - shift[T2]) if any(v)]
            if not vs:
                continue
            rk = matrix(F, vs).rank()
            if rk != 1:
                log("  B_1(%d, %d) has dimension %d: all basis vectors kept as arrows" % (T1, T2, rk))
            basis_rows = matrix(F, vs).row_space().basis()
            arrow[(T1, T2)] = [list(r) for r in basis_rows]
    letters = defaultdict(list)          # (T1, T2) -> list of letters (T1, T2, i)
    for (T1, T2), vs in arrow.items():
        for i in range(len(vs)):
            letters[(T1, T2)].append((T1, T2, i))
    out_arrows = defaultdict(list)
    in_arrows = defaultdict(list)
    for (T1, T2) in arrow:
        out_arrows[T1].append(T2)
        in_arrows[T2].append(T1)
    nlet = sum(len(v) for v in letters.values())
    log("  arrows (B_1, normalised degree 1) among the %d types: %d pairs, %d letters; dims %s" % (
        len(tl), len(arrow), nlet, dict(Counter(len(v) for v in arrow.values()))))
    def vec_of(l):
        return arrow[(l[0], l[1])][l[2]]
    pcache = {}
    def mul_lazy(x, y, s1, s2, s3, m1, m2):
        """x in (e_s1 A e_s2)_m1, y in (e_s2 A e_s3)_m2 (dense lists); products of basis elements computed on demand"""
        e1 = Lx.basis(s1, s2, m1)[0]
        e2 = Lx.basis(s2, s3, m2)[0]
        nout = len(Lx.basis(s1, s3, m1 + m2)[0])
        out = [F(0)] * nout
        for i, a in enumerate(x):
            if not a:
                continue
            for j, b in enumerate(y):
                if not b:
                    continue
                key = (s1, s2, s3, m1, m2, i, j)
                if key not in pcache:
                    v = Lx.vec(e1[i] * e2[j], s1, s3, m1 + m2)
                    pcache[key] = [(k, c) for k, c in enumerate(v) if c]
                ab = a * b
                for k, c in pcache[key]:
                    out[k] += ab * c
        return out
    def mdeg(T1, T2, k):
        return k + shift[T1] - shift[T2]
    # relations R: for each (T1, T3), the length-2 paths and their images in (eAe)_2
    MP = ModP(p)
    Rel = defaultdict(list)       # (T1, T3) -> list of relation vectors {(l1, l2): c}
    npaths = 0
    gen_ok = True
    for T1 in tl:
        for T3 in tl:
            paths = [(l1, l2) for T2 in out_arrows[T1] if (T2, T3) in arrow
                     for l1 in letters[(T1, T2)] for l2 in letters[(T2, T3)]]
            if gencheck:
                full = [v for v in sandwich(T1, T3, mdeg(T1, T3, 2)) if any(v)]
                dim_full = matrix(F, full).rank() if full else 0
            else:
                dim_full = None
            if not paths:
                if dim_full:
                    gen_ok = False
                continue
            s1, s3 = types[T1][0], types[T3][0]
            imgs = []
            for (l1, l2) in paths:
                T2 = l1[1]
                s2 = types[T2][0]
                imgs.append(mul_lazy(vec_of(l1), vec_of(l2), s1, s2, s3, mdeg(T1, T2, 1), mdeg(T2, T3, 1)))
            npaths += len(paths)
            M = matrix(F, imgs)
            for kv in M.left_kernel().basis():
                Rel[(T1, T3)].append({pq: int(c) for pq, c in zip(paths, kv) if c})
            if gencheck and M.rank() != dim_full:
                gen_ok = False
    nrel = sum(len(v) for v in Rel.values())
    log("  length-2 paths: %d; quadratic relations: %d; eBe generated in degree 1 up to degree 2: %s" % (npaths, nrel, gen_ok if gencheck else "not checked"))

    def koszul_rec(Rel, hmax, target):
        """Koszul spaces ending at `target`, stored recursively: a basis vector of K_h e at T0 is a dict
        {(letter l: T0 -> T1, i): c}, i indexing the basis of K_{h-1} e at T1.  Condition for h >= 2: expanding one more
        level, for every block (T0, T2) and every basis vector j of K_{h-2} e at T2 the coefficients over the length-2
        prefixes (l, l') lie in R, i.e. are orthogonal to R^perp."""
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
        K = {0: {target: [None]}}        # one basis vector (the idempotent) at the target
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
    if "--rec" in sys.argv:
        Kc = koszul_rec(Rel, hmax, cover)
        dimsc = defaultdict(Counter)
        for h, Kh in Kc.items():
            for T, vs in Kh.items():
                dimsc[T][h] += len(vs)
        agree_c = all(dimsc[T] == mult[T] for T in tl)
        badc = [(T, dict(dimsc[T]), dict(mult[T])) for T in tl if dimsc[T] != mult[T]]
        log("  [recursive at-cover algorithm] e_T K_h e_cover == multiplicities of the minimal resolution, all types: %s %s" % (agree_c, badc[:5]))
        log("  [recursive at-cover algorithm] total dim of K e_cover by h: %s" % dict(sorted(Counter({h: sum(len(v) for v in Kh.values()) for h, Kh in Kc.items()}).items())))
        Rel2 = {k: (v if k[0] != k[1] else []) for k, v in Rel.items()}
        Kc2 = koszul_rec(Rel2, hmax, cover)
        d2 = defaultdict(Counter)
        for h, Kh in Kc2.items():
            for T, vs in Kh.items():
                d2[T][h] += len(vs)
        log("  [recursive at-cover algorithm] negative control (2-cycle relations dropped): agreement %s" % all(d2[T] == mult[T] for T in tl))
        return dict(K=Kc, mult=mult)

    def koszul_at(Rel, hmax, target):
        """Koszul spaces ending at `target` only: K_h e = (V (x) K_{h-1} e) & (R (x) V^{h-2}) e.  For each block (T0, T2)
        the annihilator R^perp of the relations in the space of length-2 paths gives the linear conditions."""
        p_ = MP.p
        perp = {}
        for T0 in tl:
            for T2 in tl:
                paths = [(l1, l2) for T1 in out_arrows[T0] if (T1, T2) in arrow
                         for l1 in letters[(T0, T1)] for l2 in letters[(T1, T2)]]
                if not paths:
                    continue
                idx = {pq: i for i, pq in enumerate(paths)}
                rels = [{idx[pq]: c for pq, c in r.items()} for r in Rel.get((T0, T2), [])]
                piv = MP.rref(rels)
                free = [i for i in range(len(paths)) if i not in piv]
                # annihilator: for each pivot row r (x_q = -sum_f r_f x_f) ... use: R^perp = {w : w . r = 0 for r in R}
                # basis of R^perp: solve the transposed system
                rows = [dict(r) for r in piv.values()]
                # w . r = 0 for each relation row r  <=>  kernel of the matrix with rows = relation rows
                kp = MP.rref(rows)
                fr = [i for i in range(len(paths)) if i not in kp]
                ann = []
                for f in fr:
                    w = {f: 1}
                    for q, pr in kp.items():
                        if f in pr:
                            w[q] = (-pr[f]) % p_
                    ann.append(w)
                perp[(T0, T2)] = (paths, idx, ann)
        K = {0: {target: [{(): 1}]}}
        for h in range(1, hmax + 1):
            Kh = {}
            prev = K[h - 1]
            for T0 in tl:
                cand = []          # basis of V (x) K_{h-1} e starting at T0
                for T1 in out_arrows[T0]:
                    for l in letters[(T0, T1)]:
                        for vec in prev.get(T1, []):
                            cand.append({(l,) + pth: c for pth, c in vec.items()})
                if not cand:
                    continue
                if h == 1:
                    Kh[T0] = list(MP.rref(cand).values())
                    continue
                # conditions: for each (T2, tail), the coefficients over the length-2 prefixes from T0 to T2 lie in R
                cond = defaultdict(dict)     # (T2, tail, annihilator index) -> {candidate index: value}
                for ci, vec in enumerate(cand):
                    for pth, c in vec.items():
                        l1, l2 = pth[0], pth[1]
                        T2 = l2[1]
                        paths, idx, ann = perp[(T0, T2)]
                        j = idx[(l1, l2)]
                        tail = pth[2:]
                        for ai, w in enumerate(ann):
                            if j in w:
                                key = (T2, tail, ai)
                                cond[key][ci] = (cond[key].get(ci, 0) + c * w[j]) % p_
                piv = MP.rref(list(cond.values()))
                free = [t for t in range(len(cand)) if t not in piv]
                sols = []
                for f in free:
                    coeffs = {f: 1}
                    for q, pr in piv.items():
                        if f in pr:
                            coeffs[q] = (-pr[f]) % p_
                    v = defaultdict(int)
                    for t, a in coeffs.items():
                        for pth, c in cand[t].items():
                            v[pth] = (v[pth] + a * c) % p_
                    v = {k: x for k, x in v.items() if x}
                    if v:
                        sols.append(v)
                if sols:
                    Kh[T0] = list(MP.rref(sols).values())
            if not Kh:
                break
            K[h] = Kh
        return K
    if "--atcover" in sys.argv:
        Kc = koszul_at(Rel, hmax, cover)
        dimsc = defaultdict(Counter)
        for h, Kh in Kc.items():
            for T, vs in Kh.items():
                dimsc[T][h] += len(vs)
        agree_c = all(dimsc[T] == mult[T] for T in tl)
        badc = [(T, dict(dimsc[T]), dict(mult[T])) for T in tl if dimsc[T] != mult[T]]
        log("  [at-cover algorithm] e_T K_h e_cover == multiplicities of the minimal resolution, all types: %s %s" % (agree_c, badc[:5]))
        Rel2 = {k: (v if k[0] != k[1] else []) for k, v in Rel.items()}
        Kc2 = koszul_at(Rel2, hmax, cover)
        d2 = defaultdict(Counter)
        for h, Kh in Kc2.items():
            for T, vs in Kh.items():
                d2[T][h] += len(vs)
        log("  [at-cover algorithm] negative control (2-cycle relations dropped): agreement %s" % all(d2[T] == mult[T] for T in tl))
        return dict(K=Kc, mult=mult)

    def koszul(Rel, hmax):
        K = {1: {key: [{(l,): 1} for l in ls] for key, ls in letters.items()}}
        K[2] = {key: list(MP.rref(v).values()) for key, v in Rel.items() if v}
        for h in range(3, hmax + 1):
            Kh = {}
            prev = K[h - 1]
            for T in tl:
                for T2 in tl:
                    left = []
                    for T1 in out_arrows[T]:
                        for l in letters[(T, T1)]:
                            for vec in prev.get((T1, T2), []):
                                left.append({(l,) + pth: c for pth, c in vec.items()})
                    right = []
                    for T3 in in_arrows[T2]:
                        for l in letters[(T3, T2)]:
                            for vec in prev.get((T, T3), []):
                                right.append({pth + (l,): c for pth, c in vec.items()})
                    inter = MP.intersection(left, right)
                    if inter:
                        Kh[(T, T2)] = inter
            if not Kh:
                break
            K[h] = Kh
        return K
    K = koszul(Rel, hmax)
    dims = defaultdict(Counter)
    tot = Counter()
    for h, Kh in K.items():
        for (T, T2), vs in Kh.items():
            tot[h] += len(vs)
            if T2 == cover:
                dims[T][h] += len(vs)
    dims[cover][0] += 1
    agree = all(dims[T] == mult[T] for T in tl)
    bad = [(T, dict(dims[T]), dict(mult[T])) for T in tl if dims[T] != mult[T]]
    log("  dim K_h (all endpoints, h >= 1) = %s" % dict(tot))
    log("  e_T K_h e_cover == multiplicities of the minimal resolution, all types: %s %s" % (agree, bad[:5]))
    # negative control: drop the relations at start = end (the 2-cycle relations)
    Rel2 = {k: (v if k[0] != k[1] else []) for k, v in Rel.items()}
    K2 = koszul(Rel2, hmax)
    dims2 = defaultdict(Counter)
    for h, Kh in K2.items():
        for (T, T2), vs in Kh.items():
            if T2 == cover:
                dims2[T][h] += len(vs)
    dims2[cover][0] += 1
    log("  negative control (2-cycle relations dropped): agreement %s" % all(dims2[T] == mult[T] for T in tl))
    # distances to the cover
    dist = {cover: 0}
    dq = deque([cover])
    while dq:
        T = dq.popleft()
        for T1 in in_arrows[T]:
            if T1 not in dist:
                dist[T1] = dist[T] + 1
                dq.append(T1)
    zok = all(min(mult[T]) == dist.get(T) for T in tl)
    log("  lowest degree of Ext(L, L_T) = distance from T to the cover in the arrow quiver, all types: %s" % zok)
    # 2-cycles: how many relations per vertex, and the shape of the relation spaces
    shape = Counter()
    for (T1, T3), vs in Rel.items():
        shape[("cycle" if T1 == T3 else "square", sum(len(letters[(T1, T2)]) * len(letters[(T2, T3)]) for T2 in out_arrows[T1] if (T2, T3) in arrow), len(vs))] += 1
    log("  relation blocks (kind, #paths, #relations): %s" % dict(sorted(shape.items())))
    return dict(K=K, arrow=arrow, Rel=Rel, mult=mult, dims=dims, types=types, tl=tl, cover=cover, R=R)


if __name__ == "__main__":
    path = sys.argv[1]
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 11
    hmax = int(sys.argv[sys.argv.index("--hmax") + 1]) if "--hmax" in sys.argv else 14
    main(path, seed, hmax, gencheck="--nogen" not in sys.argv)
