"""
27 -- type A: which W-translates of Richardson varieties are components?  Test of the rule
   components = { w R(u, v) : w in W_GT, u <= v },   W_GT = the 2^{n-1} permutations whose one-line word
   w(1) w(2) ... w(n) is obtained by inserting 1, 2, ..., n successively at the left or the right end
   (the Borel subalgebras w b w^{-1} containing h that are adapted to the Gelfand-Tsetlin chain; Kostant-Wallach),
compared with 23's components of Gr(2,4), Gr(2,5), Gr(2,6), Gr(3,6) (fixed set + dim, and IP).

    python3 27_gtborel.py
"""
import os, json, itertools, importlib.util
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("rip27", os.path.join(HERE, "27_richardson_ip.py"))
RIP = importlib.util.module_from_spec(spec); spec.loader.exec_module(RIP)


def gt_words(n):
    out = [[1]]
    for m in range(2, n + 1):
        out = [[m] + w for w in out] + [w + [m] for w in out]
    return [tuple(w) for w in out]


def gale_leq(S, T):
    return all(a <= b for a, b in zip(sorted(S), sorted(T)))


def run(k, n, fn):
    subsets = [frozenset(c) for c in itertools.combinations(range(1, n + 1), k)]
    # Richardson R(u, v): fixed points = Gale interval [u, v]; dim = |v| - |u| in length (sum of entries difference)
    ell = {S: sum(S) - k * (k + 1) // 2 for S in subsets}
    rich = []
    for u in subsets:
        for v in subsets:
            if gale_leq(u, v):
                rich.append((frozenset(S for S in subsets if gale_leq(u, S) and gale_leq(S, v)), ell[v] - ell[u], (u, v)))
    d = json.load(open(os.path.join(HERE, "23_data", fn)))
    comps = d["comps"]
    if isinstance(comps, dict):
        comps = list(comps.values())
    geo = {}
    for c in comps:
        fixed = c.get("fixed") or list((c.get("per") or c.get("eta")).keys())
        geo[(frozenset(frozenset(int(ch) for ch in p) for p in fixed), c["dimK"])] = c
    def translates(words):
        res = {}
        for wd in words:
            w = {i + 1: wd[i] for i in range(n)}
            for fs, dim, uv in rich:
                key = (frozenset(frozenset(w[i] for i in S) for S in fs), dim)
                res.setdefault(key, uv)
        return res
    allw = list(itertools.permutations(range(1, n + 1)))
    T_all = translates(allw)
    T_gt = translates(gt_words(n))
    comp_keys = set(geo)
    a = len(set(T_gt) & comp_keys)
    b = len(set(T_gt) - comp_keys)
    c = len(comp_keys - set(T_gt))
    d_all = len(set(T_all) & comp_keys)
    print("Gr(%d,%d): components %d | translates by all W: %d distinct, %d components | by W_GT (%d words): %d distinct, "
          "%d components, %d NOT components, components missed: %d" % (k, n, len(comps), len(T_all), d_all,
          len(gt_words(n)), len(T_gt), a, b, c))
    if b:
        ex = [sorted(''.join(map(str, sorted(S))) for S in key[0]) for key in list(set(T_gt) - comp_keys)[:3]]
        print("   e.g. not components:", ex)


for k, n, fn in [(2, 4, "hyp_A4.json"), (2, 5, "hyp_A5.json"), (2, 6, "hyp_A6.json"), (3, 6, "ip_A_3_6.json")]:
    run(k, n, fn)
