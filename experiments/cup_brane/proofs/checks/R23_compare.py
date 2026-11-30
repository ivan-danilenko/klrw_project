"""
R23 (referee) -- compare the referee's zero-fibre components (R23_zerofibre.py JSON) with
  (a) the combinatorial rules of 23 sections 3.2 / 4, re-implemented here from the text (not importing 23_rank2 / 23_modelD),
  (b) the author's zero-fibre JSON (23_data/gt_*.json, gtD_*.json), by (fixed set, dim K),
  (c) other runs of R23_zerofibre.py (variants), by the homogeneous ideal of K (exact equality of components).

    python3 R23_compare.py A N ZF_JSON [AUTHOR_JSON]
    python3 R23_compare.py D N ZF_JSON [AUTHOR_JSON]
    python3 R23_compare.py same ZF1 ZF2 [PERM]        (PERM e.g. 1,3,2,4: relabel the fixed points of ZF1 by i -> PERM[i])
Pure Python.
"""
import sys
import json
import itertools
from collections import Counter


def setpartitions(xs):
    xs = list(xs)
    if not xs:
        yield []
        return
    first, rest = xs[0], xs[1:]
    for p in setpartitions(rest):
        yield [[first]] + p
        for i in range(len(p)):
            yield p[:i] + [[first] + p[i]] + p[i + 1:]


def modelA(n):
    """text of 23 section 3.2: (L, pi), pi partition of N = [n] - L into m >= 2 blocks, blocks of size >= 2 pairwise
    aligned; dim K = |N| + m - 4; fixed points e_a ^ e_b, a, b in different blocks"""
    out = []
    for r in range(n + 1):
        for L in itertools.combinations(range(1, n + 1), r):
            N = [i for i in range(1, n + 1) if i not in L]
            for p in setpartitions(N):
                if len(p) < 2:
                    continue
                big = [b for b in p if len(b) >= 2]
                if any(not (max(b) < min(c) or max(c) < min(b)) for b, c in itertools.combinations(big, 2)):
                    continue
                blk = {i: j for j, b in enumerate(p) for i in b}
                fx = tuple(sorted("%d%d" % (a, b) for a, b in itertools.combinations(sorted(N), 2) if blk[a] != blk[b]))
                out.append({"L": L, "pi": sorted(tuple(sorted(b)) for b in p), "dim": len(N) + len(p) - 4, "fixed": fx})
    return out


def modelD(n):
    """text of 23 section 4: (F, H with signs, pi), pi a partition of P = [n] - F - H into blocks of size >= 2, blocks
    pairwise aligned, max F < min P; d = |H| + sum(2|B| - 1) - 1; fixed points e_{sign j} (j in H), e_{+-j} (j in P)"""
    out = []
    for roles in itertools.product("FHP", repeat=n):
        F = [j + 1 for j in range(n) if roles[j] == "F"]
        H = [j + 1 for j in range(n) if roles[j] == "H"]
        P = [j + 1 for j in range(n) if roles[j] == "P"]
        if F and P and max(F) > min(P):
            continue
        parts = [p for p in setpartitions(P) if all(len(b) >= 2 for b in p)]
        for p in parts:
            if any(not (max(b) < min(c) or max(c) < min(b)) for b, c in itertools.combinations(p, 2)):
                continue
            for sg in itertools.product((1, -1), repeat=len(H)):
                d = len(H) + sum(2 * len(b) - 1 for b in p) - 1
                if d < 0:
                    continue
                fx = tuple(sorted(["%+d" % (s * h) for h, s in zip(H, sg)] + ["%+d" % j for j in P] + ["%+d" % -j for j in P]))
                out.append({"F": F, "H": list(zip(H, sg)), "pi": p, "dim": d, "fixed": fx})
    return out


def main():
    a = sys.argv[1:]
    if a[0] == "same":
        z1, z2 = json.load(open(a[1])), json.load(open(a[2]))
        if len(a) > 3:
            perm = [int(x) for x in a[3].split(",")]
            rel = lambda f: tuple(sorted("".join(sorted(str(perm[int(c) - 1]) for c in x)) for x in f))
            k1 = Counter((rel(v["fixed"]), v["dimK"]) for v in z1)
            k2 = Counter((tuple(sorted(v["fixed"])), v["dimK"]) for v in z2)
            print("%d vs %d components; (fixed set, dim) multisets equal after relabelling %s: %s" % (
                len(z1), len(z2), perm, k1 == k2))
            k0 = Counter((tuple(sorted(v["fixed"])), v["dimK"]) for v in z1)
            print("   without relabelling equal: %s; components with the same fixed set in both: %d" % (
                k0 == k2, sum((k0 & k2).values())))
            return
        s1 = set(tuple(v["ideal"]) for v in z1)
        s2 = set(tuple(v["ideal"]) for v in z2)
        print("%d vs %d components; identical sets of ideals: %s (common %d)" % (len(s1), len(s2), s1 == s2, len(s1 & s2)))
        return
    typ, n, zf = a[0], int(a[1]), json.load(open(a[2]))
    M = modelA(n) if typ == "A" else modelD(n)
    mine = Counter((tuple(sorted(v["fixed"])), v["dimK"]) for v in zf)
    mod = Counter((t["fixed"], t["dim"]) for t in M)
    print("%s n=%d: referee zero fibre %d components, model (re-implemented from the text) %d" % (typ, n, len(zf), len(M)))
    print("  (fixed set, dim) multisets equal: %s" % (mine == mod))
    if mine != mod:
        print("  zero fibre only:", dict(mine - mod))
        print("  model only:", dict(mod - mine))
    if len(a) > 3:
        au = json.load(open(a[3]))
        if typ == "A":
            fa = Counter((tuple(sorted("".join(str(int(i) + 1) for i in T) for T in g["fixed"])), g["dimK"]) for g in au)
        else:
            fa = Counter((tuple(sorted("%+d" % int(l) for l in g["fixed"])), g["dimK"]) for g in au)
        print("  author's zero-fibre JSON: %d components; (fixed set, dim) multiset equal to referee's: %s" % (len(au), fa == mine))
    print("  all components conormal (referee check):", all(all(v["conormal"]) for v in zf))


if __name__ == "__main__":
    main()
