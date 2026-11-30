"""
23 -- the combinatorial model for D_n omega_1 (G/P = Q^{2n-2} in P^{2n-1}), compared with computed types.

    python3 23_modelD.py N [--fixed FIXED_JSON] [--gt GT_JSON] [--probe-log LOG]

Model (conjectural, 23 section 4):  coordinates y_{+-1..+-n}, Q = {sum_j y_j y_{-j} = 0}.  A type is a triple
  F  (indices j with y_j = y_{-j} = 0),  H (indices with exactly one of y_{+-j} = 0, with the sign of the surviving one),
  pi (a partition of P = [n] \\ (F u H) into blocks of size >= 2),
subject to: the blocks of pi are pairwise aligned (max B < min B' or max B' < min B), and max F < min P (vacuous if F or
P is empty), and the support H u P is non-empty with K non-empty (P empty => H non-empty).
  K = { y : y_j = 0 (j in F), y_{-sigma j} = 0 (j in H), sum_{j in B} y_j y_{-j} = 0 for every block B },
  d = dim K = |H| + sum_B (2|B| - 1) - 1,  local IH of the affine cone at 0:  l(s) = prod_B (1 + s^{|B|-1}),
  IP(K) = sum_k l_k s^k [d - 2k + 1]  (hard Lefschetz decomposition, primitive part l),
  Ext polynomial = t^{codim K} IP(K; t^2),  codim K = 2n - 2 - d.   Fixed points: e_{sigma j} (j in H), e_{+-j} (j in P).
Pure Python.
"""
import sys
import json
import itertools
from collections import Counter

R = None


def setparts(s):
    s = list(s)
    if not s:
        yield []
        return
    a = s[0]
    for p in setparts(s[1:]):
        for i in range(len(p)):
            yield p[:i] + [[a] + p[i]] + p[i + 1:]
        yield [[a]] + p


def aligned(blocks):
    return all(max(b) < min(c) or max(c) < min(b) for b, c in itertools.combinations(blocks, 2))


def pmul(a, b):
    r = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            r[i + j] += x * y
    return r


def ip(d, blocks):
    l = [1]
    for B in blocks:
        f = [0] * len(B)
        f[0] += 1
        f[len(B) - 1] += 1
        l = pmul(l, f)
    out = [0] * (d + 1)
    for k, c in enumerate(l):
        if c and 2 * k > d:
            raise ValueError("primitive part above the middle")
        for j in range(k, d - k + 1):
            out[j] += c
    return out


def model(n, rule="aligned"):
    out = []
    idx = list(range(1, n + 1))
    for roles in itertools.product("FHP", repeat=n):
        F = [j for j in idx if roles[j - 1] == "F"]
        H = [j for j in idx if roles[j - 1] == "H"]
        P = [j for j in idx if roles[j - 1] == "P"]
        if len(P) == 1:
            continue
        if not P and not H:
            continue
        if rule == "aligned" and F and P and max(F) > min(P):
            continue
        parts = [p for p in setparts(P) if all(len(b) >= 2 for b in p)] if P else [[]]
        for p in parts:
            if rule == "aligned" and not aligned(p):
                continue
            for signs in itertools.product((1, -1), repeat=len(H)):
                d = len(H) + sum(2 * len(b) - 1 for b in p) - 1
                fixed = sorted([("+" if s > 0 else "-") + str(h) for h, s in zip(H, signs)] +
                               ["+%d" % j for j in P] + ["-%d" % j for j in P])
                out.append({"F": F, "H": list(zip(H, signs)), "blocks": [tuple(b) for b in p], "dimK": d,
                            "codim": 2 * n - 2 - d, "ip": ip(d, p), "fixed": fixed})
    return out


def main():
    n = int(sys.argv[1])
    M = model(n)
    tot = sum(sum(t["ip"]) for t in M)
    byh = Counter()
    for t in M:
        for j, c in enumerate(t["ip"]):
            byh[t["codim"] + 2 * j] += c
    print("D_%d omega_1 model: %d types, total multiplicity %d" % (n, len(M), tot))
    print("predicted terms by h:", [byh[h] for h in range(0, 4 * n - 3)])
    pred = Counter((t["codim"], tuple(t["ip"])) for t in M)
    a = sys.argv[2:]
    while a:
        o = a.pop(0)
        if o == "--gt":
            gt = json.load(open(a.pop(0)))
            lab = lambda l: ("+" if l > 0 else "-") + str(abs(l))
            G = Counter(tuple(sorted(lab(l) for l in g["fixed"])) + (g["dimK"],) for g in gt)
            Mm = Counter(tuple(t["fixed"]) + (t["dimK"],) for t in M)
            print("zero-fibre components %d; (fixed set, dim) multisets equal to the model: %s" % (len(gt), G == Mm))
            if G != Mm:
                print("   in zero fibre only:", dict(G - Mm))
                print("   in model only:", dict(Mm - G))
        elif o == "--fixed":
            data = json.load(open(a.pop(0)))
            Dd = Counter((tuple(t["fixed"]), t["ext"][0], tuple(t["ext"][1])) for t in data)
            Mm = Counter((tuple(t["fixed"]), t["codim"], tuple(t["ip"])) for t in M)
            print("computed types %d; types matched (fixed set, Ext polynomial): %d" % (
                sum(Dd.values()), sum((Dd & Mm).values())))
            print("   computed, not in model:", dict(Dd - Mm))
            miss = Mm - Dd
            print("   model, not computed: %d" % sum(miss.values()))
            for k, v in sorted(miss.items(), key=lambda kv: (kv[0][1], kv[0][0])):
                print("      t^%d %s fixed %s" % (k[1], list(k[2]), " ".join(k[0])))
    for key in sorted(pred):
        print("  t^%d %s : %d" % (key[0], list(key[1]), pred[key]))


if __name__ == "__main__":
    main()
