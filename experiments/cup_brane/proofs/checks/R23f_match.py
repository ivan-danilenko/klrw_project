"""
R23f -- own version of the labelled match (G2), of P1 at the smooth pairs (G3) and of the controls of 23 section 20.2.

    python3 R23f_match.py

Inputs: KLRW 21_data/r8_types_A5_w3.json; components: the referee's own cells R23f_data/cells_3_6_S.json where present,
otherwise 23's (23_data/gr36_components.json; reported which).  Own code for: the dictionary (weights), the keys, the
tangent weights at smooth points (basis exchanges of the generic matroid), the repelling count (cocharacter lambda_i = i).
Controls:
  * all 1440 relabellings of the 20 fixed points induced by S_6 (permutations of [6]) and by the complement: which of them
    preserve the key set (G2), and which of those pass G3;
  * the colour flip tau (c -> 6 - c) of the KLRW data: is it a symmetry of the per-type data (keys, Ext, per-envelope
    survivors), with envelope k -> the envelope of sigma(complement(E[k]))?
"""
import os
import glob
import json
import itertools
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
N = 9


def dictionary(d):
    col = dict((e, c) for e, c in d["elements"])
    out = {}
    for k, J in d["ideals"].items():
        w = [0, 1, 1, 1, 0, 0, 0]
        for e in J:
            c = col[e]
            w[c] -= 1
            w[c + 1] += 1
        out[int(k)] = "".join(str(i) for i in range(1, 7) if w[i] == 1)
    return out


def load_components():
    mine = {}
    for f in glob.glob(os.path.join(HERE, "R23f_data", "cells_3_6_*.json")):
        M = json.load(open(f))
        mine[M["S"]] = [(tuple(sorted(c["fixed"])), c["dimK"]) for c in M["comps"]]
    G = json.load(open(os.path.join(HERE, "23_data", "gr36_components.json")))["comps"]
    comps = []
    src = Counter()
    for S in sorted(set(c["cell"] for c in G)):
        if S in mine:
            comps += mine[S]
            src["own"] += len(mine[S])
        else:
            comps += [(tuple(sorted(c["fixed"])), c["dimK"]) for c in G if c["cell"] == S]
            src["23 (cell %s)" % S] += sum(1 for c in G if c["cell"] == S)
    return comps, src


def exchanges(p, M):
    """tangent weights at the fixed point p of the matroid M: eps_j - eps_i for basis exchanges p - i + j in M"""
    P = set(int(x) for x in p)
    out = []
    for i in P:
        for j in range(1, 7):
            if j in P:
                continue
            T = "".join(str(x) for x in sorted(P - {i} | {j}))
            if T in M:
                out.append((i, j))
    return out


def g3(rows, E, comps, relabel=None):
    """P1 at smooth pairs: returns (hold, fail).  relabel: map on fixed-point names applied to the dictionary"""
    Ed = {k: (relabel(v) if relabel else v) for k, v in E.items()}
    Einv = {v: k for k, v in Ed.items()}
    ckey = {}
    for ci, c in enumerate(comps):
        ckey.setdefault(c, []).append(ci)
    hold = fail = 0
    for r in rows:
        F = tuple(sorted(Ed[int(k)] for k in r["fixed_points"]))
        key = (F, N - r["ext"][0])
        if key not in ckey:
            return None
        M = set(F)
        d = key[1]
        for p in F:
            ex = exchanges(p, M)
            if len(ex) != d:
                continue                          # singular pair
            rr = sum(1 for (i, j) in ex if j < i)  # weight eps_j - eps_i pairs with lambda = (1..6) to j - i < 0: repelling
            surv = r["env"].get(str(Einv[p]), {}).get("surviving", [])
            obs = sorted((h, m) for h, a_, m in surv)
            if obs == [(N + 2 * rr - d, 1)]:
                hold += 1
            else:
                fail += 1
    return hold, fail


def main():
    D = json.load(open(os.path.join(HERE, "21_data", "r8_types_A5_w3.json")))
    rows = D["rows"]
    E = dictionary(D)
    comps, src = load_components()
    print("components: %d; sources: %s" % (len(comps), dict(src)))
    ck = Counter(comps)
    tk = Counter((tuple(sorted(E[int(k)] for k in r["fixed_points"])), N - r["ext"][0]) for r in rows)
    print("G2: distinct component keys %d, distinct type keys %d, key multisets equal: %s" % (len(ck), len(tk), ck == tk))
    # smooth pairs from the geometric side alone vs single-survivor pairs from the KLRW side alone
    Einv = {v: k for k, v in E.items()}
    geo_smooth = set()
    for (F, d) in ck:
        for p in F:
            if len(exchanges(p, set(F))) == d:
                geo_smooth.add((F, d, p))
    klrw_single = set()
    npairs = 0
    for r in rows:
        F = tuple(sorted(E[int(k)] for k in r["fixed_points"]))
        d = N - r["ext"][0]
        for p in F:
            npairs += 1
            surv = r["env"].get(str(Einv[p]), {}).get("surviving", [])
            if sum(m for h, a_, m in surv) == 1:
                klrw_single.add((F, d, p))
    print("pairs %d; geometric smooth pairs %d; KLRW pairs with exactly one survivor %d; sets equal: %s" % (
        npairs, len(geo_smooth), len(klrw_single), geo_smooth == klrw_single))
    h, f = g3(rows, E, comps)
    print("G3 (own): %d hold, %d fail" % (h, f))
    # relabellings by S_6 x {1, complement}
    keyset = set(ck)
    passing = []
    for perm in itertools.permutations(range(1, 7)):
        for comp in (False, True):
            def rl(S, perm=perm, comp=comp):
                T = set(perm[int(x) - 1] for x in S)
                if comp:
                    T = set(range(1, 7)) - T
                return "".join(str(x) for x in sorted(T))
            img = Counter((tuple(sorted(rl(p) for p in F)), d) for (F, d) in ck)
            if img == ck:
                res = g3(rows, E, comps, relabel=rl)
                passing.append((perm, comp, res))
    print("relabellings of the 20 points by S_6 x <complement> preserving the key multiset (G2 passes): %d of 1440" % len(passing))
    for perm, comp, res in passing:
        print("   perm %s complement %s: G3 hold/fail %s" % ("".join(map(str, perm)), comp, res))
    # tau symmetry of the KLRW data
    sc = lambda S: "".join(sorted(str(7 - int(x)) for x in set("123456") - set(S)))
    kenv = {k: Einv[sc(v)] for k, v in E.items()}       # envelope k -> tau(k)
    bykey = {}
    for r in rows:
        bykey[(tuple(sorted(E[int(k)] for k in r["fixed_points"])), N - r["ext"][0])] = r
    ok = Counter()
    for r in rows:
        F = tuple(sorted(E[int(k)] for k in r["fixed_points"]))
        d = N - r["ext"][0]
        r2 = bykey.get((tuple(sorted(sc(p) for p in F)), d))
        if r2 is None:
            ok["no image"] += 1
            continue
        same_ext = (r2["ext"] == r["ext"])
        envs = all(sorted(map(tuple, r["env"].get(k, {}).get("surviving", []))) ==
                   sorted(map(tuple, r2["env"].get(str(kenv[int(k)]), {}).get("surviving", []))) for k in r["env"])
        ok[(same_ext, envs)] += 1
    print("colour flip tau on the KLRW data (key, Ext, per-envelope survivors transported): %s; fixed types: %d" % (
        dict(ok), sum(1 for r in rows if tuple(sorted(sc(E[int(k)]) for k in r["fixed_points"])) ==
                      tuple(sorted(E[int(k)] for k in r["fixed_points"])))))


if __name__ == "__main__":
    main()
