"""
23, round 7 -- the components of Lambda in T^*Q^{2n-2} (D_n omega_1) from the cells (23_cells7.py Dq n s --cell, data
23_data/cells7/Dq_<n>_<s>.json), identified with the model varieties K(F, H, pi) of 23 section 4 (23_modelD.py).

For every computed component K (prime ideal in the chart of its cell point e_s, coordinates a_j = y_j / y_s, j != +-s,
y_{-s}/y_s = c = -sum_{j>0, j != |s|} a_j a_{-j}):
  * K^T = {e_l : y_l not identically 0 on K} (minuscule: K^T = support); p_max check (the Bruhat-maximal fixed point is
    e_s; the order on +1 < +2 < ... < +n, -n < ... < -1 with +n, -n incomparable is the weight order of V(omega_1));
  * smoothness at each fixed point: number of T-curves of K there (e_m in K^T, m != +-l) = dim K;
  * identification: the unique model triple with the same (fixed set, dim) whose defining equations, dehomogenised at
    y_s = 1, lie in the ideal of K.  The model variety is irreducible of the same dimension and contains K's generic
    point... precisely: model generators in I(K) => K is contained in the model variety; equal dimension and the model
    variety irreducible => equal.  Then IP(K) = Lemma 4.2 (proved for the model varieties).

    sage -python 23_quadglue.py N [--out FILE]

Over GF(32003) like the cells.
"""
import sys
import os
import json
import importlib.util
from collections import Counter
from sage.all import GF, PolynomialRing

HERE = os.path.dirname(os.path.abspath(__file__))
P = 32003
spec = importlib.util.spec_from_file_location("md", os.path.join(HERE, "23_modelD.py"))
MD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MD)


def nm(j):
    return str(j).replace("-", "m")


def lab(l):
    return ("+" if l > 0 else "-") + str(abs(l))


def wle(l, m, n):
    """e_l <= e_m in the cell order (higher weight = lower cell): +1 < +2 < ... < +n, -n < ... < -1; +n, -n incomparable"""
    def pos(x):
        return x - 1 if x > 0 else 2 * n - 1 + x       # +1 -> 0 ... +n -> n-1 ; -n -> n-1 ... -1 -> 2n-2
    if l == m:
        return True
    if {l, m} == {n, -n}:
        return False
    return pos(l) <= pos(m) and not (pos(l) == pos(m))


def main():
    a = sys.argv[1:]
    n = int(a[0])
    L = list(range(1, n + 1)) + [-i for i in range(n, 0, -1)]
    model = MD.model(n)
    mkey = {}
    for t in model:
        mkey.setdefault((tuple(t["fixed"]), t["dimK"]), []).append(t)
    out = []
    bad = 0
    percell = Counter()
    ident_fail = 0
    used = Counter()
    for s in L:
        d = json.load(open(os.path.join(HERE, "23_data", "cells7", "Dq_%d_%+d.json" % (n, s))))
        assert not d["unfinished"] and not d["errors"]
        anames = d["anames"]
        Ra = PolynomialRing(GF(P), anames, order="degrevlex")
        y = {s: Ra(1)}
        for l in L:
            if l not in (s, -s):
                y[l] = Ra("a%s" % nm(l))
        y[-s] = -sum(y[j] * y[-j] for j in range(1, n + 1) if j != abs(s))
        for c in d["comps"]:
            I = Ra.ideal([Ra(f) for f in c["K"]])
            M = [l for l in L if I.reduce(y[l]) != 0]
            mx = [l for l in M if all(wle(m, l, n) for m in M)]
            ok = (mx == [s])
            bad += (not ok)
            dimK = int(c["dimK"])
            deg = {lab(l): sum(1 for m in M if m not in (l, -l)) for l in M}
            assert all(v >= dimK for v in deg.values())
            fixed = tuple(sorted(lab(l) for l in M))
            cands = mkey.get((fixed, dimK), [])
            hit = []
            for t in cands:
                gens = [y[j] for j in t["F"]] + [y[j] for j in t["F"]] if False else []
                gens = [y[j] for j in t["F"]] + [y[-j] for j in t["F"]] + [y[-sg * h] for h, sg in t["H"]]
                gens += [sum(y[j] * y[-j] for j in B) for B in t["blocks"]]
                if all(I.reduce(g) == 0 for g in gens):
                    hit.append(t)
            if len(hit) != 1:
                ident_fail += 1
                tm = None
            else:
                tm = hit[0]
                used[(fixed, dimK, str(tm["blocks"]), str(tm["F"]), str(tm["H"]))] += 1
            out.append(dict(cell=lab(s), dimK=dimK, fixed=list(fixed), deg=deg,
                            smooth_at=[x for x in deg if deg[x] == dimK], K=c["K"], anames=anames, pmax_ok=ok,
                            model=None if tm is None else dict(F=tm["F"], H=tm["H"], blocks=[list(b) for b in tm["blocks"]],
                                                                 ip=tm["ip"], codim=tm["codim"])))
            percell[lab(s)] += 1
    N = 2 * n - 2
    print("Q^%d: %d components; p_max = cell point for %d (failures %d)" % (N, len(out), len(out) - bad, bad))
    print("per cell: %s" % [(x, percell[x]) for x in [lab(l) for l in L]])
    cd = Counter(o["dimK"] for o in out)
    print("by dim K: %s" % [cd.get(q, 0) for q in range(N + 1)])
    print("model (23_modelD.py, section 4 rule): %d triples" % len(model))
    print("identified with exactly one model variety (equations in I(K), same fixed set and dim): %d; failures %d" % (
        len(out) - ident_fail, ident_fail))
    print("model triples used: %d distinct, each at most once: %s" % (len(used), all(v == 1 for v in used.values())))
    mm = Counter((tuple(t["fixed"]), t["dimK"]) for t in model)
    cc = Counter((tuple(o["fixed"]), o["dimK"]) for o in out)
    print("(fixed set, dim) multisets equal: %s" % (mm == cc))
    tot = 0
    byh = Counter()
    for o in out:
        if o["model"] is None:
            continue
        ip = o["model"]["ip"]
        tot += sum(ip)
        for j, c in enumerate(ip):
            byh[o["model"]["codim"] + 2 * j] += c
    print("terms of the minimal resolution by h (t^codim IP(K), IP by Lemma 4.2): %s" % [byh[h] for h in range(2 * N + 1)])
    print("total number of summands: %d" % tot)
    if "--out" in a:
        json.dump(dict(n=n, prime=P, comps=out, terms_by_h=[byh[h] for h in range(2 * N + 1)], total=tot),
                  open(a[a.index("--out") + 1], "w"), indent=0)


if __name__ == "__main__":
    main()
