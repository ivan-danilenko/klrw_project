"""
27 -- a candidate selection rule in type A (Gr(k,n)): a T-stable K with generic matroid M (bases = fixed points) is a
component iff any two cyclic flats of M are nested or have aligned non-loop parts (max A < min B or max B < min A).
(Reproduces the aligned-blocks rule of Gr(2,n) and allows all coordinate subspaces of P^n.)  Tested on all components of
Gr(2,4..6), Gr(3,6) and on all W-translates of Richardson varieties (fixed sets).

    python3 27_cyclicflats.py
"""
import os, json, itertools, importlib.util
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("gb27", os.path.join(HERE, "27_gtborel.py"))


def rank_fn(bases, k):
    def r(S):
        return max((len(S & B) for B in bases), default=0)
    return r


def cyclic_flats(bases, n, k):
    E = frozenset(range(1, n + 1))
    r = rank_fn(bases, k)
    flats = []
    for m in range(n + 1):
        for S in itertools.combinations(sorted(E), m):
            S = frozenset(S)
            rs = r(S)
            # flat: adding any element increases rank
            if any(r(S | {e}) == rs for e in E - S):
                continue
            # cyclic: removing any element keeps rank (no coloops in M|S)
            if any(r(S - {e}) < rs for e in S):
                continue
            flats.append(S)
    return flats


RULE = "R2"


def rule(bases, n, k):
    """R1 (first try): non-nested cyclic flats have aligned non-loop parts -- refuted on Gr(3,6) (log).
    R2: non-nested cyclic flats OF THE SAME RANK have aligned differences (max(A-B) < min(B-A) or vice versa)."""
    fl = cyclic_flats(bases, n, k)
    loops = min(fl, key=len)
    r = rank_fn(bases, k)
    for A, B in itertools.combinations(fl, 2):
        if A <= B or B <= A:
            continue
        if RULE == "R1":
            a, b = A - loops, B - loops
        else:
            if r(A) != r(B):
                continue
            a, b = A - B, B - A
        if not (max(a) < min(b) or max(b) < min(a)):
            return False
    return True


def run(k, n, fn):
    d = json.load(open(os.path.join(HERE, "23_data", fn)))
    comps = d["comps"]
    if isinstance(comps, dict):
        comps = list(comps.values())
    compsets = set()
    ok = 0
    bad = []
    for c in comps:
        fixed = c.get("fixed") or list((c.get("per") or c.get("eta")).keys())
        B = [frozenset(int(ch) for ch in p) for p in fixed]
        compsets.add(frozenset(B))
        if rule(B, n, k):
            ok += 1
        else:
            bad.append(sorted(''.join(map(str, sorted(b))) for b in B)[:6])
    # translates of Richardson varieties
    subsets = [frozenset(cc) for cc in itertools.combinations(range(1, n + 1), k)]
    def gale(S, T):
        return all(a <= b for a, b in zip(sorted(S), sorted(T)))
    rich = set()
    for u in subsets:
        for v in subsets:
            if gale(u, v):
                rich.add(frozenset(S for S in subsets if gale(u, S) and gale(S, v)))
    trans = set()
    for w in itertools.permutations(range(1, n + 1)):
        ww = {i + 1: w[i] for i in range(n)}
        for R in rich:
            trans.add(frozenset(frozenset(ww[i] for i in S) for S in R))
    tp = tn = fp = fn_ = 0
    for Tset in trans:
        pred = rule(list(Tset), n, k)
        isc = Tset in compsets
        if pred and isc: tp += 1
        elif pred and not isc: fp += 1
        elif not pred and isc: fn_ += 1
        else: tn += 1
    print("Gr(%d,%d): components satisfying the rule %d / %d; translates of Richardson varieties %d: rule says component & is: %d,"
          " rule yes but not a component: %d, rule no but component: %d, both no: %d" % (k, n, ok, len(comps), len(trans), tp, fp, fn_, tn))
    if bad:
        print("   components violating the rule, e.g.", bad[:2])


import sys
for RULE_ in (["R1", "R2"] if len(sys.argv) < 2 else sys.argv[1:]):
    RULE = RULE_
    print("rule", RULE)
    for k, n, fn in [(2, 4, "hyp_A4.json"), (2, 5, "hyp_A5.json"), (2, 6, "hyp_A6.json"), (3, 6, "ip_A_3_6.json")]:
        run(k, n, fn)
