#!/usr/bin/env python3
"""
R24 -- data test of 24 Remark 24.8 (other GIT chambers) on the computed characters (23_data/chars_CASE.json).
Plain python3, small JSON reads only.

Model of the steadied quotient A_xi = T~ / I_xi for a stability xi in R^I (1611.06541 thm:steadied with the charge
c(j) = xi_j + sqrt(-1) and the unsteady idempotents of WebwKLR Def. 2.21, Crawley-Boevey vertex with
xi_inf = -sum xi_i v_i; in the KLRW limit a split S_1 | S_2 with all strands and ghosts of S_1 left of S_2 is either an
initial segment of the black strands left of the first red strand or a final segment of the black strands right of the
last red strand):
    e(s) is unsteady  <=>  some initial black segment of s (left of W_L) has dimension vector d with xi.d < 0,
                           or some final black segment (right of W_R) has dimension vector d' with xi.d' > 0.
(The global sign of xi is a convention; xi > 0 gives the quotient killing black strands right of W_R, xi < 0 the one
killing black strands left of W_L.  Both signs are sampled, so the union below does not depend on it.)
Irr(A_xi) = types T with e_s L_T = 0 at every unsteady state s.

Prediction of Remark 24.8 [expected]: for generic xi, |Irr(A_xi)| = |W/W_P| with Ext polynomials t^codim IP(Schubert);
the union over all xi = all W-translates of Schubert types = all types except 1 / 11 / 12 (sl_4 w2 / D_4 w1 / sl_5 w2).
"""
import json
import os
import random
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
NRED = {"A3_w2": 3, "A4_w2": 4, "D4_w1": 4}
EXTRA = {"A3_w2": 1, "D4_w1": 11, "A4_w2": 12}


def segs(state):
    toks = state.split()
    reds = [i for i, x in enumerate(toks) if x.startswith("W")]
    left = [int(x) for x in toks[:reds[0]]]
    right = [int(x) for x in toks[reds[-1] + 1:]]
    return left, right


def run(case, nsamp=20000, seed=1):
    d = json.load(open(os.path.join(HERE, "23_data", "chars_%s.json" % case)))
    comps, chars = d["components"], d["chars"]
    n = NRED[case]
    names = sorted(chars)
    states = sorted(set(s for nm in names for s in chars[nm]))
    # prefix / suffix dimension vectors
    data = {}
    for s in states:
        L, R = segs(s)
        pre, suf = [], []
        v = [0] * n
        for c in L:
            v[c - 1] += 1
            pre.append(tuple(v))
        v = [0] * n
        for c in reversed(R):
            v[c - 1] += 1
            suf.append(tuple(v))
        data[s] = (pre, suf)
    rnd = random.Random(seed)
    seen = Counter()
    union = set()
    sizes = Counter()
    for it in range(nsamp):
        xi = [rnd.gauss(0, 1) for _ in range(n)]
        uns = set()
        for s, (pre, suf) in data.items():
            if any(sum(a * b for a, b in zip(xi, p)) < 0 for p in pre) or \
               any(sum(a * b for a, b in zip(xi, p)) > 0 for p in suf):
                uns.add(s)
        irr = frozenset(nm for nm in names if not (set(chars[nm]) & uns))
        seen[irr] += 1
        union |= irr
        sizes[len(irr)] += 1
    print("=" * 100)
    print("%s: %d types; %d random generic xi; distinct quotients Irr(A_xi): %d" % (case, len(names), nsamp, len(seen)))
    print("  |Irr(A_xi)| distribution over samples:", dict(sizes))
    cup = [nm for nm in names if comps[nm]["codim"] == 0][0]
    print("  cup in every Irr(A_xi):", all(cup in irr for irr in seen))
    for irr, m in sorted(seen.items(), key=lambda x: -x[1]):
        poly = sorted((comps[nm]["codim"], tuple(comps[nm]["ip"])) for nm in irr)
        print("   %5d samples  |Irr| = %2d  (codim, ip): %s" % (m, len(irr), poly))
    out = sorted(set(names) - union)
    print("  |union| = %d; types in no Irr(A_xi): %d (24 Remark 24.8 / 23 §1 predict %d 'extra' types)" % (
        len(union), len(out), EXTRA[case]))
    print("  types outside the union:", [(nm, comps[nm]["codim"], comps[nm]["ip"]) for nm in out])
    return dict(case=case, distinct=len(seen), union=len(union), outside=len(out), sizes=dict(sizes))


if __name__ == "__main__":
    res = [run(c) for c in (sys.argv[1:] or ["A3_w2", "D4_w1", "A4_w2"])]
    print("=" * 100)
    for r in res:
        print(r)
