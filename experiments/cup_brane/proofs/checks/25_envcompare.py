"""
25 -- test of (P4): the *-dual of one envelope S_J is the mirror tau(S_{J'}) of the envelope of the dual weight,
J' = w_0 J (wt(J') = wt(P) - theta(wt(J))), at the level of graded fibre homology:
    H(F_s(D(S_J)))  ==  H(F_{tau(s)}(S_{J'}))  up to one overall internal shift per pair (J, J'),
at every state s tested by 25_dual.py --sub env:k (fibre hom degrees: dual H - h, original h - h_min).
    python3 25_envcompare.py BRANEFILE TAGPREFIX      e.g.  22_data/brane_A3_w2.json.gz A3_w2
"""
import sys, json, gzip, os
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
raw = json.load(gzip.open(sys.argv[1], "rt"))
pref = sys.argv[2]
typ, rank = raw["case"][0], raw["case"][1]
def theta(c):
    c = int(c)
    if typ == "A":
        return rank + 1 - c
    if typ == "D":
        return c if rank % 2 == 0 or c < rank - 1 else (2 * rank - 1 - c)
    if typ == "E" and rank == 6:
        return {1: 6, 6: 1, 3: 5, 5: 3}.get(c, c)
    return c
col = {e[0]: e[1] for e in raw["elements"]}
def wt(J):
    return Counter(col[p] for p in J)
wtP = wt(col)
ideals = {int(k): v for k, v in raw["ideals"].items()}
dual = {}
for k, J in ideals.items():
    target = wtP - Counter({theta(c): m for c, m in wt(J).items()})
    ks = [m for m, J2 in ideals.items() if wt(J2) == target]
    assert len(ks) == 1
    dual[k] = ks[0]
print("J -> J' = w_0 J:", dual)
def tau(s):
    out = []
    for t in reversed(s.split()):
        out.append("W%d" % theta(t[1:]) if t.startswith("W") else str(theta(t)))
    return " ".join(out)
def norm(H):
    """graded fibre homology {h: {d: dim}} -> (set of (h, d, dim)) and min internal degree"""
    items = [(int(h), int(d), v) for h, hv in H.items() for d, v in hv.items()]
    return items
tot_ok = tot = 0
for k in sorted(ideals):
    kp = dual[k]
    fa = os.path.join(HERE, "25_data", "dual_%s_env%d_one.json" % (pref, k))
    fb = os.path.join(HERE, "25_data", "dual_%s_env%d_one.json" % (pref, kp))
    if not (os.path.exists(fa) and os.path.exists(fb)):
        print("env %d: data missing" % k); continue
    A = json.load(open(fa))["results"]; B = json.load(open(fb))["results"]
    shifts = Counter(); ok = bad = 0; nonzero = 0; maxdual = 0
    for s, r in A.items():
        ts = tau(s)
        if ts not in B:
            continue
        a = norm(r["dual"]["H"]); b = norm(B[ts]["orig"]["H"])
        maxdual = max([maxdual] + [h for h, d, v in a])
        if not a and not b:
            ok += 1; continue
        if len(a) != len(b):
            bad += 1; continue
        sa = sorted(a); sb = sorted(b)
        sh = set(da - db for (ha, da, va), (hb, db, vb) in zip(sa, sb))
        if all(ha == hb and va == vb for (ha, da, va), (hb, db, vb) in zip(sa, sb)) and len(sh) == 1:
            ok += 1; nonzero += 1; shifts[sh.pop()] += 1
        else:
            bad += 1
            if bad <= 3:
                print("   mismatch env %d at %s: dual %s vs orig env %d at %s: %s" % (k, s, sa, kp, ts, sb))
    tot += ok + bad; tot_ok += ok
    print("env %d (|J| = %d) vs mirror of env %d: %d states agree (%d with non-zero homology), %d disagree; internal shifts %s; max fibre hom degree of the dual homology %d" % (
        k, len(ideals[k]), kp, ok, nonzero, bad, dict(shifts), maxdual))
print("TOTAL agree %d of %d" % (tot_ok, tot))
