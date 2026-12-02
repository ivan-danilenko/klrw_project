"""
R32 -- contents of the referee's own D_5 omega_5 sample used in R32_prop.py (--sample 120 --seed 3232): arrows out of 120
random whole types (to whole neighbours), by move kind, ncc and 3-runs; overlap with 32's sample (seed 32).

    python3 R32_sample2.py CASE K SEED
"""
import sys, os, random
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R32_lib as L
case, K, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
P0, whole = L.load_case(case)
adj = L.edges(L.CT[case])
st = [L.parse_state(x) for x in P0["states"]]
arrows = sorted(tuple(a) for a in P0["arrows"] if whole[a[0]] and whole[a[1]])
Ts = set(random.Random(seed).sample(sorted(set(a for a, _ in arrows)), K))
nW = sum(whole)
random.seed(32)
theirs = set(random.sample(list(range(nW)), 150))
c = Counter()
for (T, U) in arrows:
    if T not in Ts:
        continue
    s, t = st[T], st[U]
    one = [x for x in L.double_cosets(adj, s, t) if x["delta"] == 1][0]
    d, piece = one["d"], one["piece"]
    n = len(s)
    rid = L.run_id(s)
    fT = sum(1 for p in range(n) for q in range(p + 1, n) if s[p] > 0 and s[p] == s[q] and rid[p] == rid[q] and piece[p] != piece[q])
    fU = sum(1 for p in range(n) for q in range(p + 1, n) if s[p] > 0 and s[p] == s[q] and piece[p][1] == piece[q][1] and piece[p] != piece[q])
    ncc = sum(1 for p in range(n) for q in range(p + 1, n) if s[p] > 0 and s[p] == s[q] and d[p] > d[q])
    c["arrows"] += 1
    c["ncc=%d" % ncc] += 1
    if not ncc:
        c["inversion-free: " + ("split+merge" if fT and fU else "split" if fT else "merge" if fU else "neutral")] += 1
        mx = max([ln for (_, _, ln) in L.runs(s)] + [ln for (_, _, ln) in L.runs(t)])
        c["inversion-free, a 3-run in s_T or s_U"] += (mx == 3)
        split3 = any(ln == 3 and len(set(piece[q] for q in range(p0, p0 + ln))) > 1 for (_, p0, ln) in L.runs(s))
        tr = L.run_id(t)
        dinv = {d[p]: p for p in range(n)}
        merge3 = any(ln == 3 and len(set(piece[dinv[q]] for q in range(p0, p0 + ln))) > 1 for (_, p0, ln) in L.runs(t))
        c["inversion-free, a 3-run of s_T split"] += split3
        c["inversion-free, a 3-run of s_U merged"] += merge3
print(case, "sample of %d whole types (seed %d); overlap with 32's sample (seed 32): %d types" % (K, seed, len(Ts & theirs)))
for k, v in sorted(c.items()):
    print("   %s: %d" % (k, v))
