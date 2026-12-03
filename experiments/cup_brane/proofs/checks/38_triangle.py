"""38 -- statement (c), exploration of a failed mechanism: for single-strand moves s -> t (s whole, sample) with two
delta = 1 cosets D1, D2 and min delta >= 1, compare "t whole?" with the minimum delta of the non-trivial self double cosets
of t met by d2 u d1^{-1}, u in S_s.  Usage: python3 38_triangle.py CASE NSTATES (run from proofs/checks)."""
import sys, gzip, json, random, itertools, importlib
sys.path.insert(0, "/Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks")
import R32_lib as L
H = importlib.import_module("38_hm_scan")
M = importlib.import_module("38_lib")
case = sys.argv[1]; nmax = int(sys.argv[2])
adj = H.adjacency(case)
z = json.load(gzip.open("/Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks/26_data/iso_%s.json.gz" % case, "rt"))
states = [L.parse_state(c[0]) for c in z["classes"]]
rnd = random.Random(5)
def delta_self(t, x):
    d = M.run_minimal(t, t, x)
    rid = L.run_id(t); m = {}
    for p in range(len(t)):
        if t[p] > 0:
            k = (rid[p], rid[d[p]]); m[k] = m.get(k, 0) + 1
    Nd = sum(v*(v-1)//2 for v in m.values())
    return L.deg_perm(adj, t, list(d)) - 2*L.Nruns(t) + 2*Nd, d
def Sgroup(s):
    rr = [list(range(p0, p0+ln)) for (_, p0, ln) in L.runs(s)]
    for combo in itertools.product(*[itertools.permutations(R) for R in rr]):
        u = list(range(len(s)))
        for R, img in zip(rr, combo):
            for a, b in zip(R, img): u[a] = b
        yield u
stats = {}
for i in rnd.sample(range(len(states)), min(nmax, len(states))):
    s = states[i]
    for p in range(len(s)):
        if s[p] < 0: continue
        for q in range(len(s)):
            if q == p: continue
            lst = list(s); a = lst.pop(p); lst.insert(q, a); t = tuple(lst)
            cos = L.double_cosets(adj, s, t)
            one = [c for c in cos if c["delta"] == 1]
            if len(one) < 2 or min(c["delta"] for c in cos) < 1: continue
            tw = H.analyse(adj, t)[0]  # min delta over nontrivial self cosets of t
            # triangle: min delta over cosets of d2 u d1^-1
            best = None
            d1, d2 = one[0]["d"], one[1]["d"]
            inv1 = {d1[x]: x for x in range(len(s))}
            for u in Sgroup(s):
                x = [d2[u[inv1[j]]] for j in range(len(t))]
                dl, d = delta_self(t, x)
                if all(d[j] == j for j in range(len(t))): continue
                best = dl if best is None else min(best, dl)
            key = ("t whole" if tw > 0 else "t not whole (min self delta %d)" % tw, "min delta of d2 S_s d1^-1 (nontrivial) = %s" % best)
            stats[key] = stats.get(key, 0) + 1
for k, v in sorted(stats.items(), key=str): print(k, v)
