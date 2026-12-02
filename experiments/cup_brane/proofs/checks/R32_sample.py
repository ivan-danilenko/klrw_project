"""
R32 -- what the 150-type samples of 32 §5 contain (reproduced with 32's own call: random.seed(32);
random.sample(list(range(nW)), 150) over the whole types 0..nW-1).  Own combinatorics (R32_lib), plain python3.
Reports: covered / with complement neighbours; types with a run of length 3; arrows by kind (split f_T > 0, merge
f_U > 0, neutral), by ncc, by run lengths moved; arrows to complements; and the same for the whole population.

    python3 R32_sample.py CASE
"""
import os
import sys
import random
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R32_lib as L  # noqa: E402


def profile(Ts, st, whole, nb, adj):
    c = Counter()
    for T in Ts:
        s = st[T]
        rl = [ln for (_, _, ln) in L.runs(s)]
        c["types"] += 1
        c["types with a run of length 3"] += (3 in rl)
        c["types with a run of length 2"] += (2 in rl)
        c["covered types"] += all(whole[U] for U in nb[T])
        for U in nb[T]:
            if not whole[U]:
                c["arrows to complements"] += 1
                continue
            cos = L.double_cosets(adj, s, st[U])
            one = [x for x in cos if x["delta"] == 1][0]
            d, piece = one["d"], one["piece"]
            Lg = len(s)
            rid = L.run_id(s)
            fT = sum(1 for p in range(Lg) for q in range(p + 1, Lg) if s[p] > 0 and s[p] == s[q] and rid[p] == rid[q] and piece[p] != piece[q])
            fU = sum(1 for p in range(Lg) for q in range(p + 1, Lg) if s[p] > 0 and s[p] == s[q] and piece[p][1] == piece[q][1] and piece[p] != piece[q])
            ncc = sum(1 for p in range(Lg) for q in range(p + 1, Lg) if s[p] > 0 and s[p] == s[q] and d[p] > d[q])
            kind = "split+merge" if fT and fU else ("split" if fT else ("merge" if fU else "neutral"))
            c["arrows to whole: %s" % kind] += 1
            c["arrows to whole: ncc=%d" % ncc] += 1
            maxrun = max([ln for (_, _, ln) in L.runs(s)] + [ln for (_, _, ln) in L.runs(st[U])])
            c["arrows to whole touching a run of length 3 (in s_T or s_U)"] += (maxrun >= 3)
            t = st[U]
            dinv = {d[p]: p for p in range(Lg)}
            split3 = any(ln == 3 and len(set(piece[q] for q in range(p0, p0 + ln))) > 1 for (_, p0, ln) in L.runs(s))
            merge3 = any(ln == 3 and len(set(piece[dinv[q]] for q in range(p0, p0 + ln))) > 1 for (_, p0, ln) in L.runs(t))
            c["arrows to whole splitting a 3-run of s_T"] += split3
            c["arrows to whole merging into a 3-run of s_U"] += merge3
    return c


def main():
    case = sys.argv[1]
    P0, whole = L.load_case(case)
    adj = L.edges(L.CT[case])
    st = [L.parse_state(x) for x in P0["states"]]
    nW = sum(whole)
    assert all(whole[:nW]) and not any(whole[nW:])
    nb = defaultdict(set)
    for (a, b) in P0["arrows"]:
        nb[a].add(b)
    random.seed(32)
    samp = sorted(random.sample(list(range(nW)), 150))
    print(case, "sample (first 10):", samp[:10])
    cs = profile(samp, st, whole, nb, adj)
    ca = profile(range(nW), st, whole, nb, adj)
    for k in sorted(set(cs) | set(ca)):
        print("   %-62s sample %6d   all whole types %6d" % (k, cs.get(k, 0), ca.get(k, 0)))


if __name__ == "__main__":
    main()
