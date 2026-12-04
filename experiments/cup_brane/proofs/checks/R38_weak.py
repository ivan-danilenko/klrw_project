"""
R38 -- the referee's weakened hypothesis for 38 Theorem 38.4 (R38_referee.md §1, Theorem 38.4, remark): for a delta = 2
self double coset D of s with run-minimal d, does SOME x = v o d o u in D (v, u in the run group S_s) have the property
    every same-colour pair {p, q} inside one cycle of x lies in v(Cov(d)),
where Cov(d) = { {d(a), d(b)} : (a, b) same colour, inverted by d or in one source run }
             u { {p, q} : p, q in one run of s (target), from different blocks (source runs of d^{-1}(p), d^{-1}(q)) }?
If yes, the proof of Theorem 38.4 runs with x in place of d at D.  Also reports (HCyc) at d itself.

    python3 R38_weak.py CASE "STATE" [--all]      (--all: every delta = 2 coset; default: the non-involutions only)
"""
import os
import sys
import time
import itertools
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R38_lib as L  # noqa: E402
from R38_hi_scan import cycles  # noqa: E402
T0 = time.time()


def run_group(s):
    gens = []
    for (_, p0, ln) in L.runs(s):
        if ln > 1:
            gens.append(list(itertools.permutations(range(p0, p0 + ln))))
    n = len(s)
    out = []
    for combo in itertools.product(*gens):
        v = list(range(n))
        for (_, p0, ln), perm in zip([r for r in L.runs(s) if r[2] > 1], combo):
            for i, q in enumerate(perm):
                v[p0 + i] = q
        out.append(tuple(v))
    return out


def cov(s, d):
    n = len(s)
    rid = L.runid(s)
    dinv = [None] * n
    for p, q in enumerate(d):
        dinv[q] = p
    C = set()
    for a in range(n):
        for b in range(a + 1, n):
            if s[a] > 0 and s[a] == s[b]:
                if d[a] > d[b] or rid[a] == rid[b]:
                    C.add(frozenset((d[a], d[b])))
    for (_, q0, ln) in L.runs(s):
        for p in range(q0, q0 + ln):
            for q in range(p + 1, q0 + ln):
                if rid[dinv[p]] != rid[dinv[q]]:
                    C.add(frozenset((p, q)))
    return C


def main():
    name, stext = sys.argv[1], sys.argv[2]
    cs = L.case(name)
    s = L.parse(stext)
    n = len(s)
    G = run_group(s)
    cos = [D for D in L.double_cosets(cs.adj, s, s) if D["delta"] == 2]
    print("# %s %s: |S_s| = %d, %d delta=2 cosets" % (name, L.text(s), len(G), len(cos)), flush=True)
    for D in cos:
        d = D["d"]
        if "--all" not in sys.argv and all(d[d[p]] == p for p in range(n)):
            continue
        C = cov(s, d)
        found = None
        tried = 0
        for v in G:
            vC = set(frozenset((v[p], v[q])) for p, q in (tuple(c) for c in C))
            for u in G:
                tried += 1
                x = tuple(v[d[u[p]]] for p in range(n))
                ok = True
                for cyc in cycles(x):
                    for i in range(len(cyc)):
                        for j in range(i + 1, len(cyc)):
                            if frozenset((cyc[i], cyc[j])) not in vC:
                                ok = False
                                break
                        if not ok:
                            break
                    if not ok:
                        break
                if ok:
                    found = (v, u, x)
                    break
            if found:
                break
        print("   d = %s, involution %s, cycles %s: weakened hypothesis %s (tried %d of %d (v,u))" % (
            d, all(d[d[p]] == p for p in range(n)), cycles(d),
            ("HOLDS with x = %s, cycles %s" % (found[2], cycles(found[2]))) if found else "FAILS for every x in D",
            tried, len(G) ** 2), flush=True)
    print("[%7.1fs] done" % (time.time() - T0))


if __name__ == "__main__":
    main()
