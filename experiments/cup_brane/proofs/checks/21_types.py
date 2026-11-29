"""
21 -- round 2, task (4): combinatorics of the types (pure Python, from 21_data/top_*.json and, for sl_4 omega_2, the
vertex states of 21_data/brane_A3_w2_vertices.json).

    python3 21_types.py

* per type: representative state, realisations (whole projective of a state / summand of a Serre-type state / divided
  power of an adjacent-twin state), Ext polynomial in s = t^2 (with the t-shift);
* the alternating formula  mult_min(T, h) = sum_{h'} (-1)^{h-h'} #{summands of type T at position h + s_T in degree h'}
  (Euler characteristic of the block (T, a); equal to the minimal multiplicity iff the minimal resolution is linear);
* which vertices survive: per vertex, its summands at offset 0 / off the diagonal;
* Kostant partition counts of delta for the Crawley-Boevey quivers (affine D_4, D_5) against the numbers of types.
"""
import json
import itertools
from functools import lru_cache
from collections import Counter, defaultdict

D = "21_data/"


def poly(rows):
    c = Counter()
    for h, a, m in rows:
        c[h] += m
    lo = min(c)
    s = [c.get(lo + 2 * i, 0) for i in range((max(c) - lo) // 2 + 1)]
    odd = any(c.get(lo + 2 * i + 1, 0) for i in range((max(c) - lo) // 2 + 1))
    return lo, tuple(s), odd


def kostant(delta, edges):
    n = len(delta)
    def q(v):
        return sum(x * x for x in v) - sum(v[a] * v[b] for a, b in edges)
    roots = [v for v in itertools.product(*[range(d + 1) for d in delta]) if any(v) and tuple(v) != tuple(delta) and q(v) == 1]
    roots.sort()
    @lru_cache(None)
    def cnt(rem, start):
        if not any(rem):
            return 1
        tot = 0
        for i in range(start, len(roots)):
            r = roots[i]
            if all(a >= b for a, b in zip(rem, r)):
                tot += cnt(tuple(a - b for a, b in zip(rem, r)), i)
        return tot
    return cnt(tuple(delta), 0), len(roots)


def main():
    out = {}
    for case in ["A3_w2", "D4_w1", "A4_w2"]:
        d = json.load(open(D + "top_%s.json" % case))
        shift = {}
        for t in d["table"]:
            offs = set(a - h for h, a, m in t["rows"])
            shift[t["type"]] = offs.pop()
        # alternating formula
        blocks = defaultdict(Counter)
        for v in d["vertex_summands"]:
            for (T, a) in v["summands"]:
                blocks[(T, a)][v["h"]] += 1
        ok = True
        for t in d["table"]:
            T = t["type"]
            for h, a, m in t["rows"]:
                alt = sum((-1) ** (h - hh) * n for hh, n in blocks[(T, a)].items())
                if alt != m:
                    ok = False
        # vertices: survival pattern
        pat = Counter()
        for v in d["vertex_summands"]:
            o = tuple(sorted(a - shift[T] - v["h"] for (T, a) in v["summands"]))
            pat[o] += 1
        polys = Counter(poly(t["rows"])[:2] for t in d["table"])
        print("== %s: %d types; alternating (Euler) formula reproduces every multiplicity: %s" % (case, len(d["table"]), ok))
        print("   vertices by offsets of their summands:", dict(sorted(pat.items(), key=lambda x: -x[1])))
        print("   Ext polynomials (t-shift, coefficients in s = t^2) with multiplicity:")
        for (lo, s), k in sorted(polys.items(), key=lambda x: (-x[1], x[0])):
            print("      %3d x  t^%d * %s" % (k, lo, list(s)))
        out[case] = dict(types=[dict(type=t["type"], rep_state=t["rep_state"], ext=list(poly(t["rows"])[1]),
                                     shift_t=poly(t["rows"])[0]) for t in d["table"]])
    # sl_4: realisations from the vertex states
    vs = json.load(open(D + "brane_A3_w2_vertices.json"))
    st = {(v["k"], tuple(v["U"])): v["state"] for v in vs["vertices"]}
    d = json.load(open(D + "top_A3_w2.json"))
    real = defaultdict(set)
    for v in d["vertex_summands"]:
        s = st[(v["k"], tuple(v["U"]))]
        n = len(v["summands"])
        toks = s.split()
        adj = any(toks[i] == toks[i + 1] and toks[i][0] != "W" for i in range(len(toks) - 1))
        kind = "whole" if n == 1 else ("divided power" if adj else "Serre summand")
        for (T, a) in v["summands"]:
            real[T].add((kind, s))
    kinds = Counter()
    lab = {}
    for T, rs in real.items():
        ks = set(k for k, s in rs)
        if "whole" in ks:
            k = "whole projective"
            lab[T] = sorted(s for kk, s in rs if kk == "whole")[0]
        elif "divided power" in ks:
            k = "divided power (only as summand)"
            s0 = sorted(s for kk, s in rs if kk == "divided power")[0]
            toks = s0.split()
            i = next(i for i in range(len(toks) - 1) if toks[i] == toks[i + 1] and toks[i][0] != "W")
            lab[T] = " ".join(toks[:i] + [toks[i] + "^(2)"] + toks[i + 2:])
        else:
            k = "Serre summand only"
            lab[T] = "summand of " + sorted(s for kk, s in rs)[0]
        kinds[k] += 1
    print("== A3_w2 type labels: %s" % dict(kinds))
    for t in d["table"]:
        T = t["type"]
        lo, s, _ = poly(t["rows"])
        print("   type %2d  %-28s Ext = t^%d %s" % (T, lab[T], lo, list(s)))
    out["A3_w2"]["labels"] = {str(T): lab[T] for T in lab}
    # Kostant partitions of delta: affine D4 (centre 2, leaves 1, 3, WL, WR), affine D5
    d4 = kostant((2, 1, 1, 1, 1), [(0, 1), (0, 2), (0, 3), (0, 4)])
    d5 = kostant((2, 2, 1, 1, 1, 1), [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5)])
    print("== Kostant partitions of delta into real roots: affine D4 %d (+4 imaginary), affine D5 %d (+5 imaginary)" % (d4[0], d5[0]))
    out["kostant"] = dict(D4=[d4[0], 4], D5=[d5[0], 5])
    json.dump(out, open(D + "types.json", "w"), indent=1)


if __name__ == "__main__":
    main()
