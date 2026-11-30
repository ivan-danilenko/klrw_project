"""
23, round 3 -- what P1/P2 predict for the zero-fibre side from the CERTIFIED KLRW data of the two triple-colour stacks
(21 section 11.5; rows + new_rows of 21_data/r6_missing_*.json).  For J = everything (sl_6 omega_3, 321432543) P1 = P2 says
Ext(Delta_J, L_T) = eta_{K,p} = t^{dim K} l_{K,p}(t^{-2}) (costalk; all weights repelling); for the D_5 omega_5 truncation P2
says the same for the components inside X_J through p_J.  So each type gives (dim K = top degree, local IH l at p).
Pure Python.   python3 23_tripred.py 21_data/r6_missing_A5_w3_321432543_s23.json [more files]
"""
import sys
import json
from collections import Counter


def types_of(path):
    d = json.load(open(path))
    rows = d["rows"] + [r for r in d.get("new_rows", []) if r not in d["rows"]]
    seen = {}
    for r in rows:
        if r["surviving"] and r["footprint"] not in seen:
            seen[r["footprint"]] = r
    return list(seen.values())


def main():
    for path in sys.argv[1:]:
        ts = types_of(path)
        ext = []
        for r in ts:
            c = Counter()
            for h, a, m in r["surviving"]:
                c[h] += m
            ext.append(c)
        N = max(max(c) for c in ext)
        tot = sum(sum(c.values()) for c in ext)
        byh = [sum(c.get(h, 0) for c in ext) for h in range(N + 1)]
        bydim = Counter(max(c) for c in ext)
        smooth = Counter(max(c) for c in ext if sum(c.values()) == 1)
        ell = Counter()
        bad = 0
        for c in ext:
            d = max(c)
            if any((d - h) % 2 for h in c):
                bad += 1
            l = tuple(c.get(d - 2 * k, 0) for k in range(d // 2 + 1))
            while len(l) > 1 and l[-1] == 0:
                l = l[:-1]
            ell[(l, d)] += 1
        print("%s: %d types, %d minimal summands, by h %s; parity violations %d" % (path, len(ts), tot, byh, bad))
        print("  predicted components by dim K: %s" % [bydim.get(q, 0) for q in range(N + 1)])
        print("  of them smooth at p (single-term Ext): %s" % [smooth.get(q, 0) for q in range(N + 1)])
        lk = Counter()
        for (l, d), v in ell.items():
            lk[l] += v
        for l in sorted(lk, key=lambda x: (len(x), x)):
            print("  local IH l(s) = %s: %d components, by dim K %s" % (
                "+".join("%d s^%d" % (c, k) for k, c in enumerate(l) if c), lk[l],
                {d: v for (l2, d), v in sorted(ell.items(), key=lambda z: z[0][1]) if l2 == l}))


if __name__ == "__main__":
    main()
