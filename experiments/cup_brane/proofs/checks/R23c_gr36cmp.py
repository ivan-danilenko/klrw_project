"""
R23c (referee of 23 round 3, section 14.4(d)) -- own comparison of the Gr(3,6) chart at 456 with the certified KLRW stack
321432543, and how much the multiset match says.  Pure python.

(1) KLRW side, own parser of 21_data/r6_missing_A5_w3_321432543_s23.json: every row with a non-empty 'surviving' list;
    consistency of the Ext polynomial sum_m t^h over all rows with the same footprint (type); multiset over types.
(2) model side: components (23_data/gr36_all_456.json) with local IH ell: 1 for linear K, the stored ell otherwise
    (the binomial ones recomputed in R23c_toricg.py, the 11 others = D' (10) and {det A = 0} (1), checked by hand in the
    report); eta = t^{dim K} ell(t^{-2}).
(3) accident analysis: the number of non-negative integer tables n[d][ell] (d = 0..9, ell among the local-IH types that
    occur, deg ell < d/2) with the given numbers of components by d and the given terms by h; and the same with only the
    numbers by d and the total 520.  If the first count is 1, the multiset match carries exactly the information of the
    two vectors (by d, by h); otherwise more.

    python3 R23c_gr36cmp.py 21_data/r6_missing_A5_w3_321432543_s23.json 23_data/gr36_all_456.json 23_data/localih2_gr36_all_456.json
"""
import sys
import json
import ast
from collections import Counter, defaultdict
import itertools


def klrw_types(path):
    d = json.load(open(path))
    byfp = defaultdict(set)
    for r in d["rows"] + d.get("new_rows", []):
        surv = r["surviving"]
        surv = ast.literal_eval(surv) if isinstance(surv, str) else surv
        if not surv:
            continue
        c = Counter()
        for h, a, m in surv:
            c[int(h)] += int(m)
        byfp[r["footprint"]].add(tuple(sorted(c.items())))
    incons = {fp: v for fp, v in byfp.items() if len(v) > 1}
    return {fp: next(iter(v)) for fp, v in byfp.items()}, incons


def main():
    kpath, cpath, lpath = sys.argv[1:4]
    types, incons = klrw_types(kpath)
    print("KLRW: %d types (footprints), %d with inconsistent Ext polynomials across rows" % (len(types), len(incons)))
    kl = Counter(types.values())
    D = json.load(open(cpath))
    LI = json.load(open(lpath))
    mo = Counter()
    ells = Counter()
    for c, o in zip(D["comps"], LI):
        ell = [1] if c["smooth"] else o["ell"]
        assert ell is not None
        ells[(c["dimK"], tuple(ell))] += 1
        eta = Counter()
        for k, cf in enumerate(ell):
            if cf:
                eta[c["dimK"] - 2 * k] += cf
        mo[tuple(sorted(eta.items()))] += 1
    diff = {k: (kl[k], mo[k]) for k in set(kl) | set(mo) if kl[k] != mo[k]}
    tot_k = sum(m for k, v in kl.items() for h, m in k for _ in range(v))
    tot_m = sum(m for k, v in mo.items() for h, m in k for _ in range(v))
    print("multisets of Ext polynomials: KLRW %d classes, model %d classes, differing classes %d; summands %d / %d" % (
        len(kl), len(mo), len(diff), tot_k, tot_m))
    byh = [0] * 10
    for k, v in kl.items():
        for h, m in k:
            byh[h] += m * v
    bydim = [0] * 10
    for (dk, ell), v in ells.items():
        bydim[dk] += v
    print("terms by h %s; components by dim %s" % (byh, bydim))
    # (3) accident analysis
    LT = sorted(set(ell for (_, ell) in ells), key=lambda e: (len(e), e))
    print("local-IH types occurring: %s" % [list(e) for e in LT])

    def allowed(d, ell):
        return all(cf == 0 for k, cf in enumerate(ell) if k > 0 and 2 * k >= d)

    # With x_d, y_d, z_d = numbers of components of dim d with ell = 1+s, 1+s+s^2, (1+s)^2 (the rest smooth):
    # terms[h] - bydim[h] = u_{h+2} + v_{h+4},  u = x + y + 2z,  v = y + z;  x needs d >= 3, y, z need d >= 5.
    e = [byh[h] - bydim[h] for h in range(10)]

    def count_tables(use_h):
        # enumerate (x_d, y_d, z_d) for d = 3..9 with x + y + z <= bydim[d]; check the h-equations (use_h) or the
        # total sum ell(1) = 520 only (sum = 354 + sum_d (x_d + 2 y_d + 3 z_d))
        opts = {}
        for d in range(10):
            L = []
            for x in range(bydim[d] + 1 if d >= 3 else 1):
                for y in range((bydim[d] - x + 1) if d >= 5 else 1):
                    for z in range((bydim[d] - x - y + 1) if d >= 5 else 1):
                        L.append((x, y, z))
            opts[d] = L
        if not use_h:
            # number of tables with sum_d (x + 2y + 3z) = 520 - 354
            target = 520 - sum(bydim)
            ways = Counter({0: 1})
            for d in range(10):
                new = Counter()
                for t, w in ways.items():
                    for (x, y, z) in opts[d]:
                        t2 = t + x + 2 * y + 3 * z
                        if t2 <= target:
                            new[t2] += w
                ways = new
            return ways.get(target, 0)
        # with h: process d from 9 down; equation for h = d - 2 involves u_d and v_{d+2}
        U = {d: Counter() for d in range(12)}
        sols = Counter({(): 1})
        # state: (v_{d+1}, v_{d+2}) needed for equations h = d-2 -> u_d + v_{d+2} = e_{d-2}
        states = Counter({(0, 0): 1})          # (v_{d+1}, v_{d+2}) for d = 9: v_10 = v_11 = 0
        for d in range(9, -1, -1):
            new = Counter()
            for (v1, v2), w in states.items():
                for (x, y, z) in opts[d]:
                    u, v = x + y + 2 * z, y + z
                    if d >= 2 and u + v2 != e[d - 2]:
                        continue
                    new[(v, v1)] += w
            states = new
        # equations h = 8, 9 (u_10, u_11 = 0, v_12, v_13 = 0): e_8 = e_9 = 0 needed
        assert e[8] == 0 and e[9] == 0
        return sum(w for (v0, v1), w in states.items())
    n1 = count_tables(True)
    print("tables n[d][ell] with the given components by d AND terms by h: %d" % n1)
    n2 = count_tables(False)
    print("tables with the given components by d and total 520 only: %d" % n2)


if __name__ == "__main__":
    main()
