"""
R23g (referee of 23 round 7) -- independent recomputation of the right-hand side of the per-cell prediction
    #{K : p_max(K) = p_mu} =?= dim (U(n^-) (x) V(omega))_mu = sum_{nu in wt V(omega)} P(nu - mu)
for every cell of the six cases, with my own root systems, weight orbits and Kostant partition function
(coin-change DP over the positive roots on a box; no code of 23 imported except, for E_6 only, the
index -> weight labels of 23_e6.py, which are matched to my weights by their root coordinates).

Compares with 23_logs/pred_cells.log and with the counts found (23_data/cells*/ files, number of components).

    python3 R23g_kostant.py
"""
import itertools
import json
import os
import re
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))


def cartan(t, n):
    C = [[0] * n for _ in range(n)]
    for i in range(n):
        C[i][i] = 2
    edges = []
    if t == "A":
        edges = [(i, i + 1) for i in range(n - 1)]
    elif t == "D":          # nodes 0..n-1; n-3 joined to n-2 and n-1 (Bourbaki: alpha_{n-1}, alpha_n the spin nodes)
        edges = [(i, i + 1) for i in range(n - 2)] + [(n - 3, n - 1)]
    elif t == "E":          # Bourbaki E_6: 1-3-4-5-6, 2-4 ; nodes 0..5 = alpha_1..alpha_6
        edges = [(0, 2), (2, 3), (3, 4), (4, 5), (1, 3)]
    for i, j in edges:
        C[i][j] = C[j][i] = -1
    return C


def positive_roots(C):
    n = len(C)
    simple = [tuple(1 if j == i else 0 for j in range(n)) for i in range(n)]
    roots = set(simple)
    layer = list(simple)
    while layer:
        new = []
        for b in layer:
            for i in range(n):
                # p = max k with b - k alpha_i a root (or 0); q = p - <b, alpha_i^vee>
                p = 0
                while True:
                    c = list(b)
                    c[i] -= p + 1
                    if tuple(c) in roots and all(x >= 0 for x in c):
                        p += 1
                    else:
                        break
                pair = sum(C[i][j] * b[j] for j in range(n))     # <b, alpha_i^vee> (symmetric C)
                q = p - pair
                if q > 0:
                    c = list(b)
                    c[i] += 1
                    c = tuple(c)
                    if c not in roots:
                        roots.add(c)
                        new.append(c)
        layer = new
    return sorted(roots, key=lambda r: (sum(r), r))


def minuscule_weights(C, k):
    """weights nu of V(omega_k) as b = omega_k - nu in simple-root coordinates (BFS by lowering)"""
    n = len(C)
    start = tuple([0] * n)
    seen = {start}
    out = [start]
    q = [start]
    while q:
        b = q.pop(0)
        for i in range(n):
            pair = (1 if i == k else 0) - sum(C[i][j] * b[j] for j in range(n))   # <nu, alpha_i^vee>
            assert pair in (-1, 0, 1), "not minuscule"
            if pair == 1:
                c = list(b)
                c[i] += 1
                c = tuple(c)
                if c not in seen:
                    seen.add(c)
                    out.append(c)
                    q.append(c)
    return out


def kostant_table(R, box):
    """P(beta) for all 0 <= beta <= box (componentwise), unbounded coin change over the roots"""
    ranges = [range(x + 1) for x in box]
    allb = sorted(itertools.product(*ranges), key=sum)
    P = {b: 0 for b in allb}
    P[tuple([0] * len(box))] = 1
    for r in R:
        for b in allb:                  # increasing total height: b - r is processed before b
            c = tuple(x - y for x, y in zip(b, r))
            if all(x >= 0 for x in c):
                P[b] += P[c]
    return P


def per_cell(t, n, k):
    C = cartan(t, n)
    R = positive_roots(C)
    W = minuscule_weights(C, k)
    box = tuple(max(b[i] for b in W) for i in range(n))
    P = kostant_table(R, box)
    res = {}
    for bm in W:                      # mu with omega - mu = bm
        tot = 0
        for bn in W:                  # nu - mu = bm - bn
            d = tuple(x - y for x, y in zip(bm, bn))
            if all(x >= 0 for x in d):
                tot += P[d]
        res[bm] = tot
    return R, W, res


# ------------------------------------------------------------------- labels of 23 (my own conversion)
def label_A(k, n, S):
    # omega_k - eps_S = sum_i b_i alpha_i, b_i = min(i,k) - |S cap [1..i]|
    return tuple(min(i, k) - sum(1 for s in S if s <= i) for i in range(1, n))


def to_roots_D(n, diff):
    """eps-coordinates diff (Fractions) -> simple-root coordinates for D_n (alpha_i = e_i - e_{i+1}, i<n;
    alpha_n = e_{n-1} + e_n): b_j for j <= n-2 = sum_{i<=j} diff_i; b_{n-1}, b_n from the last two"""
    s = [sum(diff[:j + 1]) for j in range(n)]
    b = [s[j] for j in range(n - 2)]
    # sum_{i<=n-1} diff_i = b_{n-2} + b_{n-1}... solve: coefficient of e_{n-1}: b_{n-2}' ; use direct formulas
    # vector = sum_{j<n-1} b_j (e_j - e_{j+1}) + x (e_{n-1} - e_n) + y (e_{n-1} + e_n)
    # e_n coefficient: -x + y = diff_n ; e_{n-1} coefficient: -b_{n-2} + x + y = diff_{n-1}
    bn2 = b[n - 3] if n >= 3 else 0
    xy = diff[n - 2] + bn2
    y = (xy + diff[n - 1]) / 2
    x = (xy - diff[n - 1]) / 2
    out = b + [x, y]
    assert all(Fraction(v).denominator == 1 for v in out)
    return tuple(int(v) for v in out)


def label_Dspin(n, signs):
    diff = [Fraction(1 - s, 2) for s in signs]
    return to_roots_D(n, diff)


def label_Dq(n, s):
    mu = [0] * n
    mu[abs(s) - 1] = 1 if s > 0 else -1
    diff = [Fraction((1 if j == 0 else 0) - mu[j]) for j in range(n)]
    return to_roots_D(n, diff)


def read_pred(path):
    pred = {}
    case = None
    for line in open(path):
        m = re.match(r"^(\S+): (\d+) cells", line)
        if m:
            case = m.group(1)
            pred[case] = {}
            continue
        m = re.match(r"^\s+(\d+)\s+(\S+)\s+(\d+)\s*$", line)
        if m and case:
            pred[case][m.group(2)] = (int(m.group(1)), int(m.group(3)))
    return pred


def found_counts(tag):
    """number of components in 23's cell files for this case (cells / cells7), and whether unfinished"""
    out = {}
    for d in ("23_data/cells", "23_data/cells7"):
        dd = os.path.join(HERE, d)
        for f in os.listdir(dd):
            if f.startswith(tag + "_") and f.endswith(".json") and not any(x in f for x in ("pass1", "tasks", "hard")):
                lab = f[len(tag) + 1:-5]
                try:
                    js = json.load(open(os.path.join(dd, f)))
                except Exception:
                    continue
                comps = js["comps"] if isinstance(js, dict) else js
                unf = len(js.get("unfinished", [])) if isinstance(js, dict) else 0
                out[lab] = (len(comps), unf, d)
    return out


def main():
    pred = read_pred(os.path.join(HERE, "23_logs", "pred_cells.log"))
    cases = [("Dspin_5", "D", 5, 4), ("Dq_6", "D", 6, 0), ("A_3_7", "A", 6, 2), ("A_4_8", "A", 7, 3),
             ("Dspin_6", "D", 6, 5), ("E6_1", "E", 6, 0), ("Dq_5", "D", 5, 0), ("A_2_5", "A", 4, 1),
             ("A_3_6", "A", 5, 2), ("Dq_4", "D", 4, 0), ("A_2_4", "A", 3, 1)]
    e6lab = None
    allok = True
    for case, t, n, k in cases:
        R, W, res = per_cell(t, n, k)
        total = sum(res.values())
        print("%s: %d positive roots, %d weights, total sum_mu dim(U(n-) x V)_mu = %d" % (case, len(R), len(W), total))
        # labels
        labs = {}
        if case.startswith("A_"):
            kk, nn = int(case.split("_")[1]), int(case.split("_")[2])
            for S in itertools.combinations(range(1, nn + 1), kk):
                labs["".join(map(str, S))] = label_A(kk, nn, S)
        elif case.startswith("Dspin"):
            nn = int(case.split("_")[1])
            for s in itertools.product((1, -1), repeat=nn):
                if sum(1 for x in s if x < 0) % 2 == 0:
                    labs["".join("+" if x > 0 else "-" for x in s)] = label_Dspin(nn, s)
        elif case.startswith("Dq"):
            nn = int(case.split("_")[1])
            for s in list(range(1, nn + 1)) + [-i for i in range(nn, 0, -1)]:
                labs["%+d" % s] = label_Dq(nn, s)
        elif case.startswith("E6"):
            # 23's index -> weight labels (bookkeeping only; my counts are attached by root coordinates)
            import importlib.util
            spec = importlib.util.spec_from_file_location("e6", os.path.join(HERE, "23_e6.py"))
            try:
                from sage.all import QQ  # noqa: F401  (23_e6 needs sage)
                E6 = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(E6)
                for lab, b in E6.cell_contents():
                    labs[str(lab)] = tuple(int(x) for x in b)
            except Exception as ex:
                print("   (E_6 labels of 23 not available outside sage: %r; comparing multisets by cell dimension)" % ex)
        assert not labs or set(labs.values()) == set(W), "label weights != my weights"
        pr = pred.get(case, {})
        tag = {"E6_1": "E6"}.get(case, case)
        fc = found_counts(tag)
        bad = 0
        rows = []
        if labs:
            for lab, b in sorted(labs.items(), key=lambda x: (sum(x[1]), x[0])):
                mine = res[b]
                p = pr.get(lab)
                f = fc.get(lab)
                ok_p = (p is None) or (p[1] == mine and p[0] == sum(b))
                ok_f = (f is None) or (f[0] == mine) or (f[1] > 0)
                if not ok_p or (f is not None and f[1] == 0 and f[0] != mine):
                    bad += 1
                rows.append("   %-8s dim %2d  mine %6d  pred %6s  found %s" % (
                    lab, sum(b), mine, "-" if p is None else p[1],
                    "-" if f is None else ("%d%s" % (f[0], " (unfinished %d)" % f[1] if f[1] else ""))))
        else:
            from collections import defaultdict
            md = defaultdict(list)
            for b, c in res.items():
                md[sum(b)].append(c)
            pd = defaultdict(list)
            for lab, (dd, c) in pr.items():
                pd[dd].append(c)
            for dd in sorted(md):
                same = sorted(md[dd]) == sorted(pd.get(dd, []))
                bad += 0 if same else 1
                rows.append("   dim %2d mine %s pred %s %s" % (dd, sorted(md[dd]), sorted(pd.get(dd, [])), "=" if same else "DIFF"))
        for r in rows:
            print(r)
        if pr:
            print("   prediction log total %d; mine %d; cells disagreeing with prediction or a finished found count: %d"
                  % (sum(c for _, c in pr.values()), total, bad))
        allok = allok and bad == 0
    print("ALL AGREE" if allok else "DISAGREEMENT FOUND")


if __name__ == "__main__":
    main()
