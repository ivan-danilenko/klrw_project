#!/usr/bin/env python3
"""
R34 (referee of 34) -- independent recomputation of the graded Cartan matrix C' modulo q^4 from the states
(26 Lemma 26.1), written from the statement only; no import of 34_* or R26b_comb.

  G_st(q) = q^{N_s+N_t} * (sum over colour-preserving bijections w: s -> t, reds in order, of q^{deg psi_w}) * H(q^2),
  H(u)    = 1/((1-u)^n R_s(u) R_t(u)) = (1-u)^n / (P_s(u) P_t(u)),   P_s(u) = prod_{runs of s} prod_{j<=k} (1-u^j)
            (because R_s(u) = prod_runs [k]!_u = P_s(u)/(1-u)^n, n = number of black strands);
  deg psi_w = sum over the pairs of strands inverted by w of d(x,y): same black colour -2, adjacent black colours +1,
            black of colour k with a red of colour k +1, otherwise 0 (CONVENTIONS §4);
  C'_TW = sum_{s,t} a_s b_t G_st over the integer combinations of states of the types (26_data/terms_CASE.json).

Output: R34_data/cartan_CASE.json.gz ({"c1","c2","c3": {"T,W": v}}; checks), and a comparison with 34_data/cartan_CASE
(read only as data, for the comparison).

    python3 R34_cartan.py CASE
"""
import os
import sys
import json
import gzip
import itertools
from collections import defaultdict
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
KMAX = 3


def dynkin(case):
    typ, rank = case[0], int(case[1])
    E = set()
    if typ == "A":
        rank = int(case[1])
        E = {(i, i + 1) for i in range(1, rank)}
    elif typ == "D":
        E = {(i, i + 1) for i in range(1, rank - 1)} | {(rank - 2, rank)}
    return E | {(b, a) for a, b in E}


def parse(st):
    out = []
    for tok in st.split():
        if tok.startswith("W"):
            out.append(("R", int(tok[1:])))
        else:
            out.append(("B", int(tok)))
    return tuple(out)


class Series:
    def __init__(self, case):
        self.adj = dynkin(case)

    def d(self, x, y):
        if x[0] == "R" and y[0] == "R":
            return 0
        if x[0] == "R" or y[0] == "R":
            k = x[1] if x[0] == "R" else y[1]
            c = y[1] if x[0] == "R" else x[1]
            return 1 if c == k else 0
        if x[1] == y[1]:
            return -2
        return 1 if (x[1], y[1]) in self.adj else 0

    @staticmethod
    def runs(s):
        ks = []
        cur = None
        k = 0
        for x in s:
            if x[0] == "B" and cur is not None and x == cur:
                k += 1
                continue
            if cur is not None:
                ks.append(k)
            if x[0] == "B":
                cur, k = x, 1
            else:
                cur, k = None, 0
        if cur is not None:
            ks.append(k)
        return ks

    def numerator(self, s, t):
        """{deg: count} over colour-preserving bijections (reds in order)"""
        pos_s, pos_t = defaultdict(list), defaultdict(list)
        for i, x in enumerate(s):
            pos_s[x].append(i)
        for i, x in enumerate(t):
            pos_t[x].append(i)
        assert set(pos_s) == set(pos_t) and all(len(pos_s[x]) == len(pos_t[x]) for x in pos_s)
        keys = sorted(pos_s)
        opts = []
        for x in keys:
            if x[0] == "R":
                opts.append([tuple(pos_t[x])])
            else:
                opts.append(list(itertools.permutations(pos_t[x])))
        # reds: also the relative order of reds of DIFFERENT colours must be preserved (reds never cross)
        out = defaultdict(int)
        n = len(s)
        for ch in itertools.product(*opts):
            pi = [0] * n
            for x, img in zip(keys, ch):
                for i, j in zip(pos_s[x], img):
                    pi[i] = j
            reds = [pi[i] for i in range(n) if s[i][0] == "R"]
            if reds != sorted(reds):
                continue
            dg = 0
            for i in range(n):
                for j in range(i + 1, n):
                    if pi[i] > pi[j]:
                        dg += self.d(s[i], s[j])
            out[dg] += 1
        return out

    @staticmethod
    def H(s_runs, t_runs, n, K):
        """(1-u)^n / prod (1-u^j) as a power series in u to degree K"""
        ser = [comb(n, m) * (-1) ** m if m <= n else 0 for m in range(K + 1)]
        for k in list(s_runs) + list(t_runs):
            for j in range(1, k + 1):
                new = [0] * (K + 1)
                for a in range(K + 1):
                    if ser[a]:
                        for b in range(0, K + 1 - a, j):
                            new[a + b] += ser[a]
                ser = new
        return ser

    def G(self, s, t):
        num = self.numerator(s, t)
        rs, rt = self.runs(s), self.runs(t)
        Ns = sum(k * (k - 1) // 2 for k in rs)
        Nt = sum(k * (k - 1) // 2 for k in rt)
        n = sum(1 for x in s if x[0] == "B")
        base = Ns + Nt
        lo = min(num) + base
        K = max(0, (KMAX - lo) // 2 + 1)
        h = self.H(rs, rt, n, K)
        out = defaultdict(int)
        for dg, cnt in num.items():
            for m in range(K + 1):
                e = dg + base + 2 * m
                if e <= KMAX:
                    out[e] += cnt * h[m]
        return out


def main():
    case = sys.argv[1]
    terms = json.load(open(os.path.join(HERE, "26_data", "terms_%s.json" % case)))
    types = [[(parse(s), int(c)) for s, c in t["combination"]] for t in terms["types"]]
    n = len(types)
    S = Series(case)
    cache = {}
    cs = {1: {}, 2: {}, 3: {}}
    bad = defaultdict(int)
    for T in range(n):
        for W in range(n):
            tot = defaultdict(int)
            for s, a in types[T]:
                for t, b in types[W]:
                    k = (s, t)
                    if k not in cache:
                        cache[k] = S.G(s, t)
                    for e, v in cache[k].items():
                        tot[e] += a * b * v
            if any(v for e, v in tot.items() if e < 0):
                bad["negative power"] += 1
            if tot.get(0, 0) != (1 if T == W else 0):
                bad["q^0 != delta"] += 1
            for e in (1, 2, 3):
                if tot.get(e, 0):
                    cs[e]["%d,%d" % (T, W)] = tot[e]
    out = dict(case=case, ntypes=n, c1=cs[1], c2=cs[2], c3=cs[3], checks=dict(bad))
    os.makedirs(os.path.join(HERE, "R34_data"), exist_ok=True)
    with gzip.open(os.path.join(HERE, "R34_data", "cartan_%s.json.gz" % case), "wt") as f:
        json.dump(out, f)
    print("R34 cartan %s: %d types; [q^1] pairs %d (values %s), sum[q^2] %d, sum[q^3] %d; checks %s" % (
        case, n, len(cs[1]), sorted(set(cs[1].values())), sum(cs[2].values()), sum(cs[3].values()), dict(bad)))
    # comparison with 34's file (read as data only)
    a = json.load(gzip.open(os.path.join(HERE, "34_data", "cartan_%s.json.gz" % case), "rt"))
    arr34 = set("%d,%d" % tuple(x) for x in a["arrows"])
    arr_me = set(k for k, v in cs[1].items() if v == 1)
    print("  arrows: mine %d, 34's %d, equal %s" % (len(arr_me), len(arr34), arr_me == arr34))
    print("  [q^2]: equal %s (mine %d entries, 34's %d)" % (cs[2] == a["c2"], len(cs[2]), len(a["c2"])))
    print("  [q^3]: equal %s (mine %d entries, 34's %d)" % (cs[3] == a["c3"], len(cs[3]), len(a["c3"])))
    print("  whole flags equal: %s" % ([bool(t["member"]) for t in terms["types"]] == a["whole"]))


if __name__ == "__main__":
    main()
