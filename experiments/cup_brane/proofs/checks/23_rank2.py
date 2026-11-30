"""
23 -- the combinatorial model for sl_n omega_2 (G/P = Gr(2,n)), compared with the computed minimal resolutions.

    python3 23_rank2.py N [--probe-log LOG] [--types-json FILE KEY]

Model (conjectural, section 3 of 23_minres_combinatorics.md):
  types  <->  pairs (L, pi): L a subset of [n] ("loops"), pi a set partition of [n] \\ L into m >= 2 blocks whose blocks of
              size >= 2 are pairwise aligned (max B < min B' or max B' < min B);
  K(L, pi) = { V in Gr(2, n) : V in C^{[n] \\ L}, rank(V -> C^B) <= 1 for every block B }, dim K = |N| + m - 4;
  sum_h dim Ext^h(L_cup, L_T) t^h = t^{codim K} IP(K; t^2), IP by the recursion of Lemma 3.3:
      IP(pi) = [Gr(2,m)] prod_j [b_j]  -  sum_{J' nonempty, blocks of size >= 3, m - |J'| >= 2} IP(pi \\ J') prod_{j in J'} E_{b_j}
      E_b(s) = s^2 + ... + s^{b-1}  (fibre cohomology minus the local IH 1 + s of the rank-<=1 cone).
Pure Python.
"""
import sys
import re
import json
import itertools
from collections import Counter
from functools import lru_cache


def setparts(s):
    s = list(s)
    if not s:
        yield []
        return
    a = s[0]
    for p in setparts(s[1:]):
        for i in range(len(p)):
            yield p[:i] + [[a] + p[i]] + p[i + 1:]
        yield [[a]] + p


def aligned(blocks):
    big = [b for b in blocks if len(b) >= 2]
    return all(max(b) < min(c) or max(c) < min(b) for b, c in itertools.combinations(big, 2))


def padd(a, b, sign=1):
    n = max(len(a), len(b))
    r = [(a[i] if i < len(a) else 0) + sign * (b[i] if i < len(b) else 0) for i in range(n)]
    while len(r) > 1 and r[-1] == 0:
        r.pop()
    return r


def pmul(a, b):
    r = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            r[i + j] += x * y
    return r


def qint(b):
    return [1] * b


def gr2(m):
    """Poincare polynomial of Gr(2, m) in s: [m][m-1]/[2]"""
    if m < 2:
        return [0]
    num = pmul(qint(m), qint(m - 1))
    # divide by 1+s
    out = []
    num = num[:]
    for i in range(len(num) - 1):
        c = num[i]
        out.append(c)
        num[i + 1] -= c
    assert num[-1] == 0
    return out


def E(b):
    """excess of H^*(P^{b-1}) over the local IH (= primitive cohomology 1 + s of the Segre P^1 x P^{b-1}) at the vertex
    of the cone of 2 x b matrices of rank <= 1:  s^2 + ... + s^{b-1}"""
    r = [0] * b
    for j in range(2, b):
        r[j] = 1
    while len(r) > 1 and r[-1] == 0:
        r.pop()
    return r


@lru_cache(maxsize=None)
def IP(sizes):
    """IH Poincare polynomial of K for block sizes `sizes` (sorted tuple), m = len(sizes) >= 2"""
    m = len(sizes)
    tot = gr2(m)
    for b in sizes:
        tot = pmul(tot, qint(b))
    big = [i for i, b in enumerate(sizes) if b >= 3]
    for r in range(1, len(big) + 1):
        for J in itertools.combinations(big, r):
            if m - r < 2:
                continue
            rest = tuple(sorted(b for i, b in enumerate(sizes) if i not in J))
            term = IP(rest)
            for i in J:
                term = pmul(term, E(sizes[i]))
            tot = padd(tot, term, -1)
    return tot


def model(n):
    out = []
    for L in range(n + 1):
        for loops in itertools.combinations(range(n), L):
            N = [i for i in range(n) if i not in loops]
            for p in setparts(N):
                if len(p) < 2 or not aligned(p):
                    continue
                sizes = tuple(sorted(len(b) for b in p))
                dimK = len(N) + len(p) - 4
                codim = 2 * (n - 2) - dimK
                ip = IP(sizes)
                assert len(ip) - 1 == dimK and ip == ip[::-1], (sizes, ip)
                out.append({"loops": loops, "blocks": [tuple(b) for b in p], "dimK": dimK, "codim": codim, "ip": ip})
    return out


def parse_probe_log(path):
    """multiset of (h0, coefficient list in s) from the 'Ext polynomials of the distinct probe types' block"""
    res = Counter()
    lines = open(path).read().splitlines()
    i = max(k for k, l in enumerate(lines) if "Ext polynomials of the distinct probe types" in l)
    for l in lines[i + 1:]:
        mm = re.match(r"\s+t\^(\d+) (\[.*\]) : (\d+)", l)
        if not mm:
            break
        h0 = int(mm.group(1))
        terms = eval(mm.group(2))
        deg = max(a for a, _ in terms) // 2
        co = [0] * (deg + 1)
        for a, c in terms:
            co[a // 2] = c
        res[(h0, tuple(co))] += int(mm.group(3))
    return res


def main():
    n = int(sys.argv[1])
    M = model(n)
    pred = Counter((t["codim"], tuple(t["ip"])) for t in M)
    tot = sum(sum(t["ip"]) for t in M)
    print("n=%d: %d types predicted, total multiplicity %d" % (n, len(M), tot))
    byh = Counter()
    for t in M:
        for j, c in enumerate(t["ip"]):
            byh[t["codim"] + 2 * j] += c
    print("predicted terms by h:", [byh[h] for h in range(0, 4 * (n - 2) + 1)])
    a = sys.argv[2:]
    data = None
    while a:
        o = a.pop(0)
        if o == "--probe-log":
            data = parse_probe_log(a.pop(0))
        elif o == "--types-json":
            f, key = a.pop(0), a.pop(0)
            data = Counter((t["shift_t"], tuple(t["ext"])) for t in json.load(open(f))[key]["types"])
    for key in sorted(pred, key=lambda k: (k[0], k[1])):
        d = data[key] if data is not None else None
        flag = "" if data is None or d == pred[key] else "   <-- data %d" % d
        print("  t^%d %s : %d%s" % (key[0], list(key[1]), pred[key], flag))
    if data is not None:
        extra = {k: v for k, v in data.items() if k not in pred}
        print("data classes not predicted:", extra)
        print("data: %d types, total multiplicity %d" % (sum(data.values()), sum(sum(k[1]) * v for k, v in data.items())))
        print("AGREE" if data == pred else "DIFFER: predicted - data = %s" % dict((pred - data)) + " ; data - predicted = %s" % dict(data - pred))


if __name__ == "__main__":
    main()
