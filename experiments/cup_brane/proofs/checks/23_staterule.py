#!/usr/bin/env python3
"""
23, round 5 -- rules for the representative state of a type, from the characters of 23_chars.py (pure python3).

    python3 23_staterule.py CASE [--nolex]     (CASE in A3_w2, D4_w1, A4_w2; needs 23_data/chars_CASE.json)

Parts (each prints a summary line):
  1. WHOLE STATES: states s of the block with A e_s = P_T<k> (one indecomposable summand), and DIVIDED whole states: s has
     runs c c (equal adjacent black colours; every colour occurs at most twice here) and the graded multiplicity vector of
     A e_s is [2]^{#runs} times that of a single P_T<k> (so A e_{s^div} = P_T for the divided-power idempotent of s).
     Writes 23_data/whole_CASE.json.
  2. CLASSES of whole states modulo invertible adjacent swaps (black c, c' different non-adjacent colours; a red W_k and a
     black c != k): number of classes per type.
  3. LEX test of the hypothesis "the representative is the extremal state of the character": for every total order of the
     alphabet, both reading directions and max / min: is the extremal state of supp ch(L_T) injective in T, and whole?
  4. TANGENT state: p_min = the Bruhat-minimal fixed point of K_T (ideal J), F = complementary filter; S = the boxes b of F
     whose attracting direction at p_min (target fixed point via the inversion root along a linear extension of F starting
     at J) is a Zariski tangent direction of K_T at p_min (type A: chart of Gr(2,n); type D: chart of Q); the state
     rev(J) W_L ext(S) W_R rev(F - S) (rev / ext = reverse / forward linear extension of the heap order).  In the whole
     class of T?  Split by smoothness of K_T at p_min.  Also: is the brane vertex (p_min, U = F - S) one carrying T in
     degree h = codim (21_data/top_CASE.json)?
"""
import json
import sys
import os
import gzip
import itertools
import importlib
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def runs(s):
    t = s.split()
    out, i = [], 0
    while i < len(t):
        j = i
        while j + 1 < len(t) and t[j + 1] == t[i] and t[i][0] != "W":
            j += 1
        out.append((t[i], j - i + 1))
        i = j + 1
    return out


def qfact(n):
    p = {0: 1}
    for k in range(1, n + 1):
        f = {2 * i - (k - 1): 1 for i in range(k)}
        q = {}
        for a, x in p.items():
            for b, y in f.items():
                q[a + b] = q.get(a + b, 0) + x * y
        p = q
    return p


def pdiv(poly, f):
    poly = dict(poly)
    out = {}
    fmax = max(f)
    while poly:
        top = max(poly)
        c = poly[top]
        if c % f[fmax]:
            return None
        k = top - fmax
        out[k] = c // f[fmax]
        for a, x in f.items():
            poly[a + k] = poly.get(a + k, 0) - x * out[k]
            if poly[a + k] == 0:
                del poly[a + k]
        if min(out) < -200:
            return None
    return out


def main():
    a = sys.argv[1:]
    case = a[0]
    D = json.load(open(os.path.join(HERE, "23_data", "chars_%s.json" % case)))
    comps = D["components"]
    t, n = D["ct"]
    rows = defaultdict(dict)
    for nm, ch in D["chars"].items():
        for s, poly in ch.items():
            rows[s][nm] = {int(k): v for k, v in poly.items()}
    # ---------------------------------------------------------------- 1. whole states
    wholeO, wholeD = defaultdict(list), defaultdict(list)
    for s, row in rows.items():
        f = {0: 1}
        for (x, m) in runs(s):
            if m > 1:
                g = qfact(m)
                nf = {}
                for p1, u in f.items():
                    for p2, v in g.items():
                        nf[p1 + p2] = nf.get(p1 + p2, 0) + u * v
                f = nf
        div = {}
        for nm, p in row.items():
            q = pdiv(p, f)
            if q is None:
                div = None
                break
            div[nm] = q
        if div is None or len(div) != 1 or sum(list(div.values())[0].values()) != 1:
            continue
        nm = list(div)[0]
        (wholeD if f != {0: 1} else wholeO)[nm].append(s)
    nboth = len([x for x in comps if x in wholeO or x in wholeD])
    print("%s 1. WHOLE: types with an ordinary whole state %d; with only divided whole states %d; with none %d (of %d); "
          "whole states: ordinary %d, divided %d" % (case, len(wholeO), len([x for x in wholeD if x not in wholeO]),
                                                    len(comps) - nboth, len(comps), sum(map(len, wholeO.values())),
                                                    sum(map(len, wholeD.values()))))
    json.dump(dict(ordinary=wholeO, divided=wholeD), open(os.path.join(HERE, "23_data", "whole_%s.json" % case), "w"))
    whole = {x: set(wholeO.get(x, [])) | set(wholeD.get(x, [])) for x in comps}
    # ---------------------------------------------------------------- 2. classes
    if t == "A":
        adj = {frozenset((i, i + 1)) for i in range(1, n)}
    else:
        adj = {frozenset((i, i + 1)) for i in range(1, n - 1)} | {frozenset((n - 2, n))}

    def invsw(x, y):
        if x[0] == "W" and y[0] == "W":
            return False
        if x[0] == "W" or y[0] == "W":
            r, b = (x, y) if x[0] == "W" else (y, x)
            return int(r[1:]) != int(b)
        return x != y and frozenset((int(x), int(y))) not in adj

    def cls(s):
        t0 = tuple(s.split())
        seen, st = {t0}, [t0]
        while st:
            u = st.pop()
            for i in range(len(u) - 1):
                if invsw(u[i], u[i + 1]):
                    v = u[:i] + (u[i + 1], u[i]) + u[i + 2:]
                    if v not in seen:
                        seen.add(v)
                        st.append(v)
        return set(" ".join(x) for x in seen)
    ncl = Counter()
    for x in comps:
        cl = set(min(cls(s)) for s in whole[x])
        ncl[len(cl)] += 1
    print("%s 2. CLASSES of whole states per type (modulo invertible swaps): %s" % (case, dict(ncl)))
    # ---------------------------------------------------------------- 3. lex
    if "--nolex" not in a:
        alpha = sorted(set(x for s in rows for x in s.split()))
        best = None
        ninj = 0
        tot = 0
        for perm in itertools.permutations(alpha):
            rank = {x: i for i, x in enumerate(perm)}
            for rev in (False, True):
                for mx in (True, False):
                    tot += 1
                    ext = {}
                    for nm, ch in D["chars"].items():
                        ss = sorted(ch, key=lambda s: tuple(rank[x] for x in (s.split()[::-1] if rev else s.split())))
                        ext[nm] = ss[-1] if mx else ss[0]
                    inj = len(set(ext.values())) == len(ext)
                    ninj += inj
                    good = sum(1 for x in comps if ext[x] in whole[x])
                    if best is None or good > best[0]:
                        best = (good, inj, perm, rev, mx)
        print("%s 3. LEX: %d orders x directions x max/min; injective labelling for %d; best number of types whose "
              "extremal state is whole: %d of %d (order %s, reversed %s, max %s)" % (
                  case, tot, ninj, best[0], len(comps), " < ".join(best[2]), best[3], best[4]))
    # ---------------------------------------------------------------- 4. tangent
    CH = importlib.import_module("23_chars")
    FX = importlib.import_module("23_fixed")
    cfg = CH.CASES[case]
    raw = json.load(gzip.open(os.path.join(HERE, cfg["states"]), "rt"))
    elements = {x: int(c) for x, c in raw["elements"]}
    less = set(tuple(x) for x in raw["less"])
    ideals = {int(k): set(v) for k, v in raw["ideals"].items()}
    wt, kof = CH.weights(os.path.join(HERE, cfg["states"]))
    lab2k = {wt[k]: k for k in ideals}
    redL, redR = "W%d" % int(raw["kL"]), "W%d" % int(raw["kR"])

    def simple(c):
        if t == "A":
            v = [0] * (n + 1)
            v[c - 1], v[c] = 1, -1
            return v
        v = [0] * n
        if c < n:
            v[c - 1], v[c] = 1, -1
        else:
            v[n - 2], v[n - 1] = 1, 1
        return v

    def refl(c, v):
        al = simple(c)
        k = 2 * sum(x * y for x, y in zip(al, v)) // sum(x * x for x in al)
        return [x - k * y for x, y in zip(v, al)]

    def lin_ext(S):
        S, out = list(S), []
        while S:
            m = sorted(x for x in S if not any((y, x) in less for y in S if y != x))
            out.append(m[0])
            S.remove(m[0])
        return out

    def target(J, b):
        ext = lin_ext([x for x in elements if x not in J])
        g = simple(elements[b])
        for x in reversed(ext[:ext.index(b)]):
            g = refl(elements[x], g)
        mu = FX.weight_of_ideal([t, n], int(raw["kL"]), [elements[p] for p in J])
        return FX.wlabel(tuple(m - x for m, x in zip(mu, g)), [t, n])

    def tangent_ok(c, p, q):
        if t == "A":
            x, y = int(p[0]), int(p[1])
            blk = {i: B for B in c["blocks"] for i in B}
            L = set(c["loops"])
            qs = {int(q[0]), int(q[1])}
            if qs & {x, y} == {x}:
                j = (qs - {x}).pop()
                return j not in L and j not in blk[x]
            j = (qs - {y}).pop()
            return j not in L and j not in blk[y]
        j, sq = int(q[1:]), (1 if q[0] == "+" else -1)
        if j in c["F"]:
            return False
        return not any(h == j and sq == -s for (h, s) in c["H"])

    def smooth_at(c, p):
        if t == "A":
            x, y = int(p[0]), int(p[1])
            return all(x in B or y in B for B in c["blocks"] if len(B) >= 2)
        return all(int(p[1:]) in B for B in c["blocks"])
    top = json.load(open(os.path.join(HERE, cfg["top"])))
    FPm = CH.FP
    types, _ = FPm.load_top(os.path.join(HERE, cfg["top"]), os.path.join(HERE, cfg["states"]))
    names = CH.label_types(types, wt, kof, list(comps.values()))
    tidx = {nm: T for T, nm in enumerate(names)}
    stat = Counter()
    out = {}
    for nm, c in comps.items():
        ks = [lab2k[f] for f in c["fixed"]]
        kmin = [k for k in ks if all(ideals[k] <= ideals[k2] for k2 in ks)]
        assert len(kmin) == 1
        kmin = kmin[0]
        p, J = wt[kmin], ideals[kmin]
        F = [x for x in elements if x not in J]
        S = [b for b in F if tangent_ok(c, p, target(J, b))]
        R = [b for b in F if b not in S]
        st = " ".join([str(elements[b]) for b in lin_ext(J)[::-1]] + [redL] + [str(elements[b]) for b in lin_ext(S)] +
                      [redR] + [str(elements[b]) for b in lin_ext(R)[::-1]])
        hit = bool(cls(st) & whole[nm])
        # brane vertex (kmin, U = R) in degree codim carrying T?
        U = tuple(sorted(R))
        vert = any(int(vs["k"]) == kmin and tuple(sorted(vs["U"])) == U and vs["h"] == c["codim"] and
                   any(TT == tidx[nm] for (TT, aa) in vs["summands"]) for vs in top["vertex_summands"])
        sm = smooth_at(c, p)
        stat[(sm, hit, vert, len(S) == c["dim"])] += 1
        out[nm] = dict(pmin=p, J=sorted(J), S=S, state=st, smooth=sm, whole=hit, brane_vertex=vert)
    print("%s 4. TANGENT: counts by (K smooth at p_min, tangent state whole, brane vertex (p_min, F-S) carries T at "
          "h = codim, |S| = dim K): %s" % (case, dict(sorted(stat.items()))))
    json.dump(out, open(os.path.join(HERE, "23_data", "tangent_%s.json" % case), "w"), indent=0)


if __name__ == "__main__":
    main()
