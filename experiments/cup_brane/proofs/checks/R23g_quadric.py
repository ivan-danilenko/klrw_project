"""
R23g -- independent recomputation for D_n omega_1 (X = Q^{2n-2}): the components of Lambda cell by cell (own chart, own
GT equations via det(1+M) = 1 + e1 + e2 for the rank <= 2 compressions, own decomposition R23g_decomp.py, prime 31991),
identification with my own enumeration of the section-4 model K(F,H,pi), IP by Lemma 4.2 (own code), terms by h,
comparison with 23's cell files (keys computed by me from 23's ideals) and with 23_data/thr_D6_w1.json and
26_data/terms_D6_w1.json (Ext multisets).

    sage -python R23g_quadric.py n [cells...] [--char p] [--tmax S] [--model-only]
"""
import sys
import os
import json
import itertools
import time
from collections import Counter, defaultdict
from fractions import Fraction
from sage.all import GF, PolynomialRing, matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib.util
spec = importlib.util.spec_from_file_location("R23g_decomp", os.path.join(HERE, "R23g_decomp.py"))
DEC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(DEC)


def labels(n):
    return list(range(1, n + 1)) + [-i for i in range(n, 0, -1)]


def eps(k, n):
    v = [0] * n
    v[abs(k) - 1] = 1 if k > 0 else -1
    return v


def to_simple_roots(v, n):
    """eps coordinates -> D_n simple-root coordinates (alpha_i = e_i - e_{i+1}, alpha_n = e_{n-1} + e_n)"""
    s = [sum(v[:j + 1]) for j in range(n)]
    b = [Fraction(s[j]) for j in range(n - 2)]
    xy = Fraction(v[n - 2]) + b[n - 3]
    y = (xy + v[n - 1]) / 2
    x = (xy - v[n - 1]) / 2
    out = b + [x, y]
    return out


def is_pos_root(v):
    nz = [x for x in v if x != 0]
    return len(nz) == 2 and nz[0] > 0


def chart(n, s, K0):
    L = labels(n)
    others = [k for k in L if k not in (s, -s)]
    nm = lambda k: ("p%d" % k) if k > 0 else ("m%d" % -k)
    an = ["a_" + nm(k) for k in others]
    bn = ["b_" + nm(k) for k in others]
    R = PolynomialRing(K0, an + bn + ["z"], order="degrevlex")
    a = dict(zip(others, R.gens()[:len(others)]))
    b = dict(zip(others, R.gens()[len(others):2 * len(others)]))
    z = R.gens()[-1]
    u = {k: R(0) for k in L}
    w = {k: R(0) for k in L}
    u[s] = R(1)
    for k in others:
        u[k] = a[k]
        w[k] = b[k]
    u[-s] = -sum(a[j] * a[-j] for j in others if j > 0)
    w[-s] = -sum(a[k] * b[-k] for k in others)
    # checks: <u,u> = 0, <u,w> = 0 with <v,v'> = sum_l v_l v'_{-l}
    assert sum(u[l] * u[-l] for l in L) == 0
    assert sum(u[l] * w[-l] for l in L) == 0
    # x v = <v,w> u - <v,u> w : x[i][j] = u_i w_{-j} - w_i u_{-j}
    X = matrix(R, [[u[i] * w[-j] - w[i] * u[-j] for j in L] for i in L])
    X2 = X * X
    G = X * z + X2 * (z ** 2) / 2
    pos = {l: i for i, l in enumerate(L)}
    flags = [list(range(1, m + 1)) for m in range(1, n + 1)] + [list(range(1, n)) + [-n]]
    eqs = []
    for F in flags:
        idx = [pos[l] for l in F]
        M = G.matrix_from_rows_and_columns(idx, idx)
        e1 = M.trace()
        e2 = (e1 ** 2 - (M * M).trace()) / 2
        f = e1 + e2
        byz = defaultdict(lambda: R(0))
        for mon, cf in f.dict().items():
            ml = list(mon)
            byz[ml[-1]] += cf * R.monomial(*(ml[:-1] + [0]))
        for e, val in byz.items():
            assert e >= 1
            if val != 0:
                eqs.append(val)
    Rb = PolynomialRing(K0, an + bn, order="degrevlex")
    phi = R.hom(list(Rb.gens()) + [0], Rb)
    eqs = [phi(e) for e in eqs]
    a = {k: Rb(str(v)) for k, v in a.items()}
    b = {k: Rb(str(v)) for k, v in b.items()}
    um = -sum(a[j] * a[-j] for j in others if j > 0)
    # weights of base coordinates (simple-root coordinates) and the cell
    wt, cell = {}, []
    for k in others:
        v = [x - y for x, y in zip(eps(k, n), eps(s, n))]
        r = to_simple_roots(v, n)
        assert all(x.denominator == 1 for x in r)
        wt[a[k]] = [int(x) for x in r]
        if is_pos_root(v):
            cell.append(a[k])
    return Rb, a, b, eqs, wt, cell, um, others


def weight_order_min(fps, n):
    """the dominance-minimal element of a set of signed indices (= Bruhat max, 23's p_max)"""
    for m in fps:
        if all(all(x >= 0 for x in to_simple_roots([p - q for p, q in zip(eps(o, n), eps(m, n))], n)) for o in fps):
            return m
    return None


def model(n):
    """my enumeration of 23 section 4: (F, H (with signs), pi) with blocks of size >= 2 pairwise aligned and max F < min P"""
    out = []
    idx = list(range(1, n + 1))
    for assign in itertools.product(("F", "H", "P"), repeat=n):
        F = [j for j, x in zip(idx, assign) if x == "F"]
        Hs = [j for j, x in zip(idx, assign) if x == "H"]
        P = [j for j, x in zip(idx, assign) if x == "P"]
        if F and P and max(F) >= min(P):
            continue
        if not P and not Hs:
            continue
        # aligned partitions of P into blocks of size >= 2: consecutive runs in increasing order
        parts = []
        m = len(P)
        if m == 1:
            continue
        for cuts in itertools.product((0, 1), repeat=max(m - 1, 0)):
            blocks, cur = [], [P[0]] if P else []
            for i, c in enumerate(cuts):
                if c:
                    blocks.append(cur)
                    cur = [P[i + 1]]
                else:
                    cur.append(P[i + 1])
            if P:
                blocks.append(cur)
            if all(len(B) >= 2 for B in blocks):
                parts.append(blocks)
        if not P:
            parts = [[]]
        for blocks in parts:
            for signs in itertools.product((1, -1), repeat=len(Hs)):
                H = [j * sg for j, sg in zip(Hs, signs)]
                d = len(H) + sum(2 * len(B) - 1 for B in blocks) - 1
                fps = frozenset(H + [j for B in blocks for j in B] + [-j for B in blocks for j in B])
                out.append(dict(F=F, H=H, blocks=blocks, d=d, fps=fps))
    return out


def IP_lemma42(blocks, d):
    """IP(K) = sum_k l_k s^k [d - 2k + 1], l = prod_B (1 + s^{|B|-1}); list of coefficients in s"""
    l = [1]
    for B in blocks:
        f = [0] * (len(B)) ; f[0] += 1 ; f[len(B) - 1] += 1
        new = [0] * (len(l) + len(f) - 1)
        for i, x in enumerate(l):
            for j, y in enumerate(f):
                new[i + j] += x * y
        l = new
    ip = [0] * (d + 1)
    for k, lk in enumerate(l):
        if lk and d - 2 * k + 1 > 0:
            for j in range(k, d - k + 1):
                ip[j] += lk
        elif lk:
            raise AssertionError("primitive class beyond the middle")
    assert ip == ip[::-1]
    return ip


def model_equations(mdl, ychart):
    """the model's equations in the chart (ychart: signed index -> chart function)"""
    eqs = []
    for j in mdl["F"]:
        eqs += [ychart[j], ychart[-j]]
    for h in mdl["H"]:
        eqs.append(ychart[-h])
    for B in mdl["blocks"]:
        eqs.append(sum(ychart[j] * ychart[-j] for j in B))
    return eqs


def keys_from_23(n, s, js, K0, Rb, a, um, others):
    """keys (fixed points, dim K) of 23's components from their ideals of K (their names a1, am1, ...)"""
    names = js["anames"]
    R23 = PolynomialRing(K0, names, order="degrevlex")
    # my a_k <-> their a<k> / am<k>
    mp = {}
    for k in others:
        mp[k] = R23(("a%d" % k) if k > 0 else ("am%d" % -k))
    um23 = -sum(mp[j] * mp[-j] for j in others if j > 0)
    out = []
    for c in js["comps"]:
        I = R23.ideal([R23(g) for g in c["K"]]) if c["K"] else R23.ideal([R23(0)])
        fps = {s}
        for k in others:
            if I.reduce(mp[k]) != 0:
                fps.add(k)
        if I.reduce(um23) != 0:
            fps.add(-s)
        out.append((frozenset(fps), int(c["dimK"])))
    return out


def main():
    a_ = sys.argv[1:]
    n = int(a_[0])
    p = int(a_[a_.index("--char") + 1]) if "--char" in a_ else 31991
    tmax = int(a_[a_.index("--tmax") + 1]) if "--tmax" in a_ else 600
    cells = [x for x in a_[1:] if (x.startswith("+") or x.startswith("-")) and x[1:].isdigit()]
    if not cells:
        cells = ["%+d" % s for s in labels(n)]
    K0 = GF(p)
    N = 2 * n - 2
    t0 = time.time()
    M = model(n)
    for m in M:
        m["pmax"] = weight_order_min(m["fps"], n)
    by_cell = Counter(m["pmax"] for m in M)
    print("model D_%d: %d triples; per cell %s" % (n, len(M), {("%+d" % k): v for k, v in sorted(by_cell.items())}))
    # IP, terms
    terms = [0] * (2 * N + 1)
    extc = Counter()
    for m in M:
        ip = IP_lemma42(m["blocks"], m["d"])
        m["ip"] = ip
        cod = N - m["d"]
        for j, x in enumerate(ip):
            terms[cod + 2 * j] += x
        extc[(cod, tuple(ip))] += 1
    print("model terms by h: %s, total %d, %d distinct Ext polynomials" % (terms, sum(terms), len(extc)))
    by_dim = Counter(m["d"] for m in M)
    print("model by dim K: %s" % [by_dim.get(d, 0) for d in range(N + 1)])
    # compare with 23's thr file and 26's terms file (n = 6)
    if n == 6:
        thr = json.load(open(os.path.join(HERE, "23_data", "thr_D6_w1.json")))
        ext23 = Counter({(c[0], tuple(c[1])): c[2] for c in thr["ext_classes"]})
        print("23 thr_D6_w1.json: terms equal: %s; Ext multiset equal: %s" % (thr["terms_by_h"] == terms, ext23 == extc))
        f26 = os.path.join(HERE, "26_data", "terms_D6_w1.json")
        if os.path.exists(f26):
            t26 = json.load(open(f26))
            print("26 terms_D6_w1.json keys: %s" % list(t26.keys())[:12])
            tb = t26.get("terms_by_h") or t26.get("terms")
            tb2 = list(tb)
            while tb2 and tb2[-1] == 0 and len(tb2) > len(terms):
                tb2.pop()
            print("26 terms: %s ; equal to mine: %s" % (tb2, tb2 == terms))
            types = t26.get("types") or t26.get("ext") or None
            if isinstance(types, list) and types and isinstance(types[0], dict):
                c26 = Counter()
                for T in types:
                    e = T.get("ext") or T.get("Ext") or T.get("poly")
                    if e is None:
                        continue
                    # ext as list of coefficients by t-degree
                    lo = next(i for i, x in enumerate(e) if x)
                    ee = list(e[lo::2])
                    while ee and ee[-1] == 0:
                        ee.pop()
                    assert all(x == 0 for x in e[lo + 1::2])
                    c26[(lo, tuple(ee))] += 1
                print("26 Ext multiset (%d types) equal to my model's: %s" % (sum(c26.values()), c26 == extc))
    if "--model-only" in a_:
        return
    allok = True
    for cs in cells:
        s = int(cs)
        tc = time.time()
        Rb, a, b, eqs, wt, cell, um, others = chart(n, s, K0)
        comps, unf, maxdim = DEC.decompose_cell(Rb, cell, list(b.values()), eqs, wt, N, tmax=tmax)
        keys = []
        dupK = 0
        seenK = defaultdict(list)
        ident = Counter()
        for c in comps:
            E, dK = DEC.projection_ideal(c)
            sub = c["sub"]
            fps = {s} | {k for k in others if str(a[k]) in c["support"]}
            umv = Rb.hom([sub[v] for v in Rb.gens()], c["Rs"])(um)
            if c["P"].reduce(umv) != 0:
                fps.add(-s)
            key = (frozenset(fps), int(dK))
            keys.append(key)
            gk = (tuple(c["support"]), tuple(sorted(str(g) for g in E.groebner_basis())))
            seenK[gk].append(1)
            # identify with model triples of this key and p_max
            ych = {k: Rb.hom([sub[v] for v in Rb.gens()], c["Rs"])(a[k]) for k in others}
            ych[s] = c["Rs"](1)
            ych[-s] = umv
            cands = [m for m in M if m["fps"] | (set() ) == key[0] and m["d"] == key[1]]
            hits = [m for m in cands if all(c["P"].reduce(e) == 0 for e in model_equations(m, ych))]
            ident[len(hits)] += 1
            c["model"] = hits[0] if len(hits) == 1 else None
        dupK = sum(len(v) - 1 for v in seenK.values())
        used = Counter(id(c["model"]) for c in comps if c["model"] is not None)
        pred = by_cell.get(s, 0)
        line = ("cell %s: |J|=%d, found %d (model %d), unfinished %d, max stratum dim %d, duplicate K %d, "
                "identified with exactly one model triple: %d, triples used twice: %d [%.0fs]" % (
                    cs, len(cell), len(comps), pred, len(unf), maxdim, dupK, ident.get(1, 0),
                    sum(1 for v in used.values() if v > 1), time.time() - tc))
        print(line)
        mk = Counter((frozenset(m["fps"]), m["d"]) for m in M if m["pmax"] == s)
        ok = (Counter(keys) == mk) and not unf and dupK == 0 and ident.get(1, 0) == len(comps)
        f23 = os.path.join(HERE, "23_data", "cells7", "Dq_%d_%s.json" % (n, cs))
        if os.path.exists(f23):
            js = json.load(open(f23))
            k23 = keys_from_23(n, s, js, K0, Rb, a, um, others)
            eq23 = Counter(k23) == Counter(keys)
            print("    keys = model keys: %s; keys = 23's (%d comps) keys: %s" % (Counter(keys) == mk, len(k23), eq23))
            ok = ok and eq23
        else:
            print("    keys = model keys: %s; (no 23 file)" % (Counter(keys) == mk))
        allok = allok and ok
        sys.stdout.flush()
    print("ALL CELLS OK" if allok else "SOME CELL DIFFERS")
    print("total %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
