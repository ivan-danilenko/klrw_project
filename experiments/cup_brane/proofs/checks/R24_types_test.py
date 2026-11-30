#!/usr/bin/env python3
"""
R24 -- independent data test of 24 Prop. 24.1 / Prop. 24.6 / Cor. 24.7 against the project's computed data.
Plain python3, reads small JSON files only (no klrw, no sage).  Memory << 1 GB.

    python3 R24_types_test.py            (all of A3_w2, A4_w2, D4_w1)

Inputs (all computed before 24 was written, none produced by this script):
  23_data/chars_CASE.json : graded characters  dim_q e_s L_T  of every simple L_T at every state s of the block
                            (23_chars.py, from the exact graded Cartan matrix of the types; verified there);
                            'components' = codim + IH polynomial of the type's label = its computed Ext polynomial
                            (23_chars.label_types asserts that the label matches the computed survivors);
                            'offsets'    = c_T = j - h of the type in the minimal resolution (21_data/top_CASE.json);
  21_data/types.json      : computed Ext polynomial (shift_t, ext) and representative state of each type number;
  21_data/top_CASE.json   : rows (h, j, mult) of the minimal resolution of the cup, per type number.

Tests.
  (1) Irr(T^+) = types T with e_s L_T = 0 for every state s with a black strand left of the first red strand;
      Irr(T^-) = the same with "right of the last red strand".  Predicted (Prop. 24.1): |Irr T^+| = |Irr T^-| = |W/W_P|,
      Irr T^+ n Irr T^- = {cup}.
  (2) Predicted (Cor. 24.7 in type A; 'expected' in general): the Ext polynomials of Irr(T^+) are t^codim IP(X_w; t^2) for
      the |W/W_P| Schubert varieties X_w of G/P_omega, those of Irr(T^-) the same for G/P_{omega^*}.  IP computed here
      from Kazhdan-Lusztig polynomials (own implementation, generic Coxeter code from the Cartan matrix).
  (3) Linearity (Prop. 24.6) in the self-dual normalisation: for each type find the shift k_T for which all its characters
      are palindromic (self-dual simple = Webster's pure normalisation); report c_T and k_T and whether the offsets of the
      minimal resolution become 0 in that normalisation (j = h exactly), on Irr(T^+-) and on all types.
  (4) Cross-check of labels: (codim, ip) of each label against types.json / top_CASE.json by representative state.
"""
import json
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))

CASES = {"A3_w2": (("A", 3), 2, 2), "A4_w2": (("A", 4), 2, 3), "D4_w1": (("D", 4), 1, 1)}


# ----------------------------------------------------------------------------------------------- Weyl group, KL polys
def cartan(ct):
    t, n = ct
    C = [[0] * n for _ in range(n)]
    for i in range(n):
        C[i][i] = 2
    edges = []
    if t == "A":
        edges = [(i, i + 1) for i in range(n - 1)]
    elif t == "D":
        edges = [(i, i + 1) for i in range(n - 2)] + [(n - 3, n - 1)]
    for a, b in edges:
        C[a][b] = C[b][a] = -1
    return C


def weyl(ct):
    C = cartan(ct)
    n = len(C)

    def refl(i, v):                      # s_i on a weight in fundamental-weight coordinates
        return tuple(v[j] - v[i] * C[i][j] for j in range(n))

    rho = tuple([1] * n)
    length = {rho: 0}
    order = [rho]
    frontier = [rho]
    while frontier:
        nxt = []
        for v in frontier:
            for i in range(n):
                u = refl(i, v)
                if u not in length:
                    length[u] = length[v] + 1
                    order.append(u)
                    nxt.append(u)
        frontier = nxt
    # element w <-> w(rho).  left mult: s_i w (rho) = refl(i, w rho).  right mult: w s_i (rho) = w(rho) - w(alpha_i);
    # get it via words: store a reduced word for each element
    word = {rho: ()}
    for v in order:
        for i in range(n):
            u = refl(i, v)
            if length[u] == length[v] + 1 and u not in word:
                word[u] = (i,) + word[v]          # u = s_i v
    def act_word(wd, vec):
        for i in reversed(wd):
            vec = refl(i, vec)
        return vec

    def right(v, i):                     # w s_i  as an element (key)
        return act_word(word[v], refl(i, rho))

    left = {(v, i): refl(i, v) for v in order for i in range(n)}
    rmul = {(v, i): right(v, i) for v in order for i in range(n)}
    return n, order, length, left, rmul


def kl_polys(ct):
    n, order, length, left, rmul = weyl(ct)
    e = order[0]
    bru = {e: {e}}
    P = {(e, e): [1]}

    def padd(a, b, sign=1):
        m = max(len(a), len(b))
        r = [(a[i] if i < len(a) else 0) + sign * (b[i] if i < len(b) else 0) for i in range(m)]
        while len(r) > 1 and r[-1] == 0:
            r.pop()
        return r

    def shift(a, k):
        return [0] * k + list(a)

    def getP(x, w):
        return P.get((x, w), [0])

    for w in order[1:]:
        s = next(i for i in range(n) if length[left[(w, i)]] < length[w])
        v = left[(w, s)]
        B = bru[v] | {left[(x, s)] for x in bru[v]}
        bru[w] = B
        mus = []
        for z in bru[v]:
            if z == v or length[left[(z, s)]] > length[z]:
                continue
            d = length[v] - length[z]
            if d % 2 == 1:
                pz = getP(z, v)
                k = (d - 1) // 2
                mu = pz[k] if k < len(pz) else 0
                if mu:
                    mus.append((z, mu))
        for x in B:
            sx = left[(x, s)]
            c = 1 if length[sx] < length[x] else 0
            r = padd(shift(getP(sx, v), 1 - c), shift(getP(x, v), c))
            for z, mu in mus:
                if x in bru[z]:
                    k = (length[w] - length[z]) // 2
                    r = padd(r, [mu * a for a in shift(getP(x, z), k)], -1)
            P[(x, w)] = r
    return n, order, length, rmul, bru, P


def schubert_ip(ct, k):
    """(codim, IP coefficients) of the Schubert varieties of G/P, P = maximal parabolic of node k (1-based)"""
    n, order, length, rmul, bru, P = kl_polys(ct)
    J = [j for j in range(n) if j != k - 1]
    # W_P Poincare polynomial
    WP = [v for v in order if all(True for _ in [0])]
    # elements of W_P: generated by J; compute by closure under right mult
    e = order[0]
    WPset = {e}
    fr = [e]
    while fr:
        nx = []
        for v in fr:
            for j in J:
                u = rmul[(v, j)]
                if u not in WPset:
                    WPset.add(u)
                    nx.append(u)
        fr = nx
    pWP = Counter(length[u] for u in WPset)
    pWP = [pWP.get(i, 0) for i in range(max(pWP) + 1)]
    lw0P = len(pWP) - 1
    lw0 = max(length.values())
    N = lw0 - lw0P
    maxreps = [w for w in order if all(length[rmul[(w, j)]] < length[w] for j in J)]
    out = []
    for w in maxreps:
        ip = Counter()
        for x in bru[w]:
            for i, a in enumerate(P[(x, w)]):
                ip[length[x] + i] += a
        ip = [ip.get(i, 0) for i in range(max(ip) + 1)]
        # divide by pWP
        q = []
        r = list(ip)
        while len(r) >= len(pWP):
            c = r[-1] // pWP[-1]
            q.append(c)
            off = len(r) - len(pWP)
            for i, a in enumerate(pWP):
                r[off + i] -= c * a
            r.pop()
        assert all(a == 0 for a in r), ("not divisible", ip, pWP)
        q = q[::-1]
        dim = length[w] - lw0P
        assert len(q) - 1 == dim, (q, dim)
        assert q == q[::-1], ("IP not palindromic", q)
        out.append((N - dim, tuple(q)))
    return N, sorted(out)


# ----------------------------------------------------------------------------------------------- data test
def reds(state):
    return [i for i, x in enumerate(state.split()) if x.startswith("W")]


def run(case):
    ct, k, kstar = CASES[case]
    d = json.load(open(os.path.join(HERE, "23_data", "chars_%s.json" % case)))
    tj = json.load(open(os.path.join(HERE, "21_data", "types.json")))[case]["types"]
    top = json.load(open(os.path.join(HERE, "21_data", "top_%s.json" % case)))
    comps, chars, offs, probe = d["components"], d["chars"], d["offsets"], d["type_probe"]
    names = sorted(chars)
    print("=" * 100)
    print("%s: %d types, %d states" % (case, len(names), d["nstates"]))

    # (4) label cross-check against types.json (computed Ext polynomials by representative state)
    by_state = defaultdict(list)
    for t in tj:
        by_state[t["rep_state"]].append((t["shift_t"], tuple(t["ext"]), t["type"]))
    rows = {t["type"]: t["rows"] for t in top["table"]}
    bad = 0
    tnum = {}
    for nm in names:
        c = comps[nm]
        cand = [x for x in by_state[probe[nm]] if x[0] == c["codim"] and x[1] == tuple(c["ip"])]
        if len(cand) < 1:
            bad += 1
        else:
            tnum[nm] = [x[2] for x in cand]
    print("(4) labels: %d of %d types have a type number with the same representative state and the same computed Ext "
          "polynomial in 21_data/types.json; failures %d" % (len(tnum), len(names), bad))
    # Ext polynomial from top rows, and c_T
    for nm in names:
        if nm in tnum and len(tnum[nm]) == 1:
            T = tnum[nm][0]
            hs = Counter()
            cs = set()
            for (h, j, m) in rows[T]:
                hs[h] += m
                cs.add(j - h)
            assert len(cs) == 1 and cs.pop() == offs[nm], (nm, rows[T], offs[nm])
            h0 = min(hs)
            ext = [hs.get(h0 + 2 * i, 0) for i in range((max(hs) - h0) // 2 + 1)]
            assert all(hs.get(h, 0) == 0 for h in range(h0, max(hs) + 1) if (h - h0) % 2), (nm, hs)
            assert h0 == comps[nm]["codim"] and ext == comps[nm]["ip"], (nm, h0, ext, comps[nm])

    # (1) supports
    pos, neg = [], []
    for nm in names:
        sup = [s for s, ch in chars[nm].items() if any(v for v in ch.values())]
        first = all(reds(s)[0] == 0 for s in sup)
        last = all(reds(s)[-1] == len(s.split()) - 1 for s in sup)
        if first:
            pos.append(nm)
        if last:
            neg.append(nm)
    cup = [nm for nm in names if comps[nm]["codim"] == 0]
    print("(1) |Irr T^+| = %d, |Irr T^-| = %d, |intersection| = %d %s, |union| = %d; cup (codim 0) = %s"
          % (len(pos), len(neg), len(set(pos) & set(neg)), sorted(set(pos) & set(neg)), len(set(pos) | set(neg)), cup))
    # also: types whose representative state has no black left of first red (23 §2 observation)
    rep_pos = [nm for nm in names if reds(probe[nm])[0] == 0]
    rep_neg = [nm for nm in names if reds(probe[nm])[-1] == len(probe[nm].split()) - 1]
    print("    (for comparison) types whose representative state has the reds at the ends: left %d, right %d"
          % (len(rep_pos), len(rep_neg)))

    # (2) Schubert prediction
    N, sch = schubert_ip(ct, k)
    Ns, schs = schubert_ip(ct, kstar)
    got_pos = sorted((comps[nm]["codim"], tuple(comps[nm]["ip"])) for nm in pos)
    got_neg = sorted((comps[nm]["codim"], tuple(comps[nm]["ip"])) for nm in neg)
    print("(2) dim G/P = %d, |W/W_P| = %d; Schubert (codim, IP):" % (N, len(sch)), sch)
    print("    Irr T^+ (codim, Ext/t^codim in t^2):", got_pos)
    print("    match T^+: %s;  match T^-: %s" % (got_pos == sch, got_neg == schs))
    for nm in sorted(pos):
        print("      T^+  %-22s codim %d ip %s  probe %s" % (nm, comps[nm]["codim"], comps[nm]["ip"], probe[nm]))
    for nm in sorted(neg):
        print("      T^-  %-22s codim %d ip %s  probe %s" % (nm, comps[nm]["codim"], comps[nm]["ip"], probe[nm]))

    # (3) self-dual normalisation
    kT = {}
    nonpal = 0
    for nm in names:
        centers = set()
        for s, ch in chars[nm].items():
            degs = sorted((int(a), b) for a, b in ch.items() if b)
            if not degs:
                continue
            lo, hi = degs[0][0], degs[-1][0]
            dd = dict(degs)
            if any(dd.get(lo + i, 0) != dd.get(hi - i, 0) for i in range(hi - lo + 1)):
                nonpal += 1
            centers.add(lo + hi)
        kT[nm] = centers.pop() if len(centers) == 1 else None
    nonuni = sum(1 for v in kT.values() if v is None)
    print("(3) characters palindromic: non-palindromic (state, type) pairs %d; types without a common centre %d"
          % (nonpal, nonuni))
    diffs = Counter()
    for nm in names:
        if kT[nm] is not None:
            diffs[("c_T", offs[nm], "2*centre", kT[nm])] += 1
    print("    (c_T, 2*centre of characters) distribution:", dict(diffs))
    tot = Counter((offs[nm], kT[nm]) for nm in names)
    rel = Counter()
    for (c, kk), m in tot.items():
        rel["c_T + centre = %s" % (c + kk / 2 if kk is not None else None)] += m
    print("    c_T + centre:", dict(rel))
    relpm = Counter()
    for nm in set(pos) | set(neg):
        relpm[(offs[nm], kT[nm])] += 1
    print("    on Irr T^+ u Irr T^-: (c_T, 2*centre) ->", dict(relpm))
    return dict(case=case, npos=len(pos), nneg=len(neg), inter=sorted(set(pos) & set(neg)), union=len(set(pos) | set(neg)),
                match_pos=got_pos == sch, match_neg=got_neg == schs, nonpal=nonpal, nonuni=nonuni)


if __name__ == "__main__":
    # sanity of the KL code: Gr(2,4) divisor IP = 1 + 2q + 2q^2 + q^3; G/B of A2: P_{e,w0} = 1; A3 P_{e, s2 s1 s3 s2} = 1 + q
    N, s = schubert_ip(("A", 3), 2)
    assert (1, (1, 2, 2, 1)) in s, s
    n, order, length, rmul, bru, P = kl_polys(("A", 3))
    nontriv = sorted(set(tuple(p) for p in P.values()))
    print("sanity: A3 KL polynomials occurring:", nontriv)
    n4, o4, l4, r4, b4, P4 = kl_polys(("D", 4))
    print("sanity: D4 |W| =", len(o4), "; KL polynomials occurring:", sorted(set(tuple(p) for p in P4.values())))
    res = [run(c) for c in sys.argv[1:] or ["A3_w2", "A4_w2", "D4_w1"]]
    print("=" * 100)
    for r in res:
        print(r)
