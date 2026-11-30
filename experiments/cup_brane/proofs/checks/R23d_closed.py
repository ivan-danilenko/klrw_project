"""
R23d (referee of 23, round 4, section 16.1) -- independent checks of the stored complex 23_data/closed_A3_w2.json.

    sage -python R23d_closed.py [FILE]

Own parser; all arithmetic is klrw's own (KLRWAlgebra over Q with the parameters as POLYNOMIAL variables of the base
ring).  A Laurent element is kept as a list of (Laurent exponent vector m, klrw element X_m with polynomial
coefficients); a product of two such elements is sum_{m,n} (m n) X_m X_n, and an identity sum_i (m_i) Y_i = 0 is checked
by multiplying with ONE monomial M that makes every M m_i a polynomial monomial and testing  sum_i (M m_i) Y_i == 0  in
klrw itself (no exponent bookkeeping of products in Python).  So the checks below are over Q[params^{+-1}] directly.

  1. idempotents: g*g = g over the Laurent ring; g lives at one state;
  2. d^2 = 0 over the Laurent ring (every pair of summands joined by a path of length 2);
  3. primitivity at parameters 1: dim (g A g)_0 = 1, and the dimension of (g A g)_m for m < 0;
  4. pairwise non-isomorphism of the 34 representative projectives A g_T (all graded shifts): for every ordered pair
     T != T' and every k, all products (g_T A g_T')_k * (g_T' A g_T)_{-k} vanish in (g_T A g_T)_0 = Q g_T (at parameters 1);
  5. term multiplicities (type, h) against 21_data/minres_A3_w2.json;
  6. the freedom in the scalars: lambda_a unknown (one per arrow), the phi-entries recovered from the file as
     coefficient / lambda; the d^2 = 0 equations at parameters 1 as polynomial equations in the lambda's: how many
     equations, how many are binomials (-> a multiplicative system), its rank, and whether d^2 = 0 alone fixes the class
     [lambda] modulo the trivial rescalings (rank 146 = 180 - 34).
"""
import os
import sys
import json
import time
from collections import defaultdict, Counter
from itertools import combinations_with_replacement

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from alg import Alg  # noqa: E402
from sage.all import QQ, ZZ, matrix  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


A = Alg(["A", 3], "W2 2 1 3 2 W2", base=QQ)
K, D = A.K, A.D
GN = [str(g) for g in D.gens()]
GEN = dict(zip(GN, D.gens()))
PN = [n for n in GN if not n.startswith("x_")]
DN = [n for n in GN if n.startswith("x_")]
PIDX = [GN.index(n) for n in PN]
DIDX = [GN.index(n) for n in DN]
NP = len(PN)


def st(text):
    return A.state(text.replace("V", ""))


def braid(right_state, word):
    return K.KLRWBraid._element_constructor_(st(right_state), tuple(word))


def lparse(terms):
    """-> dict {laurent exponent tuple: klrw element (polynomial coefficients, no parameters)}"""
    out = {}
    for t in terms:
        b = braid(t["right_state"], t["word"])
        mono = D.one()
        for n, e in t["dots"].items():
            mono *= GEN[n] ** int(e)
        m = tuple(int(t["laurent"].get(n, 0)) for n in PN)
        el = K.term(b, QQ(t["coeff"]) * mono)
        out[m] = out[m] + el if m in out else el
    return {m: x for m, x in out.items() if x != 0}


def pmono(e):
    """polynomial monomial in the parameters, e >= 0"""
    m = D.one()
    for n, k in zip(PN, e):
        assert k >= 0
        if k:
            m *= GEN[n] ** k
    return m


def lzero(pairs):
    """pairs: list of (Laurent exponent m, klrw element Y).  Is sum m Y = 0 over the Laurent ring?"""
    if not pairs:
        return True
    mn = [min(m[i] for m, _ in pairs) for i in range(NP)]
    tot = None
    for m, Y in pairs:
        c = pmono([m[i] - mn[i] for i in range(NP)])
        z = c * Y
        tot = z if tot is None else tot + z
    return tot == 0


def lmul(x, y):
    """Laurent product as a list of (exponent, element)"""
    out = []
    for m, X in x.items():
        for n, Y in y.items():
            z = X * Y
            if z != 0:
                out.append((tuple(a + b for a, b in zip(m, n)), z))
    return out


def at1(el):
    """klrw element (polynomial coefficients) at parameters 1 -> dict (braid, dot exps) -> Q"""
    out = defaultdict(lambda: QQ(0))
    for b, poly in el:
        for e, c in poly.dict().items():
            out[(b, tuple(e[i] for i in DIDX))] += c
    return {k: v for k, v in out.items() if v}


def lat1(x):
    out = defaultdict(lambda: QQ(0))
    for m, X in x.items():
        for k, v in at1(X).items():
            out[k] += v
    return {k: v for k, v in out.items() if v}


def bq(b):
    bd = K.braid_degree(b)
    return int(bd) if isinstance(bd, int) else int(bd.ordinary_grading())


def dmono(de):
    m = D.one()
    for n, e in zip(DN, de):
        if e:
            m *= GEN[n] ** e
    return m


_BR = {}


def braids(s, t):
    key = (str(s), str(t))
    if key not in _BR:
        _BR[key] = list(K.KLRWBraid.braids_by_states(s, t))
    return _BR[key]


def span_deg(s, t, m):
    """spanning set (basis) of (e_s A e_t)_m: braid * dot monomial (dots at the left), polynomial coefficients"""
    out = []
    for b in braids(s, t):
        d = bq(b)
        if m < d or (m - d) % 2:
            continue
        k = (m - d) // 2
        for combo in combinations_with_replacement(range(len(DN)), k):
            de = [0] * len(DN)
            for i in combo:
                de[i] += 1
            out.append(K.term(b, dmono(de)))
    return out


def rank_of(dicts):
    ks = sorted(set(k for z in dicts for k in z), key=str)
    if not ks:
        return 0
    return matrix(QQ, [[z.get(k, 0) for k in ks] for z in dicts]).rank()


def main():
    FILE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "23_data", "closed_A3_w2.json")
    d = json.load(open(FILE))
    S = {s["id"]: s for s in d["summands"]}
    ids = sorted(S)
    g = {a: lparse(S[a]["idempotent"]) for a in ids}
    sstate = {a: st(S[a]["state"]) for a in ids}
    h = {a: S[a]["h"] for a in ids}
    dd = defaultdict(dict)
    for c in d["differential"]:
        dd[c["src"]][c["tgt"]] = lparse(c["element"])
    log("file %s: %d summands, %d components" % (os.path.basename(FILE), len(ids), sum(len(v) for v in dd.values())))
    # ---------------------------------------------------------------- 1. idempotents
    types = d["types"]
    tg = {n: lparse(v["idempotent"]) for n, v in types.items()}
    tst = {n: st(v["state"]) for n, v in types.items()}
    bad = 0
    for n, x in tg.items():
        for m, X in x.items():
            for b, _ in X:
                if b.left_state() != tst[n] or b.right_state() != tst[n]:
                    bad += 1
        pairs = lmul(x, x) + [(m, -X) for m, X in x.items()]
        if not lzero(pairs):
            bad += 1
    log("1. the 34 type idempotents: single state, g*g = g over Q[params^{+-1}] (klrw arithmetic, one clearing monomial): "
        "failures %d" % bad)
    # summand idempotents equal the type idempotents
    bad2 = sum(1 for a in ids if S[a]["idempotent"] != types[S[a]["component"]]["idempotent"])
    log("   every summand of type T uses the idempotent of T: failures %d" % bad2)
    # ---------------------------------------------------------------- 2. d^2 = 0 over the Laurent ring
    nbad, nchk, nprod = 0, 0, 0
    for a in ids:
        acc = defaultdict(list)
        for b, x in dd[a].items():
            for c, y in dd.get(b, {}).items():
                pr = lmul(x, y)
                nprod += 1
                acc[c].extend(pr)
        for c, pairs in acc.items():
            nchk += 1
            if not lzero(pairs):
                nbad += 1
    log("2. d^2 = 0 over Q[params^{+-1}]: %d (source, target) pairs with a path of length 2, %d paths; non-zero at %d" % (
        nchk, nprod, nbad))
    # also: every component lies in g_a A g_b
    badc = 0
    for a in dd:
        for b, x in dd[a].items():
            p1 = lmul(g[a], x) + [(m, -X) for m, X in x.items()]
            p2 = lmul(x, g[b]) + [(m, -X) for m, X in x.items()]
            if not lzero(p1) or not lzero(p2):
                badc += 1
            if h[a] != h[b] + 1:
                badc += 1
    log("   components x: a -> b with g_a x = x = x g_b (Laurent) and h(b) = h(a) - 1: failures %d" % badc)
    # ---------------------------------------------------------------- 3. primitivity at parameters 1
    tl = sorted(types)
    g1 = {}
    for n in tl:
        g1[n] = tg[n]
    neg = Counter()
    dim0 = Counter()
    for n in tl:
        s = tst[n]
        mins = min(bq(b) for b in braids(s, s))
        for m in range(mins, 1):
            if m % 2:
                continue
            # sandwich g y g : compute via Laurent products, evaluate at 1
            els = []
            for y in span_deg(s, s, m):
                left = lmul(g1[n], {tuple([0] * NP): y})
                full = defaultdict(lambda: QQ(0))
                for (mm, Y) in left:
                    for (mm2, Z) in lmul({mm: Y}, g1[n]):
                        for k, v in at1(Z).items():
                            full[k] += v
                els.append({k: v for k, v in full.items() if v})
            r = rank_of(els)
            if m == 0:
                dim0[r] += 1
            elif r:
                neg[(n, m)] = r
    log("3. dim (g_T A g_T)_0 at parameters 1 over the 34 types: %s; types with (g_T A g_T)_m != 0 for some m < 0: %d %s" % (
        dict(dim0), len(set(n for n, m in neg)), dict(list(neg.items())[:6])))
    # ---------------------------------------------------------------- 4. pairwise non-isomorphism
    t4 = time.time()
    iso_pairs = []
    nprod4 = 0
    ranges = Counter()
    for n1 in tl:
        for n2 in tl:
            if n1 == n2:
                continue
            s1, s2 = tst[n1], tst[n2]
            lo = min(bq(b) for b in braids(s1, s2))
            hi = -min(bq(b) for b in braids(s2, s1))
            ranges[hi - lo] += 1
            found = False
            for k in range(lo, hi + 1):
                if (k - lo) % 2:
                    continue
                X = [lmul(g1[n1], {tuple([0] * NP): y}) for y in span_deg(s1, s2, k)]
                Y = [lmul(g1[n2], {tuple([0] * NP): y}) for y in span_deg(s2, s1, -k)]
                if not X or not Y:
                    continue
                # a = g1 y g2 (Laurent), b = g2 y' g1
                Xs = []
                for pairs in X:
                    acc = {}
                    for (m, Z) in pairs:
                        for (m2, Z2) in lmul({m: Z}, g1[n2]):
                            acc[m2] = acc[m2] + Z2 if m2 in acc else Z2
                    Xs.append(acc)
                Ys = []
                for pairs in Y:
                    acc = {}
                    for (m, Z) in pairs:
                        for (m2, Z2) in lmul({m: Z}, g1[n1]):
                            acc[m2] = acc[m2] + Z2 if m2 in acc else Z2
                    Ys.append(acc)
                for xa in Xs:
                    for yb in Ys:
                        nprod4 += 1
                        z = defaultdict(lambda: QQ(0))
                        for (m, Z) in lmul(xa, yb):
                            for kk, v in at1(Z).items():
                                z[kk] += v
                        if any(v for v in z.values()):
                            found = True
                            break
                    if found:
                        break
                if found:
                    iso_pairs.append((n1, n2, k))
                    break
    log("4. pairwise non-isomorphism of the 34 projectives A g_T (all shifts k; products (g A g')_k (g' A g)_{-k} at "
        "parameters 1): ordered pairs with a non-zero product: %d %s; %d products tested; widths of the k-ranges %s [%.0fs]" % (
            len(iso_pairs), iso_pairs[:6], nprod4, dict(sorted(ranges.items())), time.time() - t4))
    # ---------------------------------------------------------------- 5. term multiplicities against 21's minres
    M21 = json.load(open(os.path.join(HERE, "21_data", "minres_A3_w2.json")))
    c21 = Counter((s["type"], s["h"]) for s in M21["summands"])
    c23 = Counter((S[a]["type"], S[a]["h"]) for a in ids)
    t21 = {v["type21"]: n for n, v in types.items()}
    log("5. multiplicities (21-type, h): 21's minres %d summands, %d (type, h) classes; 23's complex %d summands, %d classes; "
        "equal: %s" % (sum(c21.values()), len(c21), sum(c23.values()), len(c23), c21 == c23))
    if c21 != c23:
        diff = {k: (c21.get(k, 0), c23.get(k, 0)) for k in set(c21) | set(c23) if c21.get(k, 0) != c23.get(k, 0)}
        log("   differences (type, h): (21, 23) %s" % dict(list(diff.items())[:20]))
    # ---------------------------------------------------------------- 6. freedom in the scalars
    lam = {k: QQ(v) for k, v in d["lam"].items()}
    arrows = d["arrows"]
    # arrow key "src->tgt" (representation direction); klrw_from = T0 (source summand type), klrw_to = T1
    aelem = {}
    for k, v in arrows.items():
        aelem[(v["klrw_from"], v["klrw_to"])] = (k, lparse(v["element"]), {n: int(e) for n, e in v["laurent_of_lambda"].items()})
    comp = {}
    for a in dd:
        for b, x in dd[a].items():
            ar = (S[a]["component"], S[b]["component"])
            key, al, mono = aelem[ar]
            # x = c * (Laurent monomial) * alpha : recover c at parameters 1
            xa, aa = lat1(x), lat1(al)
            kk = next(iter(aa))
            c = xa[kk] / aa[kk]
            assert all(xa.get(q, 0) == c * v for q, v in aa.items()) and set(xa) == set(aa), (a, b)
            comp[(a, b)] = (key, c / lam[key])
    # products alpha alpha' at parameters 1
    prodc = {}
    eqs = []
    for a in ids:
        acc = defaultdict(lambda: defaultdict(lambda: QQ(0)))   # c -> coordinate -> {monomial in lambda: coeff}
        for b in dd[a]:
            for c in dd.get(b, {}):
                k1, f1 = comp[(a, b)]
                k2, f2 = comp[(b, c)]
                ar1 = (S[a]["component"], S[b]["component"])
                ar2 = (S[b]["component"], S[c]["component"])
                if (ar1, ar2) not in prodc:
                    z = defaultdict(lambda: QQ(0))
                    for (m, Z) in lmul(aelem[ar1][1], aelem[ar2][1]):
                        for kk, v in at1(Z).items():
                            z[kk] += v
                    prodc[(ar1, ar2)] = {kk: v for kk, v in z.items() if v}
                mon = tuple(sorted((k1, k2)))
                for kk, v in prodc[(ar1, ar2)].items():
                    acc[c][(kk, mon)] += f1 * f2 * v
        for c, byk in acc.items():
            coords = defaultdict(dict)
            for (kk, mon), v in byk.items():
                if v:
                    coords[kk][mon] = coords[kk].get(mon, 0) + v
            for kk, poly in coords.items():
                poly = {m: v for m, v in poly.items() if v}
                if poly:
                    eqs.append(poly)
    nterm = Counter(len(p) for p in eqs)
    keys = sorted(lam)
    kid = {k: i for i, k in enumerate(keys)}
    rows, consistent = [], 0
    for p in eqs:
        if len(p) == 2:
            (m1, c1), (m2, c2) = p.items()
            v = [0] * len(keys)
            for k in m1:
                v[kid[k]] += 1
            for k in m2:
                v[kid[k]] -= 1
            rows.append(v)
            val1 = c1
            for k in m1:
                val1 *= lam[k]
            val2 = c2
            for k in m2:
                val2 *= lam[k]
            consistent += 1 if val1 + val2 == 0 else 0
    E = matrix(ZZ, rows)
    rk = E.rank()
    el = [x for x in E.elementary_divisors() if x]
    allsat = 0
    for p in eqs:
        val = 0
        for m, c in p.items():
            t = c
            for k in m:
                t *= lam[k]
            val += t
        allsat += 1 if val == 0 else 0
    log("6. d^2 = 0 as equations in the 180 unknown arrow scalars (phi-entries recovered from the file): %d non-trivial "
        "scalar equations, by number of monomials %s; satisfied by the stored lambda: %d" % (len(eqs), dict(sorted(nterm.items())), allsat))
    log("   binomial equations -> multiplicative system: %d equations, rank %d on %d arrows (trivial rescalings: 34), "
        "elementary divisors %s; stored lambda satisfies %d" % (len(rows), rk, len(keys), dict(Counter(el)), consistent))
    log("   => d^2 = 0 alone fixes [lambda] modulo the trivial rescalings (up to the finite group given by the elementary "
        "divisors): %s" % (rk == len(keys) - 34))
    log("done [%.0fs]" % (time.time() - T0))


if __name__ == "__main__":
    main()
