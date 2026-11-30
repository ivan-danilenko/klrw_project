"""
23, round 4 -- COPY of R21b_minres.py (the referee's independent checks of 21_data/minres_A3_w2.json: idempotents,
components, d^2 = 0 over the Laurent ring, homogeneity, ring, minimality) with one change only: the complex is read from
the file given on the command line (same format).  Original docstring:
R21b (referee of 21 section 7.3) -- independent checks of the stored minimal complex 21_data/minres_A3_w2.json.

    sage -python R21b_minres.py [--neg]

Uses only alg.py's algebra (klrw, base QQ, parameters as polynomial variables) and klrw's own multiplication; none of
21_top / 21_minres is imported.  An element is stored as a Laurent object: {(braid, dot exponents): {parameter
exponents (may be negative): rational}}; products are klrw products of the parameter-free basis terms, the parameter
monomials of the result are added to the Laurent exponents.  So every identity below is checked over the Laurent ring
Q[params^{+-1}] directly, and (by summing coefficients) at parameters 1.

Checks
  A. summands: every idempotent g is a single-state element, g*g = g (Laurent);
  B. components x: a -> b lie in e_{s_a} A e_{s_b}, g_a x = x = x g_b (Laurent);
  C. d^2 = 0 over the Laurent ring and at parameters 1;
  D. homogeneity for the full multigrading: every term of a component has the same degree, the degrees come from a
     potential Delta on the summands, every component has q-degree 1, Delta_q = h; idempotents of degree 0;
     the parameter degrees are linearly independent (so the Laurent monomial of a term is forced);
  E. what ring: Laurent exponents that occur (negative ones mean: not defined over Q[params]); dots that occur;
     can a rescaling of the summands by Laurent monomials make all components polynomial (difference constraints)?
  F. minimality at parameters 1: dim (g_a A g_a)_0 = 1 for every summand (so A g_a is indecomposable with local End_0),
     and for every component x : a -> b (q-degree 1), x*y*g_a = 0 for all y in a basis of (e_{s_b} A e_{s_a})_{-1}
     (so x is not an isomorphism; with End_0 = kappa this is equivalent).
  --neg: negative control (one component doubled: C must fail).
"""
import os
import sys
import json
import time
from collections import defaultdict, Counter, deque

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from alg import Alg  # noqa: E402
from sage.all import QQ, matrix  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


A = Alg(["A", 3], "W2 2 1 3 2 W2", base=QQ)
K, Dr = A.K, A.D
NAMES = [str(g) for g in Dr.gens()]
PIDX = [i for i, n in enumerate(NAMES) if not n.startswith("x_")]
DIDX = [i for i, n in enumerate(NAMES) if n.startswith("x_")]
PN = [NAMES[i] for i in PIDX]
DN = [NAMES[i] for i in DIDX]
GEN = dict(zip(NAMES, Dr.gens()))


def state(text):
    return A.state(text.replace("V", ""))


def dmono(dexp):
    m = Dr.one()
    for n, e in zip(DN, dexp):
        if e:
            m *= GEN[n] ** e
    return m


# ------------------------------------------------------------------ Laurent objects
def parse(terms):
    out = defaultdict(lambda: defaultdict(lambda: QQ(0)))
    for t in terms:
        b = K.KLRWBraid._element_constructor_(state(t["right_state"]), tuple(t["word"]))
        dexp = tuple(int(t["dots"].get(n, 0)) for n in DN)
        pexp = tuple(int(t["laurent"].get(n, 0)) for n in PN)
        out[(b, dexp)][pexp] += QQ(t["coeff"])
    return clean(out)


def clean(x):
    return {k: {p: c for p, c in v.items() if c} for k, v in x.items() if any(c for c in v.values())}


_PC = {}


def bprod(k1, k2):
    key = (k1, k2)
    if key not in _PC:
        (b1, d1), (b2, d2) = k1, k2
        if b1.right_state() != b2.left_state():
            _PC[key] = []
        else:
            z = K.term(b1, dmono(d1)) * K.term(b2, dmono(d2))
            res = []
            for b, poly in z:
                for exp, c in poly.dict().items():
                    res.append(((b, tuple(exp[i] for i in DIDX)), tuple(exp[i] for i in PIDX), QQ(c)))
            _PC[key] = res
    return _PC[key]


def mul(x, y):
    out = defaultdict(lambda: defaultdict(lambda: QQ(0)))
    for k1, P1 in x.items():
        for k2, P2 in y.items():
            for k, pe, c in bprod(k1, k2):
                for p1, c1 in P1.items():
                    for p2, c2 in P2.items():
                        pp = tuple(a + b + d for a, b, d in zip(pe, p1, p2))
                        out[k][pp] += c * c1 * c2
    return clean(out)


def add(x, y, s=1):
    out = defaultdict(lambda: defaultdict(lambda: QQ(0)))
    for z, f in ((x, 1), (y, s)):
        for k, P in z.items():
            for p, c in P.items():
                out[k][p] += f * c
    return clean(out)


def at_one(x):
    out = defaultdict(lambda: QQ(0))
    for k, P in x.items():
        for p, c in P.items():
            out[k] += c
    return {k: c for k, c in out.items() if c}


def main(neg=False):
    d = json.load(open(FILE))
    S = {s["id"]: s for s in d["summands"]}
    ids = sorted(S)
    st = {a: state(S[a]["state"]) for a in ids}
    h = {a: S[a]["h"] for a in ids}
    g = {a: parse(S[a]["idempotent"]) for a in ids}
    dd = defaultdict(dict)
    nterms = 0
    for c in d["differential"]:
        dd[c["src"]][c["tgt"]] = parse(c["element"])
        nterms += len(c["element"])
    ncomp = sum(len(r) for r in dd.values())
    log("loaded: %d summands (by h %s), %d components, %d basis terms, %d distinct states" % (
        len(ids), dict(sorted(Counter(h.values()).items())), ncomp, nterms, len(set(S[a]["state"] for a in ids))))
    if neg:
        a0 = sorted(dd)[3]
        b0 = sorted(dd[a0])[0]
        dd[a0][b0] = add(dd[a0][b0], dd[a0][b0])
        log("NEGATIVE CONTROL: component %d -> %d doubled" % (a0, b0))
    # A. idempotents
    badA = 0
    for a in ids:
        for (b, de) in g[a]:
            if b.left_state() != st[a] or b.right_state() != st[a]:
                badA += 1
        if mul(g[a], g[a]) != g[a]:
            badA += 1
    log("A. idempotents g_a: single state and g*g = g over the Laurent ring: %s (failures %d)" % (badA == 0, badA))
    kinds = Counter("e_s" if (len(g[a]) == 1 and not list(g[a])[0][0].word()) else
                    ("one term (a crossing word)" if len(g[a]) == 1 else "two terms") for a in ids)
    log("   idempotents: %s" % dict(kinds))
    # B. components in g_a A g_b
    badB = 0
    for a in dd:
        for b, x in dd[a].items():
            if h[a] != h[b] + 1:
                badB += 1
            for (br, de) in x:
                if br.left_state() != st[a] or br.right_state() != st[b]:
                    badB += 1
            if mul(g[a], x) != x or mul(x, g[b]) != x:
                badB += 1
    log("B. components x: a -> b lower h by 1, lie in e_{s_a} A e_{s_b}, g_a x = x = x g_b (Laurent): %s (failures %d)" % (
        badB == 0, badB))
    # C. d^2 = 0
    bad_l, bad_1, npaths = 0, 0, 0
    for a in ids:
        acc = {}
        for b, x in dd[a].items():
            for c, y in dd.get(b, {}).items():
                npaths += 1
                acc[c] = add(acc.get(c, {}), mul(x, y))
        for c, z in acc.items():
            if z:
                bad_l += 1
            if at_one(z):
                bad_1 += 1
    log("C. d^2 = 0: over the Laurent ring %s (non-zero at %d places), at parameters 1 %s (%d places); %d paths of length 2" % (
        bad_l == 0, bad_l, bad_1 == 0, bad_1, npaths))
    if neg:
        return
    # D. homogeneity
    e0 = K.idempotent(st[ids[0]])
    (bid, _), = list(e0)
    deg0 = e0.degree()
    pdeg = [K.term(bid, GEN[n]).degree() - deg0 for n in PN]
    keys = sorted(set(k for v in pdeg for k in v.monomial_coefficients()), key=str)
    PM = matrix(QQ, [[v.monomial_coefficients().get(k, 0) for v in pdeg] for k in keys])
    log("D. parameter degrees: %d parameters, rank %d in a grading group of rank %d" % (len(PN), PM.rank(), len(keys)))

    def tdeg(k, pexp):
        (b, de) = k
        dg = K.term(b, dmono(de)).degree()
        for e, v in zip(pexp, pdeg):
            if e:
                dg = dg + e * v
        return dg
    badD, qdeg = 0, Counter()
    cdeg = {}
    for a in dd:
        for b, x in dd[a].items():
            degs = set(tdeg(k, p) for k, P in x.items() for p in P)
            if len(degs) != 1:
                badD += 1
            dg = list(degs)[0]
            cdeg[(a, b)] = dg
            qdeg[int(dg.ordinary_grading())] += 1
    gbad = sum(1 for a in ids for k, P in g[a].items() for p in P if tdeg(k, p) != deg0)
    # potential
    adj = defaultdict(list)
    for (a, b), dg in cdeg.items():
        adj[a].append((b, dg, 1))
        adj[b].append((a, dg, -1))
    pot = {}
    incons = 0
    for root in ids:
        if root in pot:
            continue
        pot[root] = deg0
        q = deque([root])
        while q:
            a = q.popleft()
            for b, dg, sgn in adj[a]:
                want = pot[a] - dg if sgn > 0 else pot[a] + dg
                if b not in pot:
                    pot[b] = want
                    q.append(b)
                elif pot[b] != want:
                    incons += 1
    lin = Counter(int(pot[a].ordinary_grading()) - h[a] for a in ids)
    log("   components homogeneous for the full multigrading: %s (inhomogeneous %d); idempotent terms not of degree 0: %d" % (
        badD == 0, badD, gbad))
    log("   q-degrees of the components: %s; potential inconsistencies: %d; Delta_q - h (should be constant): %s" % (
        dict(qdeg), incons, dict(lin)))
    # E. which ring
    mins = {n: 0 for n in PN}
    maxs = {n: 0 for n in PN}
    negterms = 0
    dotterms = 0
    for a in dd:
        for b, x in dd[a].items():
            for (br, de), P in x.items():
                if any(de):
                    dotterms += 1
                for p in P:
                    if any(e < 0 for e in p):
                        negterms += 1
                    for n, e in zip(PN, p):
                        mins[n] = min(mins[n], e)
                        maxs[n] = max(maxs[n], e)
    gneg = sum(1 for a in ids for k, P in g[a].items() for p in P if any(e < 0 for e in p))
    log("E. Laurent exponents in the components: min %s, max %s" % (
        {n: v for n, v in mins.items() if v}, {n: v for n, v in maxs.items() if v}))
    log("   component terms with a negative exponent: %d; idempotent terms with a negative exponent: %d; terms with dots: %d" % (
        negterms, gneg, dotterms))
    # difference constraints: m_a - m_b + e >= 0 for every term exponent e of x_ab, per parameter -> Bellman-Ford
    feasible = {}
    for j, n in enumerate(PN):
        # constraint m_b - m_a <= e  (edge a -> b weight e);  feasible iff no negative cycle
        edges = []
        for a in dd:
            for b, x in dd[a].items():
                e = min(p[j] for P in x.values() for p in P)
                edges.append((a, b, e))
        dist = {a: 0 for a in ids}
        ok = True
        for it in range(len(ids) + 1):
            changed = False
            for a, b, e in edges:
                if dist[a] + e < dist[b]:
                    dist[b] = dist[a] + e
                    changed = True
            if not changed:
                break
        else:
            ok = False
        feasible[n] = ok
    log("   rescaling the summands by Laurent monomials can make every component polynomial in each parameter: %s" % feasible)
    # F. minimality at parameters 1
    def basis(s, t, m):
        out = []
        for b in K.KLRWBraid.braids_by_states(s, t):
            bd = K.braid_degree(b)
            bq = int(bd) if isinstance(bd, int) else int(bd.ordinary_grading())
            if m < bq or (m - bq) % 2:
                continue
            k = (m - bq) // 2
            from itertools import combinations_with_replacement
            for combo in combinations_with_replacement(range(len(DN)), k):
                de = [0] * len(DN)
                for i in combo:
                    de[i] += 1
                out.append({(b, tuple(de)): {tuple([0] * len(PN)): QQ(1)}})
        return out

    def rank1(elems):
        ks = sorted(set(k for z in elems for k in z), key=str)
        if not ks:
            return 0
        return matrix(QQ, [[z.get(k, 0) for k in ks] for z in elems]).rank()
    cdim = Counter()
    for a in ids:
        B0 = basis(st[a], st[a], 0)
        cdim[rank1([at_one(mul(mul(g[a], y), g[a])) for y in B0])] += 1
    log("F. dim (g_a A g_a)_0 at parameters 1 over all summands: %s" % dict(cdim))
    iso, nb, zero_space = 0, 0, 0
    for a in dd:
        for b, x in dd[a].items():
            Y = basis(st[b], st[a], -1)
            nb += len(Y)
            if not Y:
                zero_space += 1
            for y in Y:
                if at_one(mul(mul(x, y), g[a])):
                    iso += 1
                    break
    log("   components x with x*y*g_a != 0 for some y of degree -1 (i.e. isomorphisms): %d of %d "
        "(%d components with (e_b A e_a)_{-1} = 0; %d test elements)" % (iso, ncomp, zero_space, nb))
    def bq(b):
        bd = K.braid_degree(b)
        return int(bd) if isinstance(bd, int) else int(bd.ordinary_grading())
    mind = Counter()
    for a in dd:
        for b in dd[a]:
            mind[min(bq(br) for br in K.KLRWBraid.braids_by_states(st[b], st[a]))] += 1
    log("   minimal q-degree of a braid s_b -> s_a over the component pairs (a -> b): %s" % dict(sorted(mind.items())))
    s1, s2 = state("W2 2 2 1 3 W2"), state("W2 2 1 2 3 W2")
    log("   sanity of the basis routine: dim (e A e)_{-1} from W2 2 2 1 3 W2 to W2 2 1 2 3 W2 = %d; "
        "dim (e A e)_{-2} at W2 2 2 1 3 W2 = %d; dim (e A e)_0 there = %d" % (
            len(basis(s1, s2, -1)), len(basis(s1, s1, -2)), len(basis(s1, s1, 0))))
    log("   klrw basis-product cache: %d entries" % len(_PC))


if __name__ == "__main__":
    FILE = sys.argv[1]
    main(neg="--neg" in sys.argv)
