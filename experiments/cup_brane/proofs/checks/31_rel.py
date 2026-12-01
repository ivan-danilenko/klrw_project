"""
31 -- Stage 1: the quadratic relations R = ker(B_1 (x) B_1 -> B_2) of the basic algebra B, described concretely, from the
products of all 2-paths over the Laurent ring (part files of 26_koszul4.py / 31_prod.py; no new klrw product).

For every pair (T, V) of types joined by 2-paths T -> U -> V (arrows alpha_{TU} = g_T psi_w g_U, 26 section 4):
  * off-diagonal pairs T != V: number of paths k, of zero paths z, rank r (= dim B_2(T,V)), the parallel classes of the
    non-zero products (proportional vectors in g_T A g_V); R is spanned by MONOMIAL (zero path) and BINOMIAL (two proportional
    paths) relations iff #classes = r; otherwise the circuits among class representatives (minimal linear dependencies) are
    listed by size (a circuit of size >= 3 is a genuinely longer relation).  Coefficients: the ratios sigma inside a class
    (parameters 1) and the coefficients of the longer circuits; over the Laurent ring: every ratio is (rational) x (Laurent
    monomial) (checked).
  * diagonal pairs T = V (2-cycles T -> U -> T): rank of the 2-cycles against n = rank g and against Lambda_2 g_T, where
    Lambda_2 = span of z_c = (sum of the dots of colour c) (central, degree 2): is B_2(T,T) = Lambda_2 g_T, and the weight
    vector w_{TU} in Q^n with alpha_{TU} alpha_{UT} = sum_c w_c z_c g_T (parameters 1; Laurent: monomial check), and
    w_{TU} = w_{UT} (from the two ends).
Output: 31_data/rel_CASE.json (statistics, all binomial ratios, all longer circuits, all weight vectors), log on stdout.

    sage -python 31_rel.py CASE
"""
import os
import sys
import json
import glob
import time
import pickle
import importlib
from itertools import combinations
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sage.all import QQ, matrix  # noqa: E402

SCRATCH = "/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad"
PARTS = {"A3_w2": ("31_parts", 1), "A4_w2": ("31_parts", 1), "D4_w1": ("koszul4_parts", 2), "D5_w1": ("31_parts", 2),
         "A5_w2": ("31_parts", 2), "A5_w3": ("koszul4_parts", 3), "D5_w5": ("koszul4_parts", 6)}
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def load_parts(case):
    d, M = PARTS[case]
    files = [os.path.join(SCRATCH, d, "%s_part_%d_of_%d.pkl" % (case, k, M)) for k in range(M)]
    P0 = pickle.load(open(files[0], "rb"))
    prods = dict(P0.pop("products"))
    for f in files[1:]:
        P = pickle.load(open(f, "rb"))
        assert set(tuple(x) for x in P["arrows"]) == set(tuple(x) for x in P0["arrows"])
        prods.update(P["products"])
    return P0, prods


def lvec(terms):
    """Laurent vector {key: {pexp: QQ}} from a stored product"""
    out = defaultdict(lambda: defaultdict(lambda: QQ(0)))
    for (kk, pe, cc) in terms:
        out[(tuple(int(x) for x in kk[0]), tuple(int(x) for x in kk[1]))][tuple(int(x) for x in pe)] += QQ(cc)
    return {k: {p: c for p, c in v.items() if c} for k, v in out.items() if any(c for c in v.values())}


def at1(v):
    out = {}
    for k, P in v.items():
        c = sum(P.values(), QQ(0))
        if c:
            out[k] = c
    return out


def canon(v1):
    """normalised representative of the line of a non-zero vector (first key in a fixed order has coefficient 1)"""
    ks = sorted(v1)
    c0 = v1[ks[0]]
    return tuple((k, v1[k] / c0) for k in ks), c0


def rank_of(vecs):
    keys = sorted(set(k for v in vecs for k in v))
    if not keys or not vecs:
        return 0
    ki = {k: i for i, k in enumerate(keys)}
    M = matrix(QQ, len(vecs), len(keys), {(r, ki[k]): c for r, v in enumerate(vecs) for k, c in v.items()}, sparse=True)
    return M.rank()


def kernel_of(vecs):
    keys = sorted(set(k for v in vecs for k in v))
    ki = {k: i for i, k in enumerate(keys)}
    M = matrix(QQ, len(vecs), len(keys), {(r, ki[k]): c for r, v in enumerate(vecs) for k, c in v.items()}, sparse=True)
    return M.left_kernel().basis()


def monomial_ratio(va, vb):
    """if va = c * m * vb over the Laurent ring (c rational, m a Laurent monomial): (c, m); else None"""
    if set(va) != set(vb):
        return None
    ratio = None
    for k in va:
        A, B = va[k], vb[k]
        if len(A) != 1 or len(B) != 1:
            # general check: A * b0 == B * c m for the monomial read off one term
            return None
        (pa, ca), = A.items()
        (pb, cb), = B.items()
        r = (ca / cb, tuple(x - y for x, y in zip(pa, pb)))
        if ratio is None:
            ratio = r
        elif ratio != r:
            return None
    return ratio


def circuits(reps, maxsize):
    """minimal dependent subsets (size 3..maxsize) of a list of pairwise non-parallel non-zero vectors"""
    out = []
    n = len(reps)
    for m in range(3, maxsize + 1):
        for S in combinations(range(n), m):
            if any(set(c) <= set(S) for c in out):
                continue
            vs = [reps[i] for i in S]
            if rank_of(vs) == m - 1 and all(rank_of([reps[i] for i in S if i != j]) == m - 1 for j in S):
                out.append(S)
    return out


def main():
    case = sys.argv[1]
    W = importlib.import_module("26_whole")
    C = W.Case(case)
    terms = json.load(open(os.path.join(HERE, "26_data", "terms_%s.json" % case)))
    types = terms["types"]
    nT = len(types)
    nW = sum(1 for t in types if t["member"])
    cover = terms["cover_type"]
    P0, prods = load_parts(case)
    arrows = sorted(tuple(x) for x in P0["arrows"])
    states = P0["states"]
    PN = P0["PN"]
    log("%s: %d types (%d whole, %d complements), %d arrows, %d products of 2-paths; parameters %s" % (
        case, nT, nW, nT - nW, len(arrows), len(prods), PN))
    # dot variable names (klrw), for the central elements z_c
    L = importlib.import_module("23_laur")
    L.init([C.t, C.n], states[cover].replace("V", ""))
    DN = list(L.DN)
    assert list(L.PN) == list(PN)
    dcol = [int(nm.split("_")[1]) for nm in DN]
    colours = sorted(set(dcol))
    n = len(colours)
    log("dot variables %s; colours %s" % (DN, colours))
    # ------------------------------------------------------------------ products as vectors
    V = {}
    V1 = {}
    for key, t in prods.items():
        v = lvec(t)
        V[key] = v
        V1[key] = at1(v)
    del prods
    pairs2 = defaultdict(list)
    for (T1, T2, T3) in V:
        pairs2[(T1, T3)].append(T2)
    log("pairs joined by 2-paths: %d (%d off-diagonal, %d diagonal)" % (
        len(pairs2), sum(1 for (a, b) in pairs2 if a != b), sum(1 for (a, b) in pairs2 if a == b)))
    # ------------------------------------------------------------------ off-diagonal pairs
    stat = Counter()
    shape = Counter()
    binom = []          # (T1, T3, U_a, U_b, sigma at 1, monomial ratio or None)
    longer = []         # (T1, T3, [U...], coefficients)
    zero_paths = []
    lau_bad = 0
    nrel = 0
    sumB2 = 0
    for (T1, T3), mids in sorted(pairs2.items()):
        if T1 == T3:
            continue
        k = len(mids)
        vs = [V1[(T1, U, T3)] for U in mids]
        z = [U for U, v in zip(mids, vs) if not v]
        nz = [(U, v) for U, v in zip(mids, vs) if v]
        cls = defaultdict(list)
        for U, v in nz:
            cn, c0 = canon(v)
            cls[cn].append((U, v, c0))
        reps = [vals[0][1] for vals in cls.values()]
        r = rank_of(reps) if reps else 0
        nrel += k - r
        sumB2 += r
        for U in z:
            zero_paths.append((T1, U, T3))
        for vals in cls.values():
            Ua, va, ca = vals[0]
            for (Ub, vb, cb) in vals[1:]:
                sig = cb / ca                       # p_b = sig * p_a at parameters 1
                mr = monomial_ratio(V[(T1, Ub, T3)], V[(T1, Ua, T3)])
                if mr is None or mr[0] != sig:
                    lau_bad += 1
                binom.append((T1, T3, Ua, Ub, str(sig), list(mr[1]) if mr else None))
        ncl = len(cls)
        kind = "binomial-spanned" if ncl == r else "longer"
        stat[kind] += 1
        shape[(k, len(z), ncl, r)] += 1
        if ncl > r:
            reps_U = [vals[0][0] for vals in cls.values()]
            cs = circuits(reps, min(len(reps), r + 1)) if len(reps) <= 12 else None
            ker = kernel_of(reps)
            longer.append(dict(T1=T1, T3=T3, mids=reps_U, rank=r, nclasses=ncl, circuits=[[reps_U[i] for i in c] for c in cs] if cs is not None else None,
                               kernel=[[str(x) for x in kv] for kv in ker]))
    log("off-diagonal pairs: %s; relations %d (zero paths %d, binomial %d, other %d); sum of ranks %d; Laurent ratio "
        "not (rational x monomial): %d" % (dict(stat), nrel, len(zero_paths), len(binom),
                                            nrel - len(zero_paths) - len(binom), sumB2, lau_bad))
    log("shapes (k paths, zero, classes, rank): %s" % sorted(shape.items()))
    sigc = Counter(s for (_, _, _, _, s, _) in binom)
    log("binomial ratios sigma (p_b = sigma p_a, parameters 1): %s" % sigc.most_common(12))
    if longer:
        csz = Counter(len(c) for x in longer for c in (x["circuits"] or []))
        log("pairs with longer relations: %d; circuit sizes %s" % (len(longer), dict(csz)))
    # ------------------------------------------------------------------ diagonal pairs and the central elements
    gterms = []
    for T in range(nT):
        gv = defaultdict(lambda: defaultdict(lambda: QQ(0)))
        for t in P0["g_json"][T]:
            de = tuple(int(t["dots"].get(nm, 0)) for nm in DN)
            pe = tuple(int(t["laurent"].get(nm, 0)) for nm in PN)
            gv[(tuple(t["word"]), de)][pe] += QQ(t["coeff"])
        gterms.append({k: dict(v) for k, v in gv.items()})

    def zg(T, c):
        """z_c g_T (z_c = sum of the dots of colour c; central; left multiplication = polynomial multiplication)"""
        out = defaultdict(lambda: defaultdict(lambda: QQ(0)))
        for (w, de), P in gterms[T].items():
            for i, col in enumerate(dcol):
                if col != c:
                    continue
                de2 = tuple(x + (1 if j == i else 0) for j, x in enumerate(de))
                for pe, cc in P.items():
                    out[(w, de2)][pe] += cc
        return {k: dict(v) for k, v in out.items()}
    def dotsym(T):
        """for a WHOLE type: f g_T for the degree-2 polynomials f symmetric in each run of s_T (one per run / single
        letter: the sum of its dots); they commute with the divided-power idempotent g_T, so f g_T = g_T f g_T"""
        toks = states[T].split()
        cnt = Counter()
        pos_var = []
        for tk in toks:
            if tk.startswith("W"):
                pos_var.append(None)
                continue
            c = int(tk[1:])
            cnt[c] += 1
            pos_var.append(DN.index("x_%d_%d" % (c, cnt[c])))
        blocks, i = [], 0
        while i < len(toks):
            if pos_var[i] is None:
                i += 1
                continue
            j = i
            while j + 1 < len(toks) and toks[j + 1] == toks[i]:
                j += 1
            blocks.append([pos_var[p] for p in range(i, j + 1)])
            i = j + 1
        outs = []
        for bl in blocks:
            out = defaultdict(lambda: QQ(0))
            for (w, de), P in gterms[T].items():
                for vi in bl:
                    de2 = tuple(x + (1 if j == vi else 0) for j, x in enumerate(de))
                    out[(w, de2)] += sum(P.values(), QQ(0))
            outs.append({k: c for k, c in out.items() if c})
        return outs
    dstat = Counter()
    dstat2 = Counter()
    dshape = Counter()
    dcoef = Counter()
    weights = {}
    wbad = 0
    for (T1, T3), mids in sorted(pairs2.items()):
        if T1 != T3:
            continue
        T = T1
        Z = [at1(zg(T, c)) for c in colours]
        rz = rank_of(Z)
        cyc = [V1[(T, U, T)] for U in mids]
        rc = rank_of(cyc)
        rboth = rank_of(Z + cyc)
        nrel += len(mids) - rc
        sumB2 += rc
        dstat["B2(T,T) = Lambda_2 g_T" if (rc == rz == rboth == n) else "other (deg %d, rank %d, rank Z %d, joint %d)" % (len(mids), rc, rz, rboth)] += 1
        zc = sum(1 for v in cyc if not v)
        cls = set(canon(v)[0] for v in cyc if v)
        dshape[(len(mids), zc, len(cls), rc)] += 1
        if len(mids) > rc:
            for kv in kernel_of(cyc):
                for x in kv:
                    if x:
                        dcoef[str(abs(x))] += 1
        if T < nW:
            D = dotsym(T)
            rd = rank_of(D)
            rj = rank_of(D + cyc)
            dstat2["dots %s 2-cycles (dim dots %s dim B2)" % ("=" if rd == rj == rc else ("contain" if rj == rd else ("in" if rj == rc else "neither")),
                                                             "=" if rd == rc else ("<" if rd < rc else ">"))] += 1
        if rboth == rz:
            # w_{TU}: cyc_U = sum_c w_c Z_c
            keys = sorted(set(k for v in Z for k in v))
            ki = {kk: i for i, kk in enumerate(keys)}
            MZ = matrix(QQ, len(Z), len(keys), {(r, ki[kk]): c for r, v in enumerate(Z) for kk, c in v.items()})
            for U, v in zip(mids, cyc):
                rhs = matrix(QQ, 1, len(keys), {(0, ki[kk]): c for kk, c in v.items()})
                w = MZ.solve_left(rhs)
                weights[(T, U)] = [w[0, i] for i in range(len(Z))]
    for (T, U), w in weights.items():
        if (U, T) in weights and weights[(U, T)] != w:
            wbad += 1
    log("diagonal pairs: %s; weight vectors %d; w_{TU} != w_{UT}: %d" % (dict(dstat), len(weights), wbad))
    log("diagonal shapes (2-cycles, zero, classes, rank): %s" % sorted(dshape.items()))
    log("diagonal relations: |coefficients| in the echelon kernel basis: %s" % dict(dcoef))
    log("whole types: 2-cycles against the run-symmetric dots: %s" % dict(dstat2))
    ccoef = Counter(str(abs(QQ(x))) for xl in longer for kv in xl["kernel"] for x in kv if QQ(x))
    log("off-diagonal longer relations: |coefficients| in the echelon kernel basis: %s" % dict(ccoef))
    log("TOTAL relations %d, sum dim B_2 %d (2-paths %d)" % (nrel, sumB2, len(V)))
    wl = Counter()
    for (T, U), w in weights.items():
        nzs = tuple(i for i, x in enumerate(w) if x)
        wl[(len(nzs), tuple(sorted(set(str(x) for x in w if x))))] += 1
    log("weight vectors by (support size, values): %s" % wl.most_common(20))
    out = dict(case=case, ntypes=nT, nwhole=nW, cover=cover, colours=colours, narrows=len(arrows), npaths=len(V),
               nrel=nrel, sumB2=sumB2, offdiag_kinds=dict(stat),
               shapes=[[list(k), v] for k, v in sorted(shape.items())],
               zero_paths=zero_paths, binomials=binom, longer=longer, diag=dict((str(k), v) for k, v in dstat.items()),
               weights=[[T, U, [str(x) for x in w]] for (T, U), w in sorted(weights.items())], laurent_bad=lau_bad,
               w_asym=wbad)
    json.dump(out, open(os.path.join(HERE, "31_data", "rel_%s.json" % case), "w"))
    log("written 31_data/rel_%s.json" % case)


if __name__ == "__main__":
    main()
