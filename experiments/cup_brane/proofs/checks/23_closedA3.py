"""
23, round 4 (task 1) -- the minimal resolution of the cup of sl_4 omega_2 as an explicit complex over the KLRW algebra A,
built from the geometry of Gr(2,4):

    P_h = (+)_T  A g_T  (x)  IH^{h - codim K_T}(K_T)^*,      d = sum_alpha  alpha  (x)  lambda_alpha  phi_alpha^dual,

with g_T an explicit primitive idempotent in a state s_T (taken from 21_data/minres_A3_w2.json, Laurent coefficients),
alpha_{T T'} a canonical KLRW element spanning (g_T A g_T')_1 (the sandwich g_T b g_T' of the first klrw basis braid b
of q-degree 1, fewest crossings, no dots, for which the sandwich is non-zero), phi_alpha the geometric map of
23_quivrep.py (restriction / Gysin / mu-maps, exact over Q) and lambda_alpha in Q^* one scalar per arrow, solved for.

    sage -python 23_closedA3.py [--out 23_data/closed_A3_w2.json] [--gauge tree|smith]

Steps (everything exact over Q at parameters 1, Laurent monomials restored by homogeneity at the end):
 1. 21_top.run(brane, p = 0) for the envelope sets of the types (= fixed sets, matched to the 34 components of
    23_quivrep.build_geometry); check that the minres types are 21_top's types (idempotent of the representative state).
 2. Representatives (state, idempotent) per type from minres_A3_w2.json; arrows alpha by sandwiching; dim checks.
 3. Products alpha alpha' in (g A g)_2 (klrw, Laurent, then parameters 1), quadratic relations R = ker(mult).
 4. Koszul spaces N_{T,h} = e_T K_h e_cover over Q (recursion of 21_dual.koszul_rec, condition "product of the first
    two letters = 0"), dims compared with the Ext polynomials.
 5. Representation N^* vs the geometric representation (23_quivrep.path_basis_compare); the multiplicative system
    c^K = c^G lambda_a lambda_p / lambda_q solved by Smith normal form over Z (rational solution iff the elementary
    divisors needed are 1); gauge fixed (see --gauge), lambda printed.
 6. The complex: summands (T, h, i) = A g_T (x) e_i^*, components lambda_{T1->T0} R^G_{T1->T0}[i, j] alpha_{T0 T1};
    d^2 = 0 checked over the Laurent ring after the Laurent monomials are restored by a potential; written in the
    format of minres_A3_w2.json, so that 23_exactfile.py (= R21b_exact.py with a file argument) checks exactness.
 Negative control: one lambda multiplied by 3 -> d^2 != 0 (reported).
"""
import os
import sys
import json
import time
import ast
import itertools
import importlib
from collections import defaultdict, Counter
from itertools import combinations_with_replacement

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
M = importlib.import_module("R21b_minres")        # Laurent objects over Q[params^{+-1}], klrw products
QV = importlib.import_module("23_quivrep")         # geometry of Gr(2,4)
from sage.all import QQ, ZZ, matrix, vector  # noqa: E402

K, A = M.K, M.A
log = M.log
BRANE = os.path.join(HERE, "..", "..", "15_data", "brane_A3_w2.json")
if not os.path.exists(BRANE):
    BRANE = os.path.join(HERE, "15_data", "brane_A3_w2.json")
ZP = tuple([0] * len(M.PN))
ZD = tuple([0] * len(M.DN))


def bq(b):
    bd = K.braid_degree(b)
    return int(bd) if isinstance(bd, int) else int(bd.ordinary_grading())


def basis(s, t, m):
    """klrw basis of (e_s A e_t)_m as Laurent objects (copied from R21b_minres.main.basis), ordered by
    (number of crossings, dots)"""
    out = []
    for b in K.KLRWBraid.braids_by_states(s, t):
        bd = bq(b)
        if m < bd or (m - bd) % 2:
            continue
        k = (m - bd) // 2
        for combo in combinations_with_replacement(range(len(M.DN)), k):
            de = [0] * len(M.DN)
            for i in combo:
                de[i] += 1
            out.append(((len(b.word()), sum(de), str(b.word()), tuple(de)), {(b, tuple(de)): {ZP: QQ(1)}}))
    out.sort(key=lambda x: x[0])
    return [x[1] for x in out]


def fmt_state(s):
    return " ".join(("W%d" % n.node) if n.is_framing() else str(n.node) for n in s)


def json_state(s):
    """state in the minres file format: black strands 'V<c>', red 'W<c>'"""
    return " ".join(("W%d" % n.node) if n.is_framing() else ("V%d" % n.node) for n in s)


def terms_json(x):
    out = []
    for (b, de), P in x.items():
        for pe, c in P.items():
            out.append(dict(right_state=json_state(b.right_state()), word=list(b.word()),
                            dots={n: int(e) for n, e in zip(M.DN, de) if e}, coeff=str(c),
                            laurent={n: int(e) for n, e in zip(M.PN, pe) if e}))
    return out


def scal(x, c):
    return M.clean({k: {p: c * v for p, v in P.items()} for k, P in x.items()})


def mono_mul(x, pexp):
    return M.clean({k: {tuple(a + b for a, b in zip(p, pexp)): v for p, v in P.items()} for k, P in x.items()})


def main():
    a = sys.argv
    out = a[a.index("--out") + 1] if "--out" in a else os.path.join(HERE, "23_data", "closed_A3_w2.json")
    gauge = a[a.index("--gauge") + 1] if "--gauge" in a else "tree"
    t0 = time.time()
    # ------------------------------------------------------------ 1. types, envelope sets, components
    TOP = importlib.import_module("21_top")
    FX = importlib.import_module("23_fixed")
    R = TOP.run(BRANE, p=0)
    Lx, types = R["Lx"], R["types"]
    br = json.load(open(BRANE))
    ct = ast.literal_eval(br["cartan"]) if isinstance(br["cartan"], str) else br["cartan"]
    elements = dict(ast.literal_eval(br["elements"]) if isinstance(br["elements"], str) else br["elements"])
    ideals = ast.literal_eval(br["ideals"]) if isinstance(br["ideals"], str) else br["ideals"]
    wt = {int(k): FX.wlabel(FX.weight_of_ideal(ct, int(br["kL"]), [elements[q] for q in J]), ct) for k, J in ideals.items()}
    env = defaultdict(set)
    for v in R["verts"]:
        for (_, T, a_) in R["summ"][v]:
            env[T].add(wt[v[0]])
    comps, arrows = QV.build_geometry()
    spaces, gmaps = QV.geometric_rep(comps, arrows)
    tmap = {}
    for T in range(len(types)):
        c = [n for n, cc in comps.items() if cc["fixed"] == env[T]]
        assert len(c) == 1, (T, env[T], c)
        tmap[T] = c[0]
    assert len(set(tmap.values())) == 34
    log("1. 21_top (p = 0): %d types; matched to the 34 components by fixed sets [%.0fs]" % (len(types), time.time() - t0))
    # minres representatives
    D = json.load(open(os.path.join(HERE, "21_data", "minres_A3_w2.json")))
    reps = {}
    kinds = {}
    for s in D["summands"]:
        g = M.parse(s["idempotent"])
        k = 0 if (len(g) == 1 and not list(g)[0][0].word()) else (1 if len(s["idempotent"]) == 1 else 2)
        key = (k, s["h"], s["state"])
        if s["type"] not in reps or key < reps[s["type"]][0]:
            reps[s["type"]] = (key, s)
    # consistency of the type numbering with 21_top (minres was written by 21_minres from 21_top.run(p = 0)): every
    # minres summand of type T lies in an envelope of the fixed set of T
    nbad = sum(1 for s in D["summands"] if wt[s["envelope"]] not in env[s["type"]])
    log("   minres representatives: %d types (e_s: %d, one-term Serre: %d, two-term Serre: %d); minres summands outside "
        "the envelope set of their 21_top type: %d" % (len(reps), sum(1 for v in reps.values() if v[0][0] == 0),
                                                      sum(1 for v in reps.values() if v[0][0] == 1),
                                                      sum(1 for v in reps.values() if v[0][0] == 2), nbad))
    rep_state = {T: M.state(v[1]["state"]) for T, v in reps.items()}
    rep_g = {T: M.parse(v[1]["idempotent"]) for T, v in reps.items()}
    rep_h = {T: v[1]["h"] for T, v in reps.items()}
    tl = sorted(reps)
    # ------------------------------------------------------------ 2. arrows
    arrow = {}
    arrow_b = {}
    arrow_rank = {}
    dims1 = Counter()
    for T1 in tl:
        for T2 in tl:
            s1, s2 = rep_state[T1], rep_state[T2]
            vs, first = [], None
            for b in basis(s1, s2, 1):
                z = M.mul(M.mul(rep_g[T1], b), rep_g[T2])
                z1 = M.at_one(z)
                if z1:
                    vs.append(z1)
                    if first is None:
                        first = (z, b)
            if not vs:
                continue
            ks = sorted(set(k for z in vs for k in z), key=str)
            rk = matrix(QQ, [[z.get(k, 0) for k in ks] for z in vs]).rank()
            dims1[rk] += 1
            arrow_rank[(T1, T2)] = rk
            arrow[(T1, T2)] = first[0]
            arrow_b[(T1, T2)] = first[1]
    B1 = {k: v for k, v in R["B1"].items() if v}
    log("2. arrows: %d ordered pairs with (g A g)_1 != 0, dimensions %s; = 21_top's B_1 between types (normalised "
        "degree 1): %s [%.0fs]" % (len(arrow), dict(dims1), B1 == arrow_rank, time.time() - t0))
    out_arrows = defaultdict(list)
    for (T1, T2) in arrow:
        out_arrows[T1].append(T2)
    # ------------------------------------------------------------ 3. products and relations
    prod = {}
    for (T1, T2) in arrow:
        for T3 in out_arrows[T2]:
            prod[(T1, T2, T3)] = M.at_one(M.mul(arrow[(T1, T2)], arrow[(T2, T3)]))
    keys2 = defaultdict(set)
    for (T1, T2, T3), z in prod.items():
        keys2[(T1, T3)] |= set(z)
    keys2 = {k: sorted(v, key=str) for k, v in keys2.items()}
    kidx = {k: {kk: i for i, kk in enumerate(v)} for k, v in keys2.items()}

    def pvec(T1, T2, T3):
        z = prod[(T1, T2, T3)]
        ks = kidx[(T1, T3)]
        v = [QQ(0)] * len(ks)
        for kk, c in z.items():
            v[ks[kk]] += c
        return v
    nrel, npaths = 0, 0
    relations = {}
    for (T1, T3) in keys2:
        paths = [T2 for T2 in out_arrows[T1] if (T2, T3) in arrow]
        npaths += len(paths)
        Mt = matrix(QQ, [pvec(T1, T2, T3) for T2 in paths])
        ker = Mt.left_kernel().basis()
        relations[(T1, T3)] = (paths, [list(v) for v in ker])
        nrel += len(ker)
    # also pairs with paths whose products are all zero
    for T1 in tl:
        for T2 in out_arrows[T1]:
            for T3 in out_arrows[T2]:
                if (T1, T3) not in keys2:
                    relations.setdefault((T1, T3), ([], []))
    zero_paths = sum(1 for z in prod.values() if not z)
    log("3. length-2 paths %d (%d with product 0), relations %d [%.0fs]" % (len(prod), zero_paths, nrel, time.time() - t0))
    # ------------------------------------------------------------ 4. Koszul spaces at the cover
    cover = [T for T in tl if tmap[T] == "X"][0]
    Kz = {0: {cover: [None]}}
    Kz[1] = {T0: [{(T0, cover, 0): QQ(1)}] for T0 in tl if (T0, cover) in arrow}
    # vectors: dict (letter=(T0,T1), index in K_{h-1}[T1]) -> coeff;  K_1 vectors: {(T0, c, 0): 1} meaning letter (T0,c)
    Kz[1] = {T0: [{((T0, cover), 0): QQ(1)}] for T0 in tl if (T0, cover) in arrow}
    for h in range(2, 12):
        Kh = {}
        prev, prev2 = Kz[h - 1], Kz[h - 2]
        for T0 in tl:
            unk = [((T0, T1), i) for T1 in out_arrows[T0] for i in range(len(prev.get(T1, [])))]
            if not unk:
                continue
            # condition: for each (T2, j): sum_{(l,i)} x_{l,i} sum_{(l2,j)} c * prod(l, l2) = 0 in (g_T0 A g_T2)_2
            rows = defaultdict(lambda: defaultdict(lambda: QQ(0)))     # (T2, j, coordinate) -> {unknown: coeff}
            for u, ((T0_, T1), i) in enumerate(unk):
                for ((T1_, T2), j), c in prev[T1][i].items():
                    for kk, cc in prod[(T0, T1, T2)].items():
                        rows[(T2, j, kidx[(T0, T2)][kk])][u] += c * cc
            if rows:
                Mc = matrix(QQ, len(rows), len(unk), sparse=True)
                for r, (key, rr) in enumerate(rows.items()):
                    for u, c in rr.items():
                        Mc[r, u] = c
                ker = Mc.right_kernel().basis()
            else:
                ker = [vector(QQ, [1 if j == u else 0 for j in range(len(unk))]) for u in range(len(unk))]
            sols = [{unk[u]: c for u, c in enumerate(v) if c} for v in ker]
            if sols:
                Kh[T0] = sols
        if not Kh:
            break
        Kz[h] = Kh
    # compare with the geometry's graded dimensions
    dimsK = {}
    for h, byT in Kz.items():
        for T, sols in byT.items():
            dimsK[(tmap[T], h)] = len(sols)
    okdim = dimsK == {k: v for k, v in spaces.items()}
    log("4. Koszul spaces at the cover (over Q): total %d, by h %s; = dim IH(K_T) shifted, for all (T, h): %s [%.0fs]" % (
        sum(dimsK.values()), [sum(v for (n, hh), v in dimsK.items() if hh == h) for h in range(9)], okdim, time.time() - t0))
    # ------------------------------------------------------------ 5. representation N^* and comparison
    F = QQ
    mapsK = {}
    for h, byT in Kz.items():
        if h == 0:
            continue
        for T0, sols in byT.items():
            n0 = tmap[T0]
            for r, v in enumerate(sols):
                for ((T0_, T1), i), c in v.items():
                    key = (tmap[T1], n0, h - 1)
                    if key not in mapsK:
                        mapsK[key] = matrix(F, dimsK[(n0, h)], dimsK[(tmap[T1], h - 1)])
                    mapsK[key][r, i] += c
    gset = set(k for k, Mg in gmaps.items() if Mg != 0)
    kset = set(k for k, Mk in mapsK.items() if Mk != 0)
    log("5. non-zero (arrow, degree) blocks: KLRW %d, geometry %d, common %d" % (len(kset), len(gset), len(kset & gset)))
    notgen, badG, eqs, mism = QV.path_basis_compare(dimsK, mapsK, gmaps, F, "X", 8, log)
    alist = sorted(set((s, t) for (s, t, h) in list(mapsK) + list(gmaps)), key=str)
    aidx = {x: i for i, x in enumerate(alist)}
    rows, rhs = [], []
    zero_bad = 0
    for (p, aa, q, r) in eqs:
        v = [0] * len(alist)
        for b in p:
            v[aidx[b]] += 1
        v[aidx[aa]] += 1
        for b in q:
            v[aidx[b]] -= 1
        if any(v):
            rows.append(v)
            rhs.append(QQ(r))
        elif r != 1:
            zero_bad += 1
    E = matrix(ZZ, rows)
    Dm, U, V = E.smith_form()      # U E V = Dm
    rk = E.rank()
    elem = [Dm[i, i] for i in range(min(Dm.nrows(), Dm.ncols())) if Dm[i, i]]
    # w = r^U
    w = []
    for i in range(U.nrows()):
        val = QQ(1)
        for e in range(U.ncols()):
            if U[i, e]:
                val *= rhs[e] ** int(U[i, e])
        w.append(val)
    consistent = all(w[i] == 1 for i in range(rk, len(w))) and zero_bad == 0
    z = []
    ok_root = True
    for i in range(len(alist)):
        if i < rk:
            d = int(Dm[i, i])
            if d == 1:
                z.append(w[i])
            else:
                rt = w[i].nth_root(d) if w[i] > 0 or d % 2 else None
                try:
                    rt = w[i].nth_root(d)
                    z.append(rt)
                except Exception:
                    ok_root = False
                    z.append(None)
        else:
            z.append(QQ(1))
    log("   generated by the cover vector: %s; path basis a basis in the geometry: %s; zero-pattern mismatches %d; "
        "%d equations, rank %d on %d arrows, elementary divisors %s; consistent: %s; rational solution: %s" % (
            not notgen, not badG, mism, len(eqs), rk, len(alist), dict(Counter(elem)), consistent, ok_root))
    lam = {}
    for b, x in enumerate(alist):
        val = QQ(1)
        for i in range(len(alist)):
            if V[b, i]:
                val *= z[i] ** int(V[b, i])
        lam[x] = val
    # verify all equations
    nfail = 0
    for (p, aa, q, r) in eqs:
        val = lam[aa]
        for b in p:
            val *= lam[b]
        for b in q:
            val /= lam[b]
        if val != r:
            nfail += 1
    log("   lambda (Smith gauge) satisfies all %d equations: %s" % (len(eqs), nfail == 0))
    # gauge: trivial rescalings lambda_a -> c mu_t / mu_s.  'tree': mu by BFS so that lambda = 1 on a spanning tree of
    # restriction arrows (big -> small), c fixed by lambda = 1 on the restriction X -> D12
    if gauge == "tree":
        big_small = set()
        for ar in arrows:
            big_small.add((ar["big"], ar["small"]))
        mu = {"X": QQ(1)}
        c = QQ(1)
        # c: on the restriction X -> D12 after normalising mu_X = 1, mu_D12 is free; c is fixed by a 2-cycle: use the pair
        # (X, D12): lambda(X->D12) lambda(D12->X) -> c^2 times; choose c so that this product is 1 if it is a square
        # (otherwise leave c = 1)
        k2 = lam[("X", "D12")] * lam[("D12", "X")]
        if k2 > 0 and k2.is_square():
            c = 1 / k2.sqrt()
        queue = ["X"]
        while queue:
            n = queue.pop(0)
            for (s, t) in alist:
                if s == n and (s, t) in big_small and t not in mu:
                    # lambda'(s->t) = c mu_t / mu_s lambda(s->t) = 1
                    mu[t] = mu[s] / (c * lam[(s, t)])
                    queue.append(t)
        for n in comps:
            mu.setdefault(n, QQ(1))
        lam = {(s, t): c * mu[t] / mu[s] * v for (s, t), v in lam.items()}
        nfail = 0
        for (p, aa, q, r) in eqs:
            val = lam[aa]
            for b in p:
                val *= lam[b]
            for b in q:
                val /= lam[b]
            if val != r:
                nfail += 1
        log("   gauge 'tree' (lambda = 1 on a BFS tree of restriction arrows from X; c from the 2-cycle X <-> D12): "
            "all equations still hold: %s" % (nfail == 0))
    lam_count = Counter(str(v) for v in lam.values())
    log("   values of lambda: %s" % dict(lam_count.most_common(12)))
    kappa = {}
    for (s, t) in alist:
        if (t, s) in lam and str(s) < str(t):
            kappa[(s, t)] = lam[(s, t)] * lam[(t, s)]
    log("   2-cycle products kappa = lambda(s->t) lambda(t->s) (gauge invariant up to c^2): %s" % (
        dict(Counter(str(v) for v in kappa.values()))))
    # ------------------------------------------------------------ 6. the complex over A
    # geometric bases: spaces[(n, h)] = dim; gmaps[(src, tgt, h)]: IH_{src,h} -> IH_{tgt,h+1} (rows tgt, cols src)
    inv = {v: k for k, v in tmap.items()}
    summ = []
    sid = {}
    for (n, h), dm in sorted(spaces.items(), key=lambda kv: (kv[0][1], str(kv[0][0]))):
        for i in range(dm):
            sid[(n, h, i)] = len(summ)
            summ.append((n, h, i))
    comp = {}
    for (src, tgt, h), Mg in gmaps.items():
        # rep arrow src -> tgt (raises h): KLRW element alpha in g_tgt A g_src, component (tgt, h+1, i) -> (src, h, j)
        T0, T1 = inv[tgt], inv[src]
        if (T0, T1) not in arrow:
            assert Mg == 0
            continue
        for i in range(Mg.nrows()):
            for j in range(Mg.ncols()):
                if Mg[i, j]:
                    comp[(sid[(tgt, h + 1, i)], sid[(src, h, j)])] = (lam[(src, tgt)] * Mg[i, j], (T0, T1))
    log("6. the complex: %d summands (by h %s), %d components" % (
        len(summ), [sum(1 for x in summ if x[1] == h) for h in range(9)], len(comp)))

    def d2(comp_):
        outs = defaultdict(list)
        for (a_, b_), v in comp_.items():
            outs[a_].append((b_, v))
        bad, npath = 0, 0
        for a_ in range(len(summ)):
            acc = defaultdict(dict)
            for b_, (c1, ar1) in outs[a_]:
                for c_, (c2, ar2) in outs[b_]:
                    npath += 1
                    z_ = prod[(ar1[0], ar1[1], ar2[1])]
                    for kk, cc in z_.items():
                        acc[c_][kk] = acc[c_].get(kk, QQ(0)) + c1 * c2 * cc
            bad += sum(1 for c_, zz in acc.items() if any(zz.values()))
        return bad, npath
    bad, npath = d2(comp)
    log("   d^2 = 0 at parameters 1 (products alpha alpha' from step 3): %s (non-zero at %d places; %d paths)" % (
        bad == 0, bad, npath))
    # negative control: one lambda times 3
    key0 = sorted(set(v[1] for v in comp.values()))[7]
    comp3 = {k: ((3 * v[0], v[1]) if v[1] == key0 else v) for k, v in comp.items()}
    bad3, _ = d2(comp3)
    log("   negative control: lambda of the arrow %s times 3 -> d^2 non-zero at %d places" % (
        (tmap[key0[1]], tmap[key0[0]]), bad3))
    # negative control 2: all lambda = 1 (the geometric maps with the canonical arrows, no scalars)
    comp1 = {}
    for (src, tgt, h), Mg in gmaps.items():
        T0, T1 = inv[tgt], inv[src]
        if (T0, T1) not in arrow:
            continue
        for i in range(Mg.nrows()):
            for j in range(Mg.ncols()):
                if Mg[i, j]:
                    comp1[(sid[(tgt, h + 1, i)], sid[(src, h, j)])] = (Mg[i, j], (T0, T1))
    bad1, _ = d2(comp1)
    log("   negative control: all lambda = 1 -> d^2 non-zero at %d places" % bad1)
    # single sign flips that keep d^2 = 0
    harmless = 0
    for ar in sorted(set(v[1] for v in comp.values())):
        compf = {k: ((-v[0], v[1]) if v[1] == ar else v) for k, v in comp.items()}
        if d2(compf)[0] == 0:
            harmless += 1
    log("   single-arrow sign flips of lambda that keep d^2 = 0: %d of %d" % (harmless, len(set(v[1] for v in comp.values()))))
    # ------------------------------------------------------------ Laurent monomials by homogeneity
    e0 = K.idempotent(rep_state[tl[0]])
    (bid, _), = list(e0)
    deg0 = e0.degree()
    pdeg = [K.term(bid, M.GEN[n]).degree() - deg0 for n in M.PN]
    allk = set(k for v in pdeg for k in v.monomial_coefficients()) | set(deg0.monomial_coefficients())
    for el in arrow.values():
        for (b, de), P in el.items():
            allk |= set(K.term(b, M.dmono(de)).degree().monomial_coefficients())
    gkeys = sorted(allk, key=str)

    def dvec(dg):
        mc = dg.monomial_coefficients()
        return vector(ZZ, [mc.get(k, 0) for k in gkeys])

    def tdeg(k, pexp):
        (b, de) = k
        dg = K.term(b, M.dmono(de)).degree()
        for e, v in zip(pexp, pdeg):
            if e:
                dg = dg + e * v
        return dg
    Pm = matrix(ZZ, [dvec(v) for v in pdeg])        # rows = parameter degrees
    adeg = {}
    for x, el in arrow.items():
        ds = set(tuple(dvec(tdeg(k, p))) for k, P in el.items() for p in P)
        assert len(ds) == 1, ("arrow not homogeneous", x)
        k, P = next(iter(el.items()))
        adeg[x] = dvec(tdeg(k, next(iter(P))))
    # potential on (T, h): Delta(T, h) = Delta_T + h Q; component degree must be adeg + Pm^T m.  Solve by BFS on types
    # with Q = adeg of the arrow (D12 -> X) and the requirement that the difference lies in the row lattice of Pm.
    Dp, Up, Vp = Pm.smith_form()
    log("   parameter degrees: rank %d, elementary divisors %s, grading group rank %d" % (
        Pm.rank(), [Dp[i, i] for i in range(Pm.rank())], len(gkeys)))
    Q = adeg[(inv["D12"], inv["X"])]
    DeltaT = {inv["X"]: -0 * Q}
    queue = [inv["X"]]
    mono = {}

    def in_lattice(vv):
        try:
            sol = Pm.solve_left(vv)
        except ValueError:
            return None
        if all(x in ZZ for x in sol):
            return [int(x) for x in sol]
        return None
    while queue:
        T = queue.pop(0)
        for (T0, T1) in arrow:
            # component T0 -> T1 (h -> h-1): Delta_T0 + h Q - Delta_T1 - (h-1) Q = Delta_T0 - Delta_T1 + Q = adeg + P m
            if T0 == T and T1 not in DeltaT:
                DeltaT[T1] = DeltaT[T0] + Q - adeg[(T0, T1)]
                queue.append(T1)
            if T1 == T and T0 not in DeltaT:
                DeltaT[T0] = DeltaT[T1] - Q + adeg[(T0, T1)]
                queue.append(T0)
    nonlat = 0
    for (T0, T1) in arrow:
        m = in_lattice(DeltaT[T0] - DeltaT[T1] + Q - adeg[(T0, T1)])
        if m is None:
            nonlat += 1
        mono[(T0, T1)] = m
    log("   Laurent monomials of lambda forced by a potential Delta(T, h) = Delta_T + h Q: %d arrows, %d not in the "
        "parameter lattice; non-trivial monomials on %d arrows" % (len(arrow), nonlat,
                                                                sum(1 for m in mono.values() if m and any(m))))
    # commuting squares: pairs (T1, T3) with exactly two paths and one relation c1 a a' + c2 b b' = 0 in B; KLRW sign
    # sigma = -c1/c2 (a a' = sigma b b'), geometric sign eps (composite of the rep maps along path 1 = eps * along path 2, all
    # degrees), lambda-holonomy hol = lambda(path 1) / lambda(path 2) (gauge invariant).  d^2 = 0 forces hol = sigma / eps.
    squares = []
    for (T1, T3), (paths, ker) in relations.items():
        if len(paths) != 2 or len(ker) != 1:
            continue
        c1, c2 = ker[0]
        if not c1 or not c2:
            continue
        sigma = -c1 / c2
        comps_ = []
        for T2 in paths:
            # rep path T3 -> T2 -> T1
            n1, n2, n3 = tmap[T1], tmap[T2], tmap[T3]
            mats = {}
            for (src, tgt, h), Mg in gmaps.items():
                if (src, tgt) == (n3, n2) and (n2, n1, h + 1) in gmaps:
                    mats[h] = gmaps[(n2, n1, h + 1)] * Mg
            comps_.append(mats)
        ratios = set()
        for h in set(comps_[0]) | set(comps_[1]):
            A_, B_ = comps_[0].get(h), comps_[1].get(h)
            if A_ is None or B_ is None:
                ratios.add(None)
                continue
            for i in range(A_.nrows()):
                for j in range(A_.ncols()):
                    if A_[i, j] or B_[i, j]:
                        ratios.add(A_[i, j] / B_[i, j] if B_[i, j] else None)
        eps = list(ratios)[0] if len(ratios) == 1 else None
        hol = (lam[(tmap[paths[0]], tmap[T1])] * lam[(tmap[T3], tmap[paths[0]])]) / (
            lam[(tmap[paths[1]], tmap[T1])] * lam[(tmap[T3], tmap[paths[1]])])
        squares.append(dict(T1=tmap[T1], T3=tmap[T3], via=[tmap[x] for x in paths], sigma=str(sigma), eps=str(eps), hol=str(hol)))
    log("   commuting squares (2 paths, 1 relation): %d; (sigma, eps, hol) distribution: %s" % (
        len(squares), dict(Counter((q["sigma"], q["eps"], q["hol"]) for q in squares))))
    # write the complex in the format of minres_A3_w2.json
    summ_json = []
    for k, (n, h, i) in enumerate(summ):
        T = inv[n]
        summ_json.append(dict(id=k, type=T, component=n, h=h, basis_index=i, state=reps[T][1]["state"],
                              idempotent=reps[T][1]["idempotent"]))
    diff_json = []
    for (s_, t_), (c_, ar) in sorted(comp.items()):
        el = mono_mul(scal(arrow[ar], c_), mono[ar] or ZP) if mono[ar] is not None else scal(arrow[ar], c_)
        diff_json.append(dict(src=s_, tgt=t_, element=terms_json(el)))
    lam_json = {"%s->%s" % (s, t): str(v) for (s, t), v in lam.items()}
    arrows_json = {"%s->%s" % (tmap[T1], tmap[T0]): dict(klrw_from=tmap[T0], klrw_to=tmap[T1],
                                                        basis_braid=list(arrow_b[(T0, T1)].keys())[0][0].word(),
                                                        element=terms_json(arrow[(T0, T1)]),
                                                        laurent_of_lambda={n: e for n, e in zip(M.PN, mono[(T0, T1)] or ZP) if e})
                   for (T0, T1) in arrow}
    types_json = {tmap[T]: dict(type21=T, state=reps[T][1]["state"], idempotent_kind=["e_s", "one-term Serre", "two-term Serre"][reps[T][0][0]],
                                idempotent=reps[T][1]["idempotent"], fixed=sorted(env[T]), minres_h=reps[T][1]["h"])
                  for T in tl}
    json.dump(dict(source="23_closedA3.py", conventions=D["conventions"] + "; component (T0,h,i)->(T1,h-1,j) = "
                   "lambda_{T1->T0} R^G_{T1->T0}[i,j] alpha_{T0 T1}", types=types_json, arrows=arrows_json, lam=lam_json,
                   summands=summ_json, differential=diff_json, squares=squares), open(out, "w"), indent=0)
    log("written %s (%d summands, %d components) [%.0fs]" % (out, len(summ_json), len(diff_json), time.time() - t0))


if __name__ == "__main__":
    main()
