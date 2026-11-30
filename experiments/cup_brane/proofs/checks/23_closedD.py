"""
23, round 5 (task 1) -- the minimal resolution of the cup as an explicit complex over the KLRW algebra A, for sl_4 omega_2
(validation), D_4 omega_1 and sl_5 omega_2, with representatives chosen by the WHOLE-STATE rule of 23 section 18:

    P_h = (+)_T  A g_T  (x)  IH^{h - codim K_T}(K_T)^*,      d = sum_alpha  alpha  (x)  lambda_alpha  phi_alpha^dual

  * s_T = a whole state of the type (23_staterule.py: A e_s = P_T, or A e_s = [2]^r P_T at a state with r runs c c of
    equal adjacent black colours), preferring ordinary whole states, then states with dim K_T black strands between the
    reds, then the lexicographically first;  g_T = e_s (ordinary) or the divided-power idempotent
    prod over the runs (positions i, i+1) of r_c^{-1} x_i psi_i  (dot on the left strand at the left state, then the
    crossing; checked to be an idempotent over the Laurent ring);
  * alpha_{T T'} = g_T psi_w g_T' with psi_w the first klrw basis element (fewest crossings, then fewest dots) of the
    lowest q-degree m in which g_T (e_s A e_s') g_T' is non-zero; for the arrow pairs (F21c positivity data, regraded
    B'_1) the space there is required to be one-dimensional, and m - 1 is required to be a coboundary (one offset per type);
  * products alpha alpha', relations, Koszul spaces N_{T,h} = e_T K_h e_cover over Q at parameters 1 (as 23_closedA3.py);
  * geometry: the maps phi of 23_ihmod.py (generators of Hom^1_Z, stored in 23_data/ihmod_CASE.json, mod p = 8388287);
    comparison by 23_quivrep.path_basis_compare, scalars lambda in GF(p)^* by 23_ihmod.solve_mult_dlog;
  * the complex mod p; d^2 = 0 checked through the products alpha alpha' (mod p); negative controls (one lambda times 3,
    all lambda = 1).

    sage -python 23_closedD.py CASE [--out 23_data/closedD_CASE.json]        CASE in A3_w2, D4_w1, A4_w2
"""
import os
import sys
import json
import time
import importlib
from collections import defaultdict, Counter
from itertools import combinations_with_replacement

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("23_laur")
CH = importlib.import_module("23_chars")
from sage.all import QQ, GF, matrix, vector  # noqa: E402

log = L.log
WORD = {"A3_w2": (["A", 3], "W2 2 1 3 2 W2"), "D4_w1": (["D", 4], "1 1 W1 2 3 4 2 W1"),
        "A4_w2": (["A", 4], "1 2 W2 2 3 W3 4 3")}
P = 8388287


def nblack_between(s):
    t = s.split()
    r = [i for i, x in enumerate(t) if x[0] == "W"]
    return r[1] - r[0] - 1


def main():
    a = sys.argv[1:]
    case = a[0]
    out = a[a.index("--out") + 1] if "--out" in a else os.path.join(HERE, "23_data", "closedD_%s%s.json" % (
        case, ("_" + a[a.index("--geom") + 1]) if "--geom" in a else ""))
    t0 = time.time()
    ct, word = WORD[case]
    L.init(ct, word)
    ZP = tuple([0] * len(L.PN))
    ZD = tuple([0] * len(L.DN))
    F = GF(P)
    # ------------------------------------------------------------------ representatives
    chars = json.load(open(os.path.join(HERE, "23_data", "chars_%s.json" % case)))
    whole = json.load(open(os.path.join(HERE, "23_data", "whole_%s.json" % case)))
    comps = chars["components"]
    rep = {}
    for nm, c in comps.items():
        cand = whole["ordinary"].get(nm) or whole["divided"].get(nm)
        kind = "e_s" if whole["ordinary"].get(nm) else "divided"
        cand = sorted(cand, key=lambda s: (nblack_between(s) != c["dim"], s))
        rep[nm] = (cand[0], kind)
    g, st = {}, {}
    for nm, (s, kind) in rep.items():
        S = L.state(s)
        st[nm] = S
        x = L.idem(S)
        toks = s.split()
        i = 0
        while i < len(toks) - 1:
            if toks[i][0] != "W" and toks[i] == toks[i + 1]:
                c = int(toks[i])
                nh = L.mul(L.dot(S, i + 1), L.braid(S, (i + 1,)))
                rexp = {"r_%d" % c: -1}
                nh = L.mono_mul(nh, L.mono(rexp))
                x = L.mul(x, nh)
                i += 2
            else:
                i += 1
        assert L.mul(x, x) == x, nm
        g[nm] = x
    log("1. representatives: %d types; e_s %d, divided-power idempotents %d (one run %d, two runs %d); "
        "states with dim K black strands between the reds: %d [%.0fs]" % (
            len(rep), sum(1 for v in rep.values() if v[1] == "e_s"), sum(1 for v in rep.values() if v[1] == "divided"),
            sum(1 for nm in rep if len(next(iter(g[nm]))[0].word()) == 1),
            sum(1 for nm in rep if len(next(iter(g[nm]))[0].word()) == 2),
            sum(1 for nm, (s, _) in rep.items() if nblack_between(s) == comps[nm]["dim"]), time.time() - t0))
    # ------------------------------------------------------------------ arrow pairs (F21c regraded B'_1)
    cfg = CH.CASES[case]
    spath = os.path.join(HERE, cfg["states"])
    types, _ = CH.FP.load_top(os.path.join(HERE, cfg["top"]), spath)
    wt, kof = CH.weights(spath)
    names = CH.label_types(types, wt, kof, list(comps.values()))
    pos = json.load(open(os.path.join(HERE, "F21c_data", "pos_top_%s.json" % case)))
    apairs = sorted(set((names[T], names[U]) for (T, U, k) in pos["regraded_B1"]))
    log("   arrow pairs (F21c regraded B'_1, element of g_T A g_T'): %d" % len(apairs))

    def bq(b):
        bd = L.K.braid_degree(b)
        return int(bd) if isinstance(bd, int) else int(bd.ordinary_grading())
    _bas = {}

    def basis(s, t, m):
        key = (s, t, m)
        if key not in _bas:
            outb = []
            for b in L.K.KLRWBraid.braids_by_states(s, t):
                bd = bq(b)
                if m < bd or (m - bd) % 2:
                    continue
                k = (m - bd) // 2
                for combo in combinations_with_replacement(range(len(L.DN)), k):
                    de = [0] * len(L.DN)
                    for i in combo:
                        de[i] += 1
                    outb.append(((len(b.word()), sum(de), str(b.word()), tuple(de)), {(b, tuple(de)): {ZP: QQ(1)}}))
            outb.sort(key=lambda x: x[0])
            _bas[key] = [x[1] for x in outb]
        return _bas[key]

    def mindeg(s, t):
        return min(bq(b) for b in L.K.KLRWBraid.braids_by_states(s, t))
    arrow, arrow_b, adeg = {}, {}, {}
    bad_dim = []
    for (T1, T2) in apairs:
        s1, s2 = st[T1], st[T2]
        m = mindeg(s1, s2)
        found = None
        while found is None and m < mindeg(s1, s2) + 12:
            vs, first = [], None
            for b in basis(s1, s2, m):
                z = L.mul(L.mul(g[T1], b), g[T2])
                z1 = L.at_one(z)
                if z1:
                    vs.append(z1)
                    if first is None:
                        first = (z, b)
            if vs:
                ks = sorted(set(k for z in vs for k in z), key=str)
                rk = matrix(QQ, [[z.get(k, 0) for k in ks] for z in vs]).rank()
                found = (m, rk, first)
            m += 1
        assert found is not None, (T1, T2)
        m, rk, (z, b) = found
        if rk != 1:
            bad_dim.append((T1, T2, m, rk))
        arrow[(T1, T2)] = z
        arrow_b[(T1, T2)] = list(b.keys())[0][0].word()
        adeg[(T1, T2)] = m
    log("2. arrows: %d pairs; lowest non-zero degree of g_T A g_T' one-dimensional at all but %d %s [%.0fs]" % (
        len(arrow), len(bad_dim), bad_dim[:4], time.time() - t0))
    # one offset per type: m(T1, T2) - 1 = c(T1) - c(T2)
    off = {}
    nodes = sorted(comps)
    adjo = defaultdict(list)
    for (T1, T2), m in adeg.items():
        adjo[T1].append((T2, m - 1))
        adjo[T2].append((T1, -(m - 1)))
    for r0 in nodes:
        if r0 in off:
            continue
        off[r0] = 0
        stack = [r0]
        while stack:
            u = stack.pop()
            for v, dlt in adjo[u]:
                if v not in off:
                    off[v] = off[u] - dlt
                    stack.append(v)
    incons = sum(1 for (T1, T2), m in adeg.items() if m - 1 != off[T1] - off[T2])
    log("   arrow degrees m(T, T') - 1 = c_T - c_T' for one offset per type: inconsistent at %d arrows; offsets %s" % (
        incons, dict(Counter(off.values()))))
    assert incons == 0
    out_arrows = defaultdict(list)
    for (T1, T2) in arrow:
        out_arrows[T1].append(T2)
    # ------------------------------------------------------------------ products, relations
    prod, prodL = {}, {}
    for (T1, T2) in arrow:
        for T3 in out_arrows[T2]:
            zl = L.mul(arrow[(T1, T2)], arrow[(T2, T3)])
            prodL[(T1, T2, T3)] = zl
            prod[(T1, T2, T3)] = L.at_one(zl)
    keys2 = defaultdict(set)
    for (T1, T2, T3), z in prod.items():
        keys2[(T1, T3)] |= set(z)
    keys2 = {k: sorted(v, key=str) for k, v in keys2.items()}
    kidx = {k: {kk: i for i, kk in enumerate(v)} for k, v in keys2.items()}

    def pvec(T1, T2, T3):
        z = prod[(T1, T2, T3)]
        v = [QQ(0)] * len(kidx[(T1, T3)])
        for kk, c in z.items():
            v[kidx[(T1, T3)][kk]] += c
        return v
    nrel = 0
    for (T1, T3) in keys2:
        paths = [T2 for T2 in out_arrows[T1] if (T2, T3) in arrow]
        nrel += len(matrix(QQ, [pvec(T1, T2, T3) for T2 in paths]).left_kernel().basis())
    allpaths = len(prod)
    zero_paths = sum(1 for z in prod.values() if not z)
    # pairs whose paths all vanish contribute all paths as relations
    for (T1, T2, T3), z in prod.items():
        if (T1, T3) not in keys2:
            nrel += 1
    log("3. length-2 paths %d (%d with product 0), quadratic relations %d (F21c: sum dim B'_2 = paths - relations = %s; "
        "here %d) [%.0fs]" % (allpaths, zero_paths, nrel, pos.get("dimB2"), allpaths - nrel, time.time() - t0))
    # ------------------------------------------------------------------ Koszul spaces at the cover
    cover = [nm for nm, c in comps.items() if c["codim"] == 0][0]
    Kz = {0: {cover: [None]}}
    Kz[1] = {T0: [{((T0, cover), 0): QQ(1)}] for T0 in nodes if (T0, cover) in arrow}
    for h in range(2, 40):
        Kh = {}
        prev = Kz[h - 1]
        for T0 in nodes:
            unk = [((T0, T1), i) for T1 in out_arrows[T0] for i in range(len(prev.get(T1, [])))]
            if not unk:
                continue
            rows = defaultdict(lambda: defaultdict(lambda: QQ(0)))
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
    dimsK = {(T, h): len(sols) for h, byT in Kz.items() for T, sols in byT.items()}
    spaces = {}
    for nm, c in comps.items():
        for d, k in enumerate(c["ip"]):
            if k:
                spaces[(nm, c["codim"] + 2 * d)] = k
    okdim = dimsK == spaces
    log("4. Koszul spaces at the cover (over Q, parameters 1): total %d; = dim IH^{h - codim}(K_T) for all (T, h): %s "
        "[%.0fs]" % (sum(dimsK.values()), okdim, time.time() - t0))
    # ------------------------------------------------------------------ Laurent monomials by homogeneity (potential)
    e0 = L.K.idempotent(st[cover])
    (bid, _), = list(e0)
    deg0 = e0.degree()
    pdeg = [L.K.term(bid, L.GEN[nm]).degree() - deg0 for nm in L.PN]
    allk = set(k for v in pdeg for k in v.monomial_coefficients()) | set(deg0.monomial_coefficients())
    for el in arrow.values():
        for (b, de), Pp in el.items():
            allk |= set(L.K.term(b, L.dmono(de)).degree().monomial_coefficients())
    gkeys = sorted(allk, key=str)

    def dvec(dg):
        mc = dg.monomial_coefficients()
        return vector(QQ, [mc.get(k, 0) for k in gkeys])

    def tdeg(k, pexp):
        (b, de) = k
        dg = L.K.term(b, L.dmono(de)).degree()
        for e, v in zip(pexp, pdeg):
            if e:
                dg = dg + e * v
        return dg
    Pm = matrix(QQ, [dvec(v) for v in pdeg])
    adegv = {}
    for x, el in arrow.items():
        ds = set(tuple(dvec(tdeg(k, p_))) for k, Pp in el.items() for p_ in Pp)
        assert len(ds) == 1, ("arrow not homogeneous", x)
        adegv[x] = vector(QQ, list(ds)[0])
    qa = [x for x in arrow if x[1] == cover][0]
    Qv = adegv[qa]
    Dlt = {cover: 0 * Qv}
    queue = [cover]
    while queue:
        u = queue.pop(0)
        for (T0, T1) in arrow:
            if T0 == u and T1 not in Dlt:
                Dlt[T1] = Dlt[T0] + Qv - adegv[(T0, T1)]
                queue.append(T1)
            if T1 == u and T0 not in Dlt:
                Dlt[T0] = Dlt[T1] - Qv + adegv[(T0, T1)]
                queue.append(T0)
    monoA, nonlat = {}, 0
    for (T0, T1) in arrow:
        vv = Dlt[T0] - Dlt[T1] + Qv - adegv[(T0, T1)]
        try:
            sol = Pm.solve_left(vv)
            if all(x_ in QQ and x_.denominator() == 1 for x_ in sol):
                monoA[(T0, T1)] = tuple(int(x_) for x_ in sol)
            else:
                monoA[(T0, T1)] = None
                nonlat += 1
        except ValueError:
            monoA[(T0, T1)] = None
            nonlat += 1
    log("   Laurent monomials forced by a potential Delta(T, h) = Delta_T + h Q (Q = degree of the arrow %s): %d arrows not "
        "in the parameter lattice; non-trivial monomials on %d of %d arrows" % (qa, nonlat,
                                                                           sum(1 for m in monoA.values() if m and any(m)),
                                                                           len(monoA)))
    # ------------------------------------------------------------------ the rational Koszul complex (minres format)
    ksumm, kid = [], {}
    for h in sorted(Kz):
        for T, sols in sorted(Kz[h].items()):
            for r in range(len(sols)):
                kid[(T, h, r)] = len(ksumm)
                ksumm.append((T, h, r))
    kcomp = {}
    for h in sorted(Kz):
        if h == 0:
            continue
        for T0, sols in Kz[h].items():
            for r, v in enumerate(sols):
                for ((T0_, T1), i), c in v.items():
                    kcomp[(kid[(T0, h, r)], kid[(T1, h - 1, i)])] = (QQ(c), (T0, T1))
    # d^2 = 0 over the Laurent ring (with the monomials) and at parameters 1
    outs = defaultdict(list)
    for (a_, b_), v in kcomp.items():
        outs[a_].append((b_, v))
    badL = bad1 = npl = 0
    for a_ in range(len(ksumm)):
        acc = defaultdict(dict)
        for b_, (c1, ar1) in outs[a_]:
            for c_, (c2_, ar2) in outs[b_]:
                npl += 1
                z = L.mono_mul(L.scal(prodL[(ar1[0], ar1[1], ar2[1])], c1 * c2_), tuple(x + y for x, y in zip(
                    monoA[ar1], monoA[ar2])))
                acc[c_] = L.add(acc[c_], z) if acc[c_] else z
        badL += sum(1 for z in acc.values() if z)
        bad1 += sum(1 for z in acc.values() if L.at_one(z))
    log("   rational Koszul complex: %d summands, %d components; d^2 = 0 over the Laurent ring: %s (non-zero at %d), at "
        "parameters 1: %s (%d); %d paths" % (len(ksumm), len(kcomp), badL == 0, badL, bad1 == 0, bad1, npl))
    kfile = os.path.join(HERE, "23_data", "kosz_%s.json" % case)
    json.dump(dict(source="23_closedD.py (Koszul complex B (x) K_. e_cover, exact over Q[params^{+-1}])", case=case,
                   conventions="klrw: products first-then, dots at the source (left), element = coeff * laurent * dots * "
                               "braid; a component a -> b is right multiplication P_a -> P_b",
                   summands=[dict(id=k, type=T, h=h, koszul_index=r, state=L.json_state(st[T]),
                                  idempotent=L.terms_json(g[T])) for k, (T, h, r) in enumerate(ksumm)],
                   differential=[dict(src=s_, tgt=t_, arrow="%s->%s" % (ar[1], ar[0]),
                                      element=L.terms_json(L.mono_mul(L.scal(arrow[ar], c_), monoA[ar])))
                                 for (s_, t_), (c_, ar) in sorted(kcomp.items())]), open(kfile, "w"))
    log("   written %s" % kfile)
    # ------------------------------------------------------------------ commuting squares: KLRW sign sigma
    sq = Counter()
    sqlist = []
    for (T1, T3) in keys2:
        paths = [T2 for T2 in out_arrows[T1] if (T2, T3) in arrow]
        if len(paths) != 2:
            continue
        ker = matrix(QQ, [pvec(T1, T2, T3) for T2 in paths]).left_kernel().basis()
        if len(ker) != 1 or not ker[0][0] or not ker[0][1]:
            continue
        sigma = -ker[0][0] / ker[0][1]
        kinds = tuple(rep[x][1] for x in (T1, paths[0], paths[1], T3))
        sq[(str(sigma), sum(1 for k_ in kinds if k_ == "divided"))] += 1
        sqlist.append((T1, paths, T3, sigma))
    log("   commuting squares (2 paths, 1 relation) a a' = sigma b b' with the canonical arrows: %d; (sigma, number of "
        "divided-power corners): %s" % (len(sqlist), dict(sorted(sq.items()))))
    # ------------------------------------------------------------------ geometry and lambda (mod p)
    IHM = importlib.import_module("23_ihmod")
    QV = importlib.import_module("23_quivrep")
    geom = a[a.index("--geom") + 1] if "--geom" in a else "ihmod"
    G = json.load(open(os.path.join(HERE, "23_data", "%s_%s.json" % (geom, case))))
    gkind = {tuple(k.split("->")): v for k, v in G.get("kind", {}).items()}
    log("   geometry: 23_data/%s_%s.json" % (geom, case))
    assert int(G["p"]) == P
    gmaps = {}
    for key, rows_ in G["maps"].items():
        st_, h_ = key.split("@")
        s_, t_ = st_.split("->")
        gmaps[(s_, t_, int(h_))] = matrix(F, rows_)
    mapsK = {}
    for h, byT in Kz.items():
        if h == 0:
            continue
        for T0, sols in byT.items():
            for r, v in enumerate(sols):
                for ((T0_, T1), i), c in v.items():
                    key = (T1, T0, h - 1)
                    if key not in mapsK:
                        mapsK[key] = matrix(F, dimsK[(T0, h)], dimsK[(T1, h - 1)])
                    mapsK[key][r, i] += F(c)
    kset = set(k for k, Mk in mapsK.items() if Mk != 0)
    gset = set(k for k, Mg in gmaps.items() if Mg != 0)
    log("5. non-zero (arrow, degree) blocks: KLRW %d, geometry %d, common %d" % (len(kset), len(gset), len(kset & gset)))
    hmax = max(h for (_, h) in spaces) + 1
    notgen, badG, eqs, mism = QV.path_basis_compare(dimsK, mapsK, gmaps, F, cover, hmax, log)
    alist = sorted(set((s_, t_) for (s_, t_, h_) in list(mapsK) + list(gmaps)), key=str)
    ok, msg, lam = IHM.solve_mult_dlog(eqs, alist, F)
    log("   generated %s; path basis a basis geometrically %s; zero-pattern mismatches %d; %s -> isomorphic up to arrow "
        "scalars: %s [%.0fs]" % (not notgen, not badG, mism, msg, ok and not notgen and not badG and mism == 0,
                                 time.time() - t0))
    assert ok
    # tree gauge: lambda = 1 on a BFS spanning tree from the cover (trivial rescalings mu_T; the degree scaling c fixed by
    # one 2-cycle at the cover when its product is a square)
    mu = {cover: F(1)}
    cfac = F(1)
    c2 = [(x, y) for (x, y) in alist if x == cover and (y, x) in lam]
    if c2:
        k2 = lam[c2[0]] * lam[(c2[0][1], c2[0][0])]
        if k2.is_square():
            cfac = 1 / k2.sqrt()
    queue = [cover]
    while queue:
        u = queue.pop(0)
        for (s_, t_) in alist:
            if s_ == u and t_ not in mu:
                mu[t_] = mu[s_] / (cfac * lam[(s_, t_)])
                queue.append(t_)
            if t_ == u and s_ not in mu:
                mu[s_] = mu[t_] * cfac * lam[(s_, t_)]
                queue.append(s_)
    lamg = {(s_, t_): cfac * mu[t_] / mu[s_] * v for (s_, t_), v in lam.items()}

    def small(x):
        x = int(x)
        return x if x <= P // 2 else x - P
    vals = Counter(small(v) if abs(small(v)) < 1000 else "big" for v in lamg.values())
    kap = Counter(small(lamg[(x, y)] * lamg[(y, x)]) if abs(small(lamg[(x, y)] * lamg[(y, x)])) < 1000 else "big"
                  for (x, y) in alist if (y, x) in lamg and x < y)
    log("   lambda in the tree gauge (values as small integers mod p, else 'big'): %s; 2-cycle products: %s" % (
        dict(vals.most_common(10)), dict(kap.most_common(10))))
    if gkind:
        byk = defaultdict(Counter)
        for k_, v in lamg.items():
            byk[gkind.get(k_, "?")][small(v) if abs(small(v)) < 1000 else "big"] += 1
        log("   by kind of arrow (geometry file): %s" % {k_: dict(v.most_common(6)) for k_, v in byk.items()})
    # ------------------------------------------------------------------ the complex (mod p) and d^2
    summ, sid = [], {}
    for (nm, h), dm in sorted(spaces.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        for i in range(dm):
            sid[(nm, h, i)] = len(summ)
            summ.append((nm, h, i))
    comp = {}
    for (src, tgt, h), Mg in gmaps.items():
        if (tgt, src) not in arrow:
            assert Mg == 0
            continue
        for i in range(Mg.nrows()):
            for j in range(Mg.ncols()):
                if Mg[i, j]:
                    comp[(sid[(tgt, h + 1, i)], sid[(src, h, j)])] = (lam[(src, tgt)] * Mg[i, j], (tgt, src))

    def d2(comp_):
        outs = defaultdict(list)
        for (a_, b_), v in comp_.items():
            outs[a_].append((b_, v))
        bad, npath = 0, 0
        for a_ in range(len(summ)):
            acc = defaultdict(lambda: defaultdict(lambda: F(0)))
            for b_, (c1, ar1) in outs[a_]:
                for c_, (c2_, ar2) in outs[b_]:
                    npath += 1
                    for kk, cc in prod[(ar1[0], ar1[1], ar2[1])].items():
                        acc[c_][kk] += c1 * c2_ * F(cc)
            bad += sum(1 for c_, zz in acc.items() if any(zz.values()))
        return bad, npath
    bad, npath = d2(comp)
    log("6. the complex: %d summands (by h %s), %d components; d^2 = 0 mod p at parameters 1: %s (non-zero at %d of the "
        "targets; %d paths)" % (len(summ), [sum(1 for x in summ if x[1] == h) for h in range(hmax)], len(comp), bad == 0,
                                bad, npath))
    key0 = sorted(set(v[1] for v in comp.values()))[len(comp) // 7 % len(set(v[1] for v in comp.values()))]
    bad3, _ = d2({k: ((3 * v[0], v[1]) if v[1] == key0 else v) for k, v in comp.items()})
    comp1 = {k: (v[0] / lam[(v[1][1], v[1][0])], v[1]) for k, v in comp.items()}
    bad1, _ = d2(comp1)
    log("   negative controls: lambda of %s times 3 -> d^2 non-zero at %d; all lambda = 1 -> non-zero at %d" % (
        key0, bad3, bad1))
    # ------------------------------------------------------------------ write
    json.dump(dict(source="23_closedD.py", case=case, p=P,
                   conventions="klrw: products first-then, dots at the source (left); a component (T0,h,i)->(T1,h-1,j) is "
                               "right multiplication by lambda_{T1->T0} phi_{T1->T0}[i,j] alpha_{T0 T1} (mod p); phi = the "
                               "maps of 23_data/ihmod_%s.json" % case,
                   types={nm: dict(state=rep[nm][0], kind=rep[nm][1], idempotent=L.terms_json(g[nm]), offset=off[nm],
                                   dim=comps[nm]["dim"], codim=comps[nm]["codim"]) for nm in nodes},
                   arrows={"%s->%s" % (T2, T1): dict(klrw_from=T1, klrw_to=T2, degree=adeg[(T1, T2)],
                                                    basis_braid=list(arrow_b[(T1, T2)]),
                                                    laurent={nm: e for nm, e in zip(L.PN, monoA[(T1, T2)] or ()) if e},
                                                    element=L.terms_json(arrow[(T1, T2)])) for (T1, T2) in arrow},
                   lam={"%s->%s" % k: int(v) for k, v in lam.items()},
                   lam_tree_gauge={"%s->%s" % k: small(v) for k, v in lamg.items()},
                   squares=[dict(T1=a_, via=pp, T3=b_, sigma=str(sg)) for (a_, pp, b_, sg) in sqlist],
                   summands=[dict(id=k, component=nm, h=h, basis_index=i, state=rep[nm][0]) for k, (nm, h, i) in
                             enumerate(summ)],
                   differential=[dict(src=s_, tgt=t_, coeff_mod_p=int(c_), arrow="%s->%s" % (ar[1], ar[0]))
                                 for (s_, t_), (c_, ar) in sorted(comp.items())]), open(out, "w"))
    log("written %s [%.0fs]" % (out, time.time() - t0))


if __name__ == "__main__":
    main()
