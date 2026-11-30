"""
26 (round 2) -- the Koszul complex of the cup from whole states AND complements, over the LAURENT ring Q[params^{+-1}]
(26_koszul3.py worked at parameters 1 only).  No brane, no brane data.

Types: 26_data/terms_CASE.json (whole members + combinations) and 26_data/canon_CASE.json (source state of each complement,
in the order found).  Everything is kept as a Laurent object of 23_laur (klrw products of parameter-free basis terms, the
parameter monomials added to Laurent exponents); choices of independent elements are made at parameters 1.
  * g_T (whole): product of divided-power idempotents of the runs (26_koszul.nh_idempotent: r_c^{-k(k-1)/2} absorbed),
    idempotent over the Laurent ring (checked).
  * complement U with source s:  for every earlier type T with c_T = [q^0]<b_T, m_s> > 0: a_1..a_c in g_T A g_s, b_1..b_c in
    g_s A g_T (balanced degree 0, independent at parameters 1); a_i b_j = lambda_ij g_T with lambda_ij a Laurent MONOMIAL
    (multigrading; checked); M = (lambda_ij) = D_alpha M_0 D_beta (checked), eps_T = sum b_j (M^-1)_ji a_i over the Laurent
    ring; g_U = g_s - sum_T eps_T: idempotent and orthogonal to the eps_T over the Laurent ring (checked).
  * arrows (pairs with [q^1] C' = 1): the first klrw basis element in degree 1 + o_T - o_U with a sandwich non-zero at
    parameters 1; its multidegree (klrw) is homogeneous (checked).
  * products of all 2-paths over the Laurent ring (in parts: klrw's memory grows per product).
  * assembly (no klrw product): relations and Koszul spaces at parameters 1 (as 26_koszul3), Laurent monomials on the
    arrows from a potential (as 26_koszul), d^2 = 0 over the Laurent ring and at parameters 1, negative control.
Output: 26_data/kosz26L_CASE.json.gz (format of 23_data/kosz_CASE.json; elements with Laurent monomials).

    sage -python 26_koszul4.py CASE --part k M        (k = 0..M-1; part 0 also stores arrows, idempotents, degrees)
    sage -python 26_koszul4.py CASE --assemble M
"""
import os
import sys
import json
import gzip
import time
import pickle
import importlib
from collections import defaultdict, Counter
from itertools import combinations_with_replacement

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole")
TM = importlib.import_module("26_terms")
KZ = importlib.import_module("26_koszul")
import numpy as np  # noqa: E402
L = KZ.L
from sage.all import QQ, matrix, vector  # noqa: E402

log = L.log
PARTDIR = "/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad/koszul4_parts"


def clear_caches():
    L._PC.clear()
    KZ._BR.clear()
    bs = L.K.KLRWBraid
    for nm in ("find_state_on_other_side", "braids_with_left_state_by_right_state"):
        try:
            getattr(bs, nm).clear_cache()
        except Exception:
            pass
    try:
        L.K.clear_cache(verbose=False)
    except Exception:
        pass


def lmul_poly(x, poly):
    """element x times the Laurent polynomial poly = {pexp: coeff}"""
    out = defaultdict(lambda: defaultdict(lambda: QQ(0)))
    for k, P in x.items():
        for p, c in P.items():
            for p2, c2 in poly.items():
                out[k][tuple(a + b for a, b in zip(p, p2))] += c * c2
    return L.clean(out)


def combinatorics(case, C, types, nT, combos, srcstate):
    PR = TM.Pairing(C)
    states = sorted(set(s for cb in combos for s in cb) | set(srcstate))
    sidx = {s: i for i, s in enumerate(states)}
    e0, G = PR.series(states, states, 2)
    assert e0 >= 0
    Gs = np.zeros((len(states), len(states), 3), dtype=np.int64)
    Gs[:, :, e0:] = G[:, :, :3 - e0]
    Cm = np.zeros((len(states), nT), dtype=np.float64)
    for U, cb in enumerate(combos):
        for s, co in cb.items():
            Cm[sidx[s], U] += co
    Cq = np.stack([np.rint(Cm.T @ Gs[:, :, d].astype(np.float64) @ Cm).astype(np.int64) for d in range(3)], axis=2)
    assert (Cq[:, :, 0] == np.eye(nT, dtype=np.int64)).all()
    assert (Cq >= 0).all() and (Cq == Cq.transpose(1, 0, 2)).all()
    Hs = np.rint(Cm.T @ Gs[:, :, 0].astype(np.float64)).astype(np.int64)
    return Cq, Hs, sidx


def load(case):
    C = W.Case(case)
    terms = json.load(open(os.path.join(HERE, "26_data", "terms_%s.json" % case)))
    types = terms["types"]
    nT = len(types)
    nW = sum(1 for t in types if t["member"])
    cover = terms["cover_type"]
    combos = [{C.parse(s): int(co) for s, co in t["combination"]} for t in types]
    sources = []
    cpath = os.path.join(HERE, "26_data", "canon_%s.json" % case)
    if nT > nW:
        canon = json.load(open(cpath))
        sources = [C.parse(x["source"]) for x in canon["new"]]
        for k, x in enumerate(canon["new"]):
            assert {C.parse(s): int(co) for s, co in x["combination"]} == combos[nW + k]
    assert len(sources) == nT - nW
    srcstate = [C.parse(t["member"]) for t in types[:nW]] + sources
    return C, terms, types, nT, nW, cover, combos, sources, srcstate


def main():
    a = sys.argv[1:]
    case = a[0]
    t0 = time.time()
    C, terms, types, nT, nW, cover, combos, sources, srcstate = load(case)
    log("%s: %d types (%d whole, %d complements), cover %d" % (case, nT, nW, nT - nW, cover))
    Cq, Hs, sidx = combinatorics(case, C, types, nT, combos, srcstate)
    apairs = [(int(i), int(j)) for i, j in zip(*np.nonzero(Cq[:, :, 1]))]
    assert Cq[:, :, 1].max() <= 1
    log("   combinatorial: %d arrow pairs, sum [q^2]C' = %d [%.0fs]" % (len(apairs), int(Cq[:, :, 2].sum()), time.time() - t0))
    if "--assemble" in a:
        return assemble(a, case, C, types, nT, cover, Cq, t0)
    part = (int(a[a.index("--part") + 1]), int(a[a.index("--part") + 2])) if "--part" in a else (0, 1)
    L.init([C.t, C.n], C.fmt(srcstate[cover]))
    ZP = tuple([0] * len(L.PN))
    st = {}

    def S(s):
        if s not in st:
            st[s] = L.state(C.fmt(s))
        return st[s]

    def gdiv(s):
        x = L.idem(S(s))
        for start, (c, k) in KZ.run_positions(s):
            if k > 1:
                x = L.mul(x, KZ.nh_idempotent(S(s), start, k, c))
        assert L.mul(x, x) == x
        return x

    def bq(b):
        bd = L.K.braid_degree(b)
        return int(bd) if isinstance(bd, int) else int(bd.ordinary_grading())

    def lazy_basis(s, t, m):
        brs = []
        for b in KZ.bij_braids(C, s, t, S(s), S(t)):
            bd = bq(b)
            if m < bd or (m - bd) % 2:
                continue
            brs.append((len(b.word()), (m - bd) // 2, str(b.word()), b))
        brs.sort(key=lambda x: x[:3])
        for (_, k, _, b) in brs:
            for combo in combinations_with_replacement(range(len(L.DN)), k):
                de = [0] * len(L.DN)
                for i in combo:
                    de[i] += 1
                yield {(b, tuple(de)): {ZP: QQ(1)}}
    KZ.L = L
    KZ.W = W
    p0file = os.path.join(PARTDIR, "%s_part_0_of_%d.pkl" % (case, part[1]))
    if part[0] > 0 and os.path.exists(p0file):
        # parts k >= 1: the arrows of part 0 (identical computation) instead of recomputing idempotents and arrows
        P0 = pickle.load(open(p0file, "rb"))
        arrow = {tuple(int(x) for x in k.split("->")): L.parse(v) for k, v in P0["arrow_json"].items()}
        assert set(arrow) == set(tuple(x) for x in P0["arrows"]) == set(apairs)
        del P0
        log("arrows of part 0 loaded: %d [%.0fs]" % (len(arrow), time.time() - t0))
        return products(case, part, arrow, {"arrows": sorted(arrow)}, t0)
    g, off, rep = [None] * nT, [0] * nT, [None] * nT
    for T in range(nW):
        s = srcstate[T]
        g[T] = gdiv(s)
        off[T] = W.Nruns(s)
        rep[T] = s
    log("1. whole idempotents over the Laurent ring: %d (with a run of length 3: %d) [%.0fs]" % (
        nW, sum(1 for T in range(nW) if 3 in W.runlens(srcstate[T])), time.time() - t0))

    def span(gl, sl, gr, sr, m, need):
        out, vecs, keys = [], [], {}
        for b in lazy_basis(sl, sr, m):
            z = L.mul(L.mul(gl, b), gr)
            z1 = L.at_one(z)
            if not z1:
                continue
            for k in z1:
                keys.setdefault(k, len(keys))
            vv = [z1.get(k, 0) for k in keys]
            cand = vecs + [vv]
            w = max(len(x) for x in cand)
            Mx = matrix(QQ, [x + [0] * (w - len(x)) for x in cand])
            if Mx.rank() == len(cand):
                vecs.append(vv)
                out.append(z)
                if len(out) == need:
                    break
        return out
    checks = Counter()
    mstat = Counter()
    for k in range(nT - nW):
        U = nW + k
        s = sources[k]
        gs = gdiv(s)
        c = Hs[:, sidx[s]].copy()
        c[U:] = 0
        eps_total = {}
        for T in np.nonzero(c)[0]:
            T = int(T)
            ct = int(c[T])
            A_ = span(g[T], rep[T], gs, s, off[T] - W.Nruns(s), ct)
            B_ = span(gs, s, g[T], rep[T], W.Nruns(s) - off[T], ct)
            assert len(A_) == ct and len(B_) == ct, (U, T, ct, len(A_), len(B_))
            ref = None
            for kk, P in g[T].items():
                if len(P) == 1:
                    ref = kk
                    break
            assert ref is not None
            (p0, c0), = list(g[T][ref].items())
            mono = {}
            for i in range(ct):
                for j in range(ct):
                    z = L.mul(A_[i], B_[j])
                    lam = {tuple(x - y for x, y in zip(p, p0)): cc / c0 for p, cc in z.get(ref, {}).items()}
                    if L.add(z, lmul_poly(g[T], lam), -1):
                        checks["a b not a multiple of g_T"] += 1
                    if len(lam) > 1:
                        checks["lambda not a monomial"] += 1
                    if lam:
                        (pm, cm), = list(lam.items())
                        mono[(i, j)] = (pm, cm)
            # M = D_alpha M_0 D_beta
            M0 = matrix(QQ, ct, ct, {ij: v[1] for ij, v in mono.items()})
            i0 = [j for j in range(ct) if (0, j) in mono]
            j0 = [i for i in range(ct) if (i, 0) in mono]
            if ct == 1:
                alpha, beta = [mono[(0, 0)][0]], [ZP]
            else:
                # solve m_ij = alpha_i + beta_j on the support of M (connected bipartite support assumed; checked)
                alpha, beta = [None] * ct, [None] * ct
                alpha[0] = ZP
                changed = True
                while changed:
                    changed = False
                    for (i, j), (pm, cm) in mono.items():
                        if alpha[i] is not None and beta[j] is None:
                            beta[j] = tuple(x - y for x, y in zip(pm, alpha[i]))
                            changed = True
                        elif beta[j] is not None and alpha[i] is None:
                            alpha[i] = tuple(x - y for x, y in zip(pm, beta[j]))
                            changed = True
                if any(x is None for x in alpha + beta):
                    checks["M support not connected"] += 1
                    alpha = [x or ZP for x in alpha]
                    beta = [x or ZP for x in beta]
            for (i, j), (pm, cm) in mono.items():
                if tuple(x + y for x, y in zip(alpha[i], beta[j])) != pm:
                    checks["M not D M0 D"] += 1
            mstat[ct] += 1
            Mi = M0.inverse()
            for i in range(ct):
                for j in range(ct):
                    if Mi[j, i]:
                        e = L.mul(B_[j], A_[i])
                        e = L.mono_mul(L.scal(e, Mi[j, i]), tuple(-x - y for x, y in zip(beta[j], alpha[i])))
                        eps_total = L.add(eps_total, e)
        gu = L.add(gs, eps_total, -1)
        if L.mul(gu, gu) != gu:
            checks["g_U not idempotent"] += 1
        if L.mul(gu, eps_total) or L.mul(eps_total, gu):
            checks["g_U eps != 0"] += 1
        g[U] = gu
        off[U] = W.Nruns(s)
        rep[U] = s
        if (k + 1) % 20 == 0:
            log("   %d complements [%.0fs]" % (k + 1, time.time() - t0))
        L._PC.clear()
    log("2. complement idempotents over the Laurent ring: %d; multiplicities c_T used %s; failed checks %s [%.0fs]" % (
        nT - nW, dict(mstat), dict(checks), time.time() - t0))
    assert not checks
    # ---------------------------------------------------------------- arrows
    arrow = {}
    bad = []
    for (T1, T2) in apairs:
        m = 1 + off[T1] - off[T2]
        first = None
        for b in lazy_basis(rep[T1], rep[T2], m):
            z = L.mul(L.mul(g[T1], b), g[T2])
            if L.at_one(z):
                first = z
                break
        if len(arrow) % 500 == 0:
            clear_caches()
        L._PC.clear()
        if first is None:
            bad.append((T1, T2))
            continue
        arrow[(T1, T2)] = first
        if len(arrow) % 2000 == 0:
            log("   %d arrows [%.0fs]" % (len(arrow), time.time() - t0))
    log("3. arrows %d of %d pairs (none found at %d) [%.0fs]" % (len(arrow), len(apairs), len(bad), time.time() - t0))
    assert not bad
    out_arrows = defaultdict(list)
    for (T1, T2) in sorted(arrow):
        out_arrows[T1].append(T2)
    dump = dict(arrows=sorted(arrow))
    if part[0] == 0:
        # multidegrees (klrw) of the arrows and of the parameters, for the potential
        e0 = L.K.idempotent(S(srcstate[cover]))
        (bid, _), = list(e0)
        deg0 = e0.degree()
        pdeg = [L.K.term(bid, L.GEN[nm]).degree() - deg0 for nm in L.PN]
        allk = set(k for v in pdeg for k in v.monomial_coefficients()) | set(deg0.monomial_coefficients())
        tdegs = {}
        for x, el in arrow.items():
            ds = set()
            for (b, de), Pp in el.items():
                dg = L.K.term(b, L.dmono(de)).degree()
                for pe in Pp:
                    dd = dg
                    for e, v in zip(pe, pdeg):
                        if e:
                            dd = dd + e * v
                    ds.add(tuple(sorted(dd.monomial_coefficients().items(), key=lambda kv: str(kv[0]))))
            tdegs[x] = ds
            for dd in ds:
                allk |= set(k for k, _ in dd)
        gkeys = sorted(allk, key=str)
        nonhom = sum(1 for v in tdegs.values() if len(v) != 1)
        log("   arrow multidegrees: %d arrows not homogeneous [%.0fs]" % (nonhom, time.time() - t0))
        assert not nonhom
        gk = {k: i for i, k in enumerate(gkeys)}

        def vec_of(dd):
            v = [0] * len(gkeys)
            for k, c_ in dd:
                v[gk[k]] = int(c_)
            return v
        dump["gkeys"] = [str(k) for k in gkeys]
        dump["adeg"] = {x: vec_of(list(v)[0]) for x, v in tdegs.items()}
        dump["pdeg"] = [vec_of(list(v.monomial_coefficients().items())) for v in pdeg]
        dump["arrow_json"] = {"%d->%d" % k: L.terms_json(v) for k, v in arrow.items()}
        dump["g_json"] = [L.terms_json(x) for x in g]
        dump["states"] = [L.json_state(S(r)) for r in rep]
        dump["PN"] = list(L.PN)
        clear_caches()
    return products(case, part, arrow, dump, t0)


def products(case, part, arrow, dump, t0):
    """products of 2-paths over the Laurent ring (this part's share), saved with the part's dump"""
    out_arrows = defaultdict(list)
    for (T1, T2) in sorted(arrow):
        out_arrows[T1].append(T2)
    prod = {}
    npr = 0
    for (T1, T2) in sorted(arrow):
        if T1 % part[1] != part[0]:
            continue
        for T3 in out_arrows[T2]:
            z = L.mul(arrow[(T1, T2)], arrow[(T2, T3)])
            prod[(T1, T2, T3)] = [((tuple(b.word()), de), pe, str(cc)) for (b, de), P in z.items() for pe, cc in P.items()]
            npr += 1
            if npr % 500 == 0:
                clear_caches()
            if npr % 20000 == 0:
                log("   %d products [%.0fs]" % (npr, time.time() - t0))
    dump["products"] = prod
    os.makedirs(PARTDIR, exist_ok=True)
    pickle.dump(dump, open(os.path.join(PARTDIR, "%s_part_%d_of_%d.pkl" % ((case,) + part)), "wb"))
    log("part %d/%d: %d products saved (Laurent) [%.0fs]" % (part[0], part[1], len(prod), time.time() - t0))


def assemble(a, case, C, types, nT, cover, Cq, t0):
    M = int(a[a.index("--assemble") + 1])
    parts = [pickle.load(open(os.path.join(PARTDIR, "%s_part_%d_of_%d.pkl" % (case, k, M)), "rb")) for k in range(M)]
    arrowset = set(tuple(x) for x in parts[0]["arrows"])
    assert all(set(tuple(x) for x in p_["arrows"]) == arrowset for p_ in parts)
    P0 = parts[0]
    nP = len(P0["PN"])
    ZP = tuple([0] * nP)
    kidx = defaultdict(dict)
    prodL = {}           # (T1,T2,T3) -> {key index: {pexp: QQ}}
    prod1 = {}           # at parameters 1: list of (index, QQ)
    for p_ in parts:
        for key, terms in p_["products"].items():
            ki = kidx[(key[0], key[2])]
            z = defaultdict(lambda: defaultdict(lambda: QQ(0)))
            for (kk, pe, cc) in terms:
                if kk not in ki:
                    ki[kk] = len(ki)
                z[ki[kk]][tuple(pe)] += QQ(cc)
            prodL[key] = {k: dict(v) for k, v in z.items()}
            one = defaultdict(lambda: QQ(0))
            for k, v in z.items():
                for pe, cc in v.items():
                    one[k] += cc
            prod1[key] = [(k, c_) for k, c_ in one.items() if c_]
    log("assembled %d parts: %d arrows, %d products [%.0fs]" % (M, len(arrowset), len(prod1), time.time() - t0))
    out_arrows = defaultdict(list)
    for (T1, T2) in sorted(arrowset):
        out_arrows[T1].append(T2)
    pairs2 = defaultdict(list)
    for (T1, T2, T3) in prod1:
        pairs2[(T1, T3)].append(T2)
    nrel = gen_bad = 0
    for (T1, T3), paths in pairs2.items():
        rk = 0
        nk = len(kidx[(T1, T3)])
        if nk:
            Mx = matrix(QQ, len(paths), nk, {(r, c_): cf for r, T2 in enumerate(paths)
                                              for c_, cf in prod1[(T1, T2, T3)]}, sparse=True)
            rk = Mx.rank()
        nrel += len(paths) - rk
        if rk != int(Cq[T1, T3, 2]):
            gen_bad += 1
    gen_missing = sum(1 for T1 in range(nT) for T3 in range(nT) if Cq[T1, T3, 2] and (T1, T3) not in pairs2)
    log("4. 2-paths %d, relations %d; rank (parameters 1) = [q^2]C' at all pairs with paths except %d; pairs with B_2 != 0 "
        "but no 2-path %d; sum dim B_2 = %d [%.0fs]" % (len(prod1), nrel, gen_bad, gen_missing, int(Cq[:, :, 2].sum()),
                                                       time.time() - t0))
    # ---------------------------------------------------------------- Koszul spaces (parameters 1)
    Kz = {0: {cover: [None]}}
    Kz[1] = {T0: [{((T0, cover), 0): QQ(1)}] for T0 in range(nT) if (T0, cover) in arrowset}
    for h in range(2, 80):
        Kh = {}
        prev = Kz[h - 1]
        for T0 in range(nT):
            unk = [((T0, T1), i) for T1 in out_arrows[T0] for i in range(len(prev.get(T1, [])))]
            if not unk:
                continue
            rows = defaultdict(lambda: defaultdict(lambda: QQ(0)))
            for u, ((T0_, T1), i) in enumerate(unk):
                for ((T1_, T2), j), cf in prev[T1][i].items():
                    for kk, cc in prod1[(T0, T1, T2)]:
                        rows[(T2, j, kk)][u] += cf * cc
            if rows:
                Mc = matrix(QQ, len(rows), len(unk), sparse=True)
                for r, (key, rr) in enumerate(rows.items()):
                    for u, cf in rr.items():
                        Mc[r, u] = cf
                ker = Mc.right_kernel().basis()
            else:
                ker = [vector(QQ, [1 if j == u else 0 for j in range(len(unk))]) for u in range(len(unk))]
            sols = [{unk[u]: cf for u, cf in enumerate(v) if cf} for v in ker]
            if sols:
                Kh[T0] = sols
        if not Kh:
            break
        Kz[h] = Kh
    dimsK = {(T, h): len(sols) for h, byT in Kz.items() for T, sols in byT.items()}
    pred = {(T, hh): mlt for T, ty in enumerate(types) for hh, mlt in enumerate(ty["ext"]) if mlt}
    byh = [sum(v for (T, hh), v in dimsK.items() if hh == x) for x in range(max(h for _, h in dimsK) + 1)]
    log("5. Koszul spaces at the cover: total %d; = Ext of (26.6) for all (T, h): %s; by h %s [%.0fs]" % (
        sum(dimsK.values()), dimsK == pred, byh, time.time() - t0))
    # ---------------------------------------------------------------- Laurent monomials by a potential
    Pm = matrix(QQ, P0["pdeg"])
    adegv = {tuple(x): vector(QQ, v) for x, v in P0["adeg"].items()}

    def lattice(vv):
        try:
            sol = Pm.solve_left(vv)
        except ValueError:
            return None
        if all(x_ in QQ and x_.denominator() == 1 for x_ in sol):
            return tuple(int(x_) for x_ in sol)
        return None
    adj = defaultdict(list)
    for (T0, T1) in arrowset:
        adj[T0].append((T1, "out"))
        adj[T1].append((T0, "in"))

    def potential(Qv):
        Dl = {cover: 0 * Qv}
        queue = [cover]
        while queue:
            u = queue.pop(0)
            for v_, kind in adj[u]:
                if v_ in Dl:
                    continue
                Dl[v_] = Dl[u] + Qv - adegv[(u, v_)] if kind == "out" else Dl[u] - Qv + adegv[(v_, u)]
                queue.append(v_)
        mono = {x: lattice(Dl[x[0]] - Dl[x[1]] + Qv - adegv[x]) for x in arrowset}
        return mono, sum(1 for v in mono.values() if v is None)
    best = None
    for qa in sorted(x for x in arrowset if x[1] == cover):
        mono, nonlat = potential(adegv[qa])
        if best is None or nonlat < best[0]:
            best = (nonlat, qa, mono)
        if nonlat == 0:
            break
    nonlat, qa, monoA = best
    log("   potential: Q from the arrow %s into the cover; arrows off the parameter lattice: %d; non-trivial monomials on %d "
        "of %d [%.0fs]" % (qa, nonlat, sum(1 for m in monoA.values() if m and any(m)), len(monoA), time.time() - t0))
    # ---------------------------------------------------------------- complex, d^2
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
                for ((T0_, T1), i), cf in v.items():
                    kcomp[(kid[(T0, h, r)], kid[(T1, h - 1, i)])] = (QQ(cf), (T0, T1))

    def d2(comp):
        outs = defaultdict(list)
        for (a_, b_), v in comp.items():
            outs[a_].append((b_, v))
        badL = bad1 = 0
        for a_ in range(len(ksumm)):
            acc = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: QQ(0))))
            for b_, (c1, ar1) in outs[a_]:
                m1 = monoA[ar1] or ZP
                for c_, (c2_, ar2) in outs[b_]:
                    m2 = monoA[ar2] or ZP
                    for kk, P in prodL[(ar1[0], ar1[1], ar2[1])].items():
                        for pe, cc in P.items():
                            acc[c_][kk][tuple(x + y + z for x, y, z in zip(pe, m1, m2))] += c1 * c2_ * cc
            for c_, z in acc.items():
                nzL = any(cc for P in z.values() for cc in P.values())
                nz1 = any(sum(P.values()) for P in z.values())
                badL += nzL
                bad1 += nz1
        return badL, bad1
    badL, bad1 = d2(kcomp)
    k0 = sorted(kcomp)[len(kcomp) // 3]
    negc = dict(kcomp)
    negc[k0] = (2 * kcomp[k0][0], kcomp[k0][1])
    nL, n1 = d2(negc)
    log("6. Koszul complex: %d summands, %d components; d^2 = 0 over the Laurent ring: %s (non-zero at %d), at parameters 1: "
        "%s (%d); negative control (component %s doubled): non-zero at %d (Laurent), %d (parameters 1) [%.0fs]" % (
            len(ksumm), len(kcomp), badL == 0, badL, bad1 == 0, bad1, k0, nL, n1, time.time() - t0))
    PN = P0["PN"]

    def scaled(js, c_, mono):
        out = []
        for x in js:
            lau = dict(x["laurent"])
            for nm, e in zip(PN, mono or ZP):
                if e:
                    lau[nm] = lau.get(nm, 0) + e
            out.append(dict(x, coeff=str(QQ(x["coeff"]) * c_), laurent={k: v for k, v in lau.items() if v}))
        return out
    kfile = os.path.join(HERE, "26_data", "kosz26L_%s.json.gz" % case)
    with gzip.open(kfile, "wt") as fh:
        json.dump(dict(source="26_koszul4.py (Koszul complex from whole states and complements over Q[params^{+-1}]; "
                              "no brane)", case=case,
                       conventions="klrw: products first-then, dots at the source (left), element = coeff * laurent * "
                                   "dots * braid; a component a -> b is right multiplication P_a -> P_b",
                       summands=[dict(id=kk, type=T, h=h, koszul_index=r, state=P0["states"][T],
                                      idempotent=P0["g_json"][T]) for kk, (T, h, r) in enumerate(ksumm)],
                       differential=[dict(src=s_, tgt=t_, arrow="%s->%s" % (ar[1], ar[0]),
                                          element=scaled(P0["arrow_json"]["%d->%d" % ar], c_, monoA[ar]))
                                     for (s_, t_), (c_, ar) in sorted(kcomp.items())]), fh)
    log("written %s [%.0fs]" % (kfile, time.time() - t0))


if __name__ == "__main__":
    main()
