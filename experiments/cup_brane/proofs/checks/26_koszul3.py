"""
26 -- Task 3 for a block where (W) fails (sl_6 omega_3): the Koszul complex of the cup with the non-monomial types realised
as COMPLEMENTS (Algorithm 26.9), everything at parameters 1 (generic parameters are isomorphic to parameters 1, 21 Remark
1.2; 23_laur products are specialised after every multiplication).  No brane, no brane data.

Types: 26_data/terms_CASE.json (whole members + combinations), 26_data/canon_CASE.json (source state of each new class, in
the order found).  For a new class U with source s: A g_s = P_U (+) (+)_T P_T^{c_T} with all summands in degree 0 and
c_T = [q^0] <b_T, m_s> (combinatorial, Lemma 26.8).  For every T with c_T > 0: bases a_1..a_c of (g_T A g_s) and b_1..b_c of
(g_s A g_T) in the element degrees o_T - o_s, o_s - o_T (balanced degree 0), M = (a_i b_j) in kappa g_T (checked),
eps_T = sum_ij b_j (M^-1)_ji a_i; g_U = g_s - sum_T eps_T (checked: idempotent, orthogonal to the eps_T, and
A g_U has the predicted [q^0]-dimension 1 of g_U A g_U via the trace of g_U on (g_s A g_s)_0 -- see the log).
Then as 26_koszul.py (fast mode): arrows from [q^1] C', products, relations (rank = [q^2] C'), Koszul spaces = Ext of (26.6),
the complex, d^2 = 0, a negative control.

    sage -python 26_koszul3.py CASE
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
W = importlib.import_module("26_whole")
TM = importlib.import_module("26_terms")
KZ = importlib.import_module("26_koszul")
import numpy as np  # noqa: E402
L = KZ.L
from sage.all import QQ, matrix, vector  # noqa: E402

log = L.log


def pitems(v):
    """(index, rational) pairs of a stored product vector"""
    ids, vals = v
    return [(int(i), QQ(int(x)) if not hasattr(x, "denominator") or isinstance(x, (int, np.integer)) else x)
            for i, x in zip(ids, vals)]


PARTDIR = "/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad/koszul3_parts"


def assemble(a, case, types, nT, cover, Cq, t0):
    """second stage of the split run: products from the part files (no klrw product here); relations, Koszul spaces,
    complex, d^2, output"""
    import pickle
    M = int(a[a.index("--assemble") + 1])
    parts = [pickle.load(open(os.path.join(PARTDIR, "%s_part_%d_of_%d.pkl" % (case, k, M)), "rb")) for k in range(M)]
    arrows = sorted(set(tuple(x) for p_ in parts for x in p_["arrows"]))
    kidx = defaultdict(dict)
    prod = {}
    for p_ in parts:
        for key, (ks, vs) in p_["products"].items():
            ki = kidx[(key[0], key[2])]
            ids = []
            for k_ in ks:
                if k_ not in ki:
                    ki[k_] = len(ki)
                ids.append(ki[k_])
            prod[key] = (np.array(ids, dtype=np.int32), [QQ(v) for v in vs])
    log("assembled %d parts: %d arrows, %d products [%.0fs]" % (M, len(arrows), len(prod), time.time() - t0))
    arrow_json = parts[0]["arrow_json"]
    finish(case, types, nT, cover, Cq, t0, set(arrows), prod, kidx, arrow_json, parts[0]["g_json"], parts[0]["states"])


def clear_caches():
    """23_laur's product cache and klrw's unbounded cached methods (braid set: find_state_on_other_side,
    braids_with_left_state_by_right_state; algebra: every cached method)"""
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


def main():
    a = sys.argv[1:]
    case = a[0]
    t0 = time.time()
    C = W.Case(case)
    terms = json.load(open(os.path.join(HERE, "26_data", "terms_%s.json" % case)))
    canon = json.load(open(os.path.join(HERE, "26_data", "canon_%s.json" % case)))
    types = terms["types"]
    nT = len(types)
    nW = sum(1 for t in types if t["member"])
    cover = terms["cover_type"]
    combos = [{C.parse(s): int(co) for s, co in t["combination"]} for t in types]
    sources = [C.parse(x["source"]) for x in canon["new"]]
    assert len(sources) == nT - nW
    for k, x in enumerate(canon["new"]):
        assert {C.parse(s): int(co) for s, co in x["combination"]} == combos[nW + k]
    srcstate = [C.parse(t["member"]) for t in types[:nW]] + sources
    log("%s: %d types (%d whole, %d complements), cover %d" % (case, nT, nW, nT - nW, cover))
    # ---------------------------------------------------------------- combinatorial data: C' in degrees 0..2, c_T(U)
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
    apairs = [(int(i), int(j)) for i, j in zip(*np.nonzero(Cq[:, :, 1]))]
    # multiplicities c_T of the earlier types in A g_source(U): [q^0] <b_T, m_s>
    Hs = np.rint(Cm.T @ Gs[:, :, 0].astype(np.float64)).astype(np.int64)        # (types, states)
    log("   combinatorial: %d arrow pairs, sum [q^2]C' = %d [%.0fs]" % (len(apairs), int(Cq[:, :, 2].sum()), time.time() - t0))
    if "--assemble" in a:
        return assemble(a, case, types, nT, cover, Cq, t0)
    # ---------------------------------------------------------------- algebra at parameters 1
    L.init([C.t, C.n], C.fmt(srcstate[cover]))
    ZP = tuple([0] * len(L.PN))

    def one(x):
        return {k: {ZP: c} for k, c in L.at_one(x).items()}

    def mul(x, y):
        return one(L.mul(x, y))

    def add(x, y, s=1):
        out = defaultdict(lambda: QQ(0))
        for k, P in x.items():
            out[k] += P.get(ZP, 0)
        for k, P in y.items():
            out[k] += s * P.get(ZP, 0)
        return {k: {ZP: c} for k, c in out.items() if c}

    def scal(x, c):
        return {k: {ZP: c * P[ZP]} for k, P in x.items() if c * P[ZP]}
    st = {}

    def S(s):
        if s not in st:
            st[s] = L.state(C.fmt(s))
        return st[s]
    stt = {}

    def gdiv(s):
        x = L.idem(S(s))
        for start, (c, k) in KZ.run_positions(s):
            if k > 1:
                x = L.mul(x, KZ.nh_idempotent(S(s), start, k, c))
        assert L.mul(x, x) == x
        return one(x)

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
    g, off, rep = [None] * nT, [0] * nT, [None] * nT
    for T in range(nW):
        s = srcstate[T]
        g[T] = gdiv(s)
        off[T] = W.Nruns(s)
        rep[T] = s
    log("1. whole idempotents: %d (runs of length 3 among them: %d) [%.0fs]" % (
        nW, sum(1 for T in range(nW) if 3 in W.runlens(srcstate[T])), time.time() - t0))

    def span(gl, sl, gr, sr, m, need):
        """`need` linearly independent elements gl * basis * gr in degree m (at parameters 1), in the canonical order"""
        out, vecs, keys = [], [], {}
        for b in lazy_basis(sl, sr, m):
            z = mul(mul(gl, b), gr)
            if not z:
                continue
            for k in z:
                keys.setdefault(k, len(keys))
            vv = [z.get(k, {ZP: 0})[ZP] if k in z else 0 for k in keys]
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
            # M_ij = a_i b_j = lambda_ij g_T
            ref = next(iter(g[T]))
            Mx = matrix(QQ, ct, ct)
            for i in range(ct):
                for j in range(ct):
                    z = mul(A_[i], B_[j])
                    lam = z.get(ref, {ZP: 0})[ZP] / g[T][ref][ZP]
                    if add(z, scal(g[T], lam), -1):
                        checks["a b not a multiple of g_T"] += 1
                    Mx[i, j] = lam
            Mi = Mx.inverse()
            for i in range(ct):
                for j in range(ct):
                    if Mi[j, i]:
                        eps_total = add(eps_total, scal(mul(B_[j], A_[i]), Mi[j, i]))
        gu = add(gs, eps_total, -1)
        if mul(gu, gu) != gu:
            checks["g_U not idempotent"] += 1
        if mul(gu, eps_total):
            checks["g_U eps != 0"] += 1
        g[U] = gu
        off[U] = W.Nruns(s)
        rep[U] = s
        if (k + 1) % 20 == 0:
            log("   %d complements [%.0fs]" % (k + 1, time.time() - t0))
        L._PC.clear()
    log("2. complement idempotents g_U = g_s - sum eps_T: %d; failed checks %s [%.0fs]" % (
        nT - nW, dict(checks), time.time() - t0))
    assert not checks
    # ---------------------------------------------------------------- arrows
    arrow = {}
    bad = []
    for (T1, T2) in apairs:
        m = 1 + off[T1] - off[T2]
        first = None
        for b in lazy_basis(rep[T1], rep[T2], m):
            z = mul(mul(g[T1], b), g[T2])
            if z:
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
    for (T1, T2) in arrow:
        out_arrows[T1].append(T2)
    # products of 2-paths, stored as sparse coordinate vectors in a basis of terms per (T1, T3) (memory)
    kidx = defaultdict(dict)
    prod = {}
    npr = 0
    part = None
    if "--part" in a:
        part = (int(a[a.index("--part") + 1]), int(a[a.index("--part") + 2]))
    for (T1, T2) in arrow:
        if part and T1 % part[1] != part[0]:
            continue
        for T3 in out_arrows[T2]:
            z = mul(arrow[(T1, T2)], arrow[(T2, T3)])
            ki = kidx[(T1, T3)]
            ids, vals, integral = [], [], True
            for kk, cc in z.items():
                if kk not in ki:
                    ki[kk] = len(ki)
                ids.append(ki[kk])
                vals.append(cc[ZP])
                integral = integral and cc[ZP].denominator() == 1
            if integral:
                prod[(T1, T2, T3)] = (np.array(ids, dtype=np.int32), np.array([int(x) for x in vals], dtype=np.int64))
            else:
                prod[(T1, T2, T3)] = (np.array(ids, dtype=np.int32), list(vals))
            npr += 1
            if npr % 500 == 0:
                clear_caches()
            if npr % 20000 == 0:
                log("   %d products [%.0fs]" % (npr, time.time() - t0))
    L._PC.clear()
    if part:
        import pickle
        inv = {pr: {i: (tuple(k[0].word()), k[1]) for k, i in d_.items()} for pr, d_ in kidx.items()}
        light = {key: ([inv[(key[0], key[2])][int(i)] for i in ids], [str(x) for x in vals]) for key, (ids, vals) in prod.items()}
        os.makedirs(PARTDIR, exist_ok=True)
        dump = dict(products=light, arrows=sorted(arrow))
        if part[0] == 0:
            dump["arrow_json"] = {"%d->%d" % k: L.terms_json(v) for k, v in arrow.items()}
            dump["g_json"] = [L.terms_json(x) for x in g]
            dump["states"] = [L.json_state(S(r)) for r in rep]
        pickle.dump(dump, open(os.path.join(PARTDIR, "%s_part_%d_of_%d.pkl" % ((case,) + part)), "wb"))
        log("part %d/%d: %d products saved [%.0fs]" % (part[0], part[1], len(prod), time.time() - t0))
        return
    arrow_json = {"%d->%d" % k: L.terms_json(v) for k, v in arrow.items()}
    finish(case, types, nT, cover, Cq, t0, set(arrow), prod, kidx, arrow_json, [L.terms_json(x) for x in g],
           [L.json_state(S(r)) for r in rep])


def finish(case, types, nT, cover, Cq, t0, arrowset, prod, kidx, arrow_json, g_json, states):
    out_arrows = defaultdict(list)
    for (T1, T2) in sorted(arrowset):
        out_arrows[T1].append(T2)
    keys2 = {k: v for k, v in kidx.items() if v}
    pairs2 = defaultdict(list)
    for (T1, T2, T3) in prod:
        pairs2[(T1, T3)].append(T2)
    nrel = gen_bad = 0
    for (T1, T3), paths in pairs2.items():
        rk = 0
        nk = len(kidx[(T1, T3)])
        if nk:
            Mx = matrix(QQ, len(paths), nk, {(r, c_): cf for r, T2 in enumerate(paths)
                                              for c_, cf in pitems(prod[(T1, T2, T3)]) if cf}, sparse=True)
            rk = Mx.rank()
        nrel += len(paths) - rk
        if rk != int(Cq[T1, T3, 2]):
            gen_bad += 1
    log("4. 2-paths %d, relations %d; rank = [q^2]C' at all pairs except %d; sum dim B_2 = %d [%.0fs]" % (
        len(prod), nrel, gen_bad, int(Cq[:, :, 2].sum()), time.time() - t0))
    # ---------------------------------------------------------------- Koszul spaces
    nodes = list(range(nT))
    Kz = {0: {cover: [None]}}
    Kz[1] = {T0: [{((T0, cover), 0): QQ(1)}] for T0 in nodes if (T0, cover) in arrowset}
    for h in range(2, 80):
        Kh = {}
        prev = Kz[h - 1]
        for T0 in nodes:
            unk = [((T0, T1), i) for T1 in out_arrows[T0] for i in range(len(prev.get(T1, [])))]
            if not unk:
                continue
            rows = defaultdict(lambda: defaultdict(lambda: QQ(0)))
            for u, ((T0_, T1), i) in enumerate(unk):
                for ((T1_, T2), j), cf in prev[T1][i].items():
                    for kk, cc in pitems(prod[(T0, T1, T2)]):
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
    # ---------------------------------------------------------------- complex and d^2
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
        bad1 = 0
        for a_ in range(len(ksumm)):
            acc = defaultdict(lambda: defaultdict(lambda: QQ(0)))
            for b_, (c1, ar1) in outs[a_]:
                for c_, (c2_, ar2) in outs[b_]:
                    for kk, cc in pitems(prod[(ar1[0], ar1[1], ar2[1])]):
                        acc[c_][kk] += c1 * c2_ * cc
            bad1 += sum(1 for z in acc.values() if any(z.values()))
        return bad1
    b1 = d2(kcomp)
    k0 = sorted(kcomp)[len(kcomp) // 3]
    negc = dict(kcomp)
    negc[k0] = (2 * kcomp[k0][0], kcomp[k0][1])
    n1 = d2(negc)
    log("6. Koszul complex: %d summands, %d components; d^2 = 0 at parameters 1: %s (non-zero at %d); negative control "
        "(component %s doubled): non-zero at %d [%.0fs]" % (len(ksumm), len(kcomp), b1 == 0, b1, k0, n1, time.time() - t0))
    kfile = os.path.join(HERE, "26_data", "kosz26p1_%s.json" % case)

    def scaled(js, c_):
        return [dict(x, coeff=str(QQ(x["coeff"]) * c_)) for x in js]
    # [after R26b] written gzipped (kosz26p1_CASE.json.gz) when above 2 MB, as the repository keeps it; readers use 26_jsonio
    kfile = importlib.import_module("26_jsonio").dump(dict(
                   source="26_koszul3.py (Koszul complex from whole states and complements; parameters 1; no brane)",
                   case=case, parameters="all parameters = 1",
                   conventions="klrw: products first-then, dots at the source (left); a component a -> b is right "
                               "multiplication P_a -> P_b",
                   summands=[dict(id=kk, type=T, h=h, koszul_index=r, state=states[T], idempotent=g_json[T])
                             for kk, (T, h, r) in enumerate(ksumm)],
                   differential=[dict(src=s_, tgt=t_, arrow="%s->%s" % (ar[1], ar[0]),
                                      element=scaled(arrow_json["%d->%d" % ar], c_))
                                 for (s_, t_), (c_, ar) in sorted(kcomp.items())]), kfile)
    log("written %s [%.0fs]" % (kfile, time.time() - t0))


if __name__ == "__main__":
    main()
