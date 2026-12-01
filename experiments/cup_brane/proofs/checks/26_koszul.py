"""
26 -- Task 3: the minimal resolution of the cup as the Koszul complex built from WHOLE STATES only (no brane, no brane data).

Inputs (all brane-free): 26_data/whole_CASE.json (one whole state s_T per type, 26_whole.py), the combinatorial Cartan matrix
(26_terms.Pairing: arrow pairs = the q^1 entries of C'_{TU} = G_{s_T s_U}; dim B_2 = the q^2 entries), the cover = the class of
the heap state W_k w W_k*, and the predicted Ext polynomials (26_data/terms_CASE.json, formula (26.6)).
KLRW products (klrw, read-only, through 23_laur.py, exact over Q[params^{+-1}], evaluated at parameters 1 where stated):
  * g_T = product over the runs of s_T of the divided-power idempotents (k = 2: r_c^{-1} x_i psi_i; k = 3: tried candidates of
    the NH_3 idempotent, accepted only if g^2 = g);
  * alpha_{TU} = g_T psi_w g_U, psi_w the first klrw basis element (fewest crossings, then fewest dots) of the lowest q-degree
    in which g_T (e_s A e_t) g_U is non-zero; that space must be one-dimensional (checked) and its degree 1 + o_T - o_U with
    one offset o per type (checked; o = position of A g_s inside A e_s relative to the balanced centre);
  * products alpha alpha' for all 2-paths; quadratic relations; rank of the products = [q^2] C' (generation in degree 2);
  * Koszul spaces K_h e_cover (first-two-letters recursion, as 23_closedD.py), dims compared with the Ext polynomials;
  * the Koszul complex P_h = (+)_T A g_T (x) (K_h e_cover)_T^*, d = sum alpha (x) a^vee, Laurent monomials from a potential
    (23 Lemma 18.3), d^2 = 0 over the Laurent ring; negative control (one component doubled).
Output: 26_data/kosz26_CASE.json in the format of 23_data/kosz_CASE.json (input of 26_exactK.py).

    sage -python 26_koszul.py CASE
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
import numpy as np  # noqa: E402
L = importlib.import_module("23_laur")
from sage.all import QQ, matrix, vector  # noqa: E402

log = L.log


def main():
    a = sys.argv[1:]
    case = a[0]
    t0 = time.time()
    C = W.Case(case)
    ct = [C.t, C.n]
    d = json.load(open(os.path.join(HERE, "26_data", "whole_%s.json" % case)))
    reps = [C.parse(c["member"]) for c in d["classes"]]
    if "--rule" in a:
        # alternative brane-free choice of the representative inside each class: run-free first, then the most black
        # strands between the reds, then lexicographic (among the class's normal forms that are whole literally)
        rule = a[a.index("--rule") + 1]
        new = []
        for c in d["classes"]:
            cand = [C.parse(x) for x in c["reps"]] + [C.parse(c["member"])]
            cand = [s for s in cand if W.g0(C, s)[0] == 1]
            def nb(s):
                r = [i for i, x in enumerate(s) if x < 0]
                return r[1] - r[0] - 1
            if rule == "between":
                cand.sort(key=lambda s: (len(W.runlens(s)), -nb(s), s))
            elif rule == "r5":
                # round 5's representatives (23_data/kosz_CASE.json), for comparison only
                r5 = set(C.parse(x["state"].replace("V", "")) for x in json.load(open(os.path.join(
                    HERE, "23_data", "kosz_%s.json" % case)))["summands"])
                allw = [s for s in r5 if W.g0(C, s)[0] == 1]
                cls = [s for s in allw if W.min_pair_exponent(C, [s, cand[0]])[0, 1] <= 0]
                cand = cls + cand
            new.append(cand[0])
        reps = new
    nT = len(reps)
    terms = json.load(open(os.path.join(HERE, "26_data", "terms_%s.json" % case)))
    assert terms["ntypes"] == nT, "this script handles cases where every type is whole"
    cover = terms["cover_type"]
    # ---------------------------------------------------------------- combinatorial Cartan matrix in degrees 0..2
    PR = TM.Pairing(C)
    emin, arr = PR.series(reps, reps, 2)
    assert emin == 0
    Cq = arr[:, :, :3]
    assert (Cq[:, :, 0] == np.eye(nT, dtype=np.int64)).all()
    apairs = [(int(i), int(j)) for i, j in zip(*np.nonzero(Cq[:, :, 1]))]
    assert Cq[:, :, 1].max() <= 1
    log("%s: %d types (whole states), %d arrow pairs from [q^1] C', cover type %d" % (case, nT, len(apairs), cover))
    # ---------------------------------------------------------------- algebra and idempotents
    word = C.fmt(reps[cover])
    L.init(ct, word)
    st = [L.state(C.fmt(s)) for s in reps]
    stt = {st[i]: reps[i] for i in range(len(reps))}
    offset = []
    g = []
    for T, s in enumerate(reps):
        S = st[T]
        x = L.idem(S)
        o = 0
        for start, (c, k) in run_positions(s):
            if k == 1:
                continue
            nh = nh_idempotent(S, start, k, c)
            x = L.mul(x, nh)
            o += k * (k - 1) // 2
        assert L.mul(x, x) == x, ("not idempotent", C.fmt(s))
        g.append(x)
        offset.append(o)
    log("1. idempotents g_T: %s (by number of runs); all idempotent over the Laurent ring [%.0fs]" % (
        dict(Counter(len(W.runlens(s)) for s in reps)), time.time() - t0))

    def bq(b):
        bd = L.K.braid_degree(b)
        return int(bd) if isinstance(bd, int) else int(bd.ordinary_grading())
    _bas = {}
    ZP = tuple([0] * len(L.PN))

    def basis(s, t, m):
        key = (s, t, m)
        if key not in _bas:
            outb = []
            for b in bij_braids(C, stt[s], stt[t], s, t):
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
    arrow, adeg, bad_dim, bad_off = {}, {}, [], []
    full = "--fast" not in a

    def lazy_basis(s, t, m):
        """basis elements psi_w x^beta of degree m in the order (crossings, dots, str(word), dot tuple), generated lazily"""
        brs = []
        for b in bij_braids(C, stt[s], stt[t], s, t):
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
                yield (len(b.word()), k, str(b.word()), tuple(de)), {(b, tuple(de)): {ZP: QQ(1)}}
    for (T1, T2) in apairs:
        s1, s2 = st[T1], st[T2]
        m = 1 + offset[T1] - offset[T2]
        if full:
            # validation mode: whole space in degree m (rank must be 1) and degree m - 1 (must vanish)
            lower = sum(1 for b in basis(s1, s2, m - 1) if L.at_one(L.mul(L.mul(g[T1], b), g[T2])))
            vs, first = [], None
            for b in basis(s1, s2, m):
                z = L.mul(L.mul(g[T1], b), g[T2])
                z1 = L.at_one(z)
                if z1:
                    vs.append(z1)
                    if first is None:
                        first = z
            if lower:
                bad_off.append((T1, T2))
            if not vs:
                bad_dim.append((T1, T2, 0))
                continue
            ks = sorted(set(k for z in vs for k in z), key=str)
            rk = matrix(QQ, [[z.get(k, 0) for k in ks] for z in vs]).rank()
            if rk != 1:
                bad_dim.append((T1, T2, rk))
        else:
            # fast mode (large cases): the first basis element in the canonical order with a non-zero sandwich; the space is
            # one-dimensional and nothing lies in lower degree by the combinatorial Cartan matrix ([q^0] C' = 0, [q^1] C' = 1)
            # and the idempotent offsets o_T (validated in the full mode on sl_4 w2, D_4 w1, sl_5 w2)
            first = None
            for key, b in lazy_basis(s1, s2, m):
                z = L.mul(L.mul(g[T1], b), g[T2])
                if L.at_one(z):
                    first = z
                    break
            L._PC.clear()
            if first is None:
                bad_dim.append((T1, T2, 0))
                continue
        arrow[(T1, T2)] = first
        adeg[(T1, T2)] = m
        if len(L._PC) > 300000:
            L._PC.clear()
        if len(arrow) % 500 == 0:
            _bas.clear()
            log("   %d arrows [%.0fs]" % (len(arrow), time.time() - t0))
    log("2. arrows: %d; element degree 1 + o_T - o_U: non-zero there and one-dimensional at all but %d %s; non-zero in a "
        "lower degree at %d [%.0fs]" % (len(arrow), len(bad_dim), bad_dim[:3], len(bad_off), time.time() - t0))
    assert not bad_dim and not bad_off
    out_arrows = defaultdict(list)
    for (T1, T2) in arrow:
        out_arrows[T1].append(T2)
    # ---------------------------------------------------------------- products, relations, generation in degree 2
    prod, prodL = {}, {}
    for (T1, T2) in arrow:
        for T3 in out_arrows[T2]:
            zl = L.mul(arrow[(T1, T2)], arrow[(T2, T3)])
            prodL[(T1, T2, T3)] = zl
            prod[(T1, T2, T3)] = L.at_one(zl)
            if len(L._PC) > 300000:
                L._PC.clear()
    log("   %d products of 2-paths [%.0fs]" % (len(prod), time.time() - t0))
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
    pairs2 = defaultdict(list)
    for (T1, T2, T3) in prod:
        pairs2[(T1, T3)].append(T2)
    nrel = 0
    gen_bad = 0
    for (T1, T3), paths in pairs2.items():
        if (T1, T3) in keys2:
            Mx = matrix(QQ, [pvec(T1, T2, T3) for T2 in paths])
            rk = Mx.rank()
        else:
            rk = 0
        nrel += len(paths) - rk
        if rk != int(Cq[T1, T3, 2]):
            gen_bad += 1
    nb2 = int(Cq[:, :, 2].sum())
    gen_missing = sum(1 for T1 in range(nT) for T3 in range(nT) if Cq[T1, T3, 2] and (T1, T3) not in pairs2)
    log("3. 2-paths %d, quadratic relations %d; rank of the products = [q^2]C' (dim B_2) at all pairs with paths except %d; "
        "pairs with B_2 != 0 but no 2-path: %d; sum dim B_2 = %d, sum of ranks = %d [%.0fs]" % (
            len(prod), nrel, gen_bad, gen_missing, nb2, len(prod) - nrel, time.time() - t0))
    # ---------------------------------------------------------------- Koszul spaces at the cover
    nodes = list(range(nT))
    Kz = {0: {cover: [None]}}
    Kz[1] = {T0: [{((T0, cover), 0): QQ(1)}] for T0 in nodes if (T0, cover) in arrow}
    for h in range(2, 80):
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
        log("   K_%d: %d [%.0fs]" % (h, sum(len(v) for v in Kh.values()), time.time() - t0))
    dimsK = {(T, h): len(sols) for h, byT in Kz.items() for T, sols in byT.items()}
    pred = {}
    for T, ty in enumerate(terms["types"]):
        for hh, mlt in enumerate(ty["ext"]):
            if mlt:
                pred[(T, hh)] = mlt
    log("4. Koszul spaces at the cover: total %d; = the Ext polynomials of (26.6) for all (T, h): %s; by h %s [%.0fs]" % (
        sum(dimsK.values()), dimsK == pred, [sum(v for (T, hh), v in dimsK.items() if hh == x) for x in range(max(h for _, h in dimsK) + 1)],
        time.time() - t0))
    # ---------------------------------------------------------------- Laurent monomials by homogeneity (potential)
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
    # Q (the multidegree step per homological degree): the degree of an arrow into the cover, chosen so that the potential
    # exists if possible (first try every arrow into the cover; they need not agree modulo the parameter lattice)
    qcands = [x for x in arrow if x[1] == cover]
    best = None
    for qa in qcands:
        Qv = adegv[qa]
        Dl = {cover: 0 * Qv}
        qq = [cover]
        while qq:
            u = qq.pop(0)
            for (T0, T1) in arrow:
                if T0 == u and T1 not in Dl:
                    Dl[T1] = Dl[T0] + Qv - adegv[(T0, T1)]
                    qq.append(T1)
                if T1 == u and T0 not in Dl:
                    Dl[T0] = Dl[T1] - Qv + adegv[(T0, T1)]
                    qq.append(T0)
        off = 0
        for (T0, T1) in arrow:
            vv = Dl[T0] - Dl[T1] + Qv - adegv[(T0, T1)]
            try:
                sol = Pm.solve_left(vv)
                if not all(x_ in QQ and x_.denominator() == 1 for x_ in sol):
                    off += 1
            except ValueError:
                off += 1
        if best is None or off < best[0]:
            best = (off, qa)
        if off == 0:
            break
    qa = best[1]
    log("   Q from the arrow %s into the cover (%d candidates tried; fewest off-lattice arrows %d)" % (
        qa, len(qcands), best[0]))
    Qv = adegv[qa]
    Dlt = {cover: 0 * Qv}
    queue = [cover]
    adj = defaultdict(list)
    for (T0, T1) in arrow:
        adj[T0].append((T1, "out"))
        adj[T1].append((T0, "in"))
    while queue:
        u = queue.pop(0)
        for v_, kind in adj[u]:
            if v_ in Dlt:
                continue
            if kind == "out":
                Dlt[v_] = Dlt[u] + Qv - adegv[(u, v_)]
            else:
                Dlt[v_] = Dlt[u] - Qv + adegv[(v_, u)]
            queue.append(v_)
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
    log("   Laurent monomials by a potential: %d arrows not in the parameter lattice; non-trivial on %d of %d" % (
        nonlat, sum(1 for m in monoA.values() if m and any(m)), len(monoA)))
    # ---------------------------------------------------------------- the complex, d^2 = 0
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

    def d2(comp):
        outs = defaultdict(list)
        for (a_, b_), v in comp.items():
            outs[a_].append((b_, v))
        badL = bad1 = 0
        for a_ in range(len(ksumm)):
            acc = defaultdict(dict)
            for b_, (c1, ar1) in outs[a_]:
                for c_, (c2_, ar2) in outs[b_]:
                    z = L.mono_mul(L.scal(prodL[(ar1[0], ar1[1], ar2[1])], c1 * c2_),
                                   tuple(x + y for x, y in zip(monoA[ar1] or ZP, monoA[ar2] or ZP)))
                    acc[c_] = L.add(acc[c_], z) if acc[c_] else z
            badL += sum(1 for z in acc.values() if z)
            bad1 += sum(1 for z in acc.values() if L.at_one(z))
        return badL, bad1
    badL, bad1 = d2(kcomp)
    log("5. Koszul complex: %d summands, %d components; d^2 = 0 over the Laurent ring: %s (non-zero at %d), at parameters 1: "
        "%s (%d) [%.0fs]" % (len(ksumm), len(kcomp), badL == 0, badL, bad1 == 0, bad1, time.time() - t0))
    k0 = sorted(kcomp)[len(kcomp) // 3]
    negc = dict(kcomp)
    negc[k0] = (2 * kcomp[k0][0], kcomp[k0][1])
    nL, n1 = d2(negc)
    log("   negative control (component %s doubled): d^2 non-zero at %d targets (Laurent), %d (parameters 1)" % (k0, nL, n1))
    kfile = os.path.join(HERE, "26_data", "kosz26_%s.json" % case)
    # [after R26b] written gzipped (kosz26_CASE.json.gz) when above 2 MB, as the repository keeps it; readers use 26_jsonio
    kfile = importlib.import_module("26_jsonio").dump(dict(source="26_koszul.py (Koszul complex B (x) K_. e_cover from whole states; no brane)", case=case,
                   conventions="klrw: products first-then, dots at the source (left), element = coeff * laurent * dots * "
                               "braid; a component a -> b is right multiplication P_a -> P_b",
                   summands=[dict(id=k, type=T, h=h, koszul_index=r, state=L.json_state(st[T]),
                                  idempotent=L.terms_json(g[T])) for k, (T, h, r) in enumerate(ksumm)],
                   differential=[dict(src=s_, tgt=t_, arrow="%s->%s" % (ar[1], ar[0]),
                                      element=L.terms_json(L.mono_mul(L.scal(arrow[ar], c_), monoA[ar] or ZP)))
                                 for (s_, t_), (c_, ar) in sorted(kcomp.items())]), kfile)
    log("written %s [%.0fs]" % (kfile, time.time() - t0))


def canon_word(pi):
    """klrw's canonical reduced word (KLRWBraid._braids_with_left_state_iter_): strand j (1-based, left state) is added at
    the right end and moved left past the earlier strands with larger target position"""
    w = []
    for j in range(1, len(pi) + 1):
        m = sum(1 for i in range(1, j) if pi[i - 1] > pi[j - 1])
        w += list(range(j - 1, j - 1 - m, -1))
    return tuple(w)


_BR = {}


def bij_braids(C, s, t, S, T):
    """the klrw basis braids s -> t, built from the colour-preserving bijections (checked equal to
    KLRWBraid.braids_by_states on 200 random D_4 pairs; avoids klrw's cache of ALL braids with a given left state)"""
    key = (s, t)
    if key not in _BR:
        out = []
        for w in W.bijections(C, s, t):
            out.append(L.K.KLRWBraid._element_constructor_(state=T, word=canon_word([x + 1 for x in w])))
        _BR[key] = out
        if len(_BR) > 20000:
            _BR.clear()
    return _BR[key]


def run_positions(s):
    out, i = [], 0
    for (c, k) in W.runs(s):
        out.append((i + 1, (c, k)))       # 1-based start position
        i += k
    return out


def nh_idempotent(S, start, k, c):
    """divided-power idempotent of NH_k on the run at 1-based positions start .. start+k-1 (dots at the left state, then
    crossings; r_c^{-k(k-1)/2} absorbed).  k = 2: r^-1 x_i psi_i (23 section 18.2).  k = 3: the first of a few candidate
    normalisations that is an idempotent (checked by the caller)."""
    rexp = {"r_%d" % c: -(k * (k - 1) // 2)}
    if k == 2:
        nh = L.mul(L.dot(S, start), L.braid(S, (start,)))
        return L.mono_mul(nh, L.mono(rexp))
    if k == 3:
        i = start
        cands = []
        for dots in ((i, i, i + 1), (i + 1, i + 2, i + 2), (i, i + 1, i + 1)):
            for wd in ((i, i + 1, i), (i + 1, i, i + 1)):
                x = L.idem(S)
                for p_ in dots:
                    x = L.mul(x, L.dot(S, p_))
                x = L.mul(x, L.braid(S, wd))
                x = L.mono_mul(x, L.mono(rexp))
                cands.append(x)
        for x in cands:
            if L.mul(x, x) == x:
                return x
        raise AssertionError("no NH_3 idempotent among the candidates")
    raise NotImplementedError("runs of length %d" % k)


if __name__ == "__main__":
    main()
