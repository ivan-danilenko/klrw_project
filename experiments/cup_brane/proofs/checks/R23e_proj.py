"""
R23e (referee of 23, round 5) -- independent KLRW check of rule (1) and of the arrow claim (23 sections 18.2-18.3),
using only klrw products (no characters, no Cartan matrix, no 23_laur / 23_closedD code).

    sage -python R23e_proj.py CASE [--count] [--maxreg R]        CASE in A3_w2, D4_w1, A4_w2

Input: ONLY the representative states s_T and their component labels from 23_data/closedD_CASE.json (field "types":
state; the stored idempotent and offset are only compared, not used).  I rebuild g_T myself:
    n_T = prod over the runs (i, i+1) of equal adjacent black colours of  x_i psi_i  (dot on the LEFT strand of the run,
          at the left state, then the crossing; klrw products "first a, then b"),   g_T = r^{-#runs} n_T.
Checks, at parameters 1 over Q for the dimensions (n_T differs from g_T by a non-zero scalar there):
  (1) n_T n_T = r^{#runs} n_T symbolically (parameters as polynomial variables), i.e. g_T is an idempotent;
      the stored idempotent equals g_T (at parameters 1);
  (2) with c_T := number of runs of s_T (23's claimed offset), for EVERY ordered pair (T, T') and every q-degree
      m <= R + c_T - c_T' (regraded degree <= R, default R = 1): dim (n_T A n_T')_m, computed as the rank of
      { n_T * (b x^a) * n_T' : b x^a a klrw basis element of (e_s A e_s')_m } (basis theorem: braids times dot monomials).
      Expected (positivity + one offset per type): regraded degree < 0: 0; regraded 0: 1 if T = T', else 0;
      regraded 1: the arrows.  So: g_T A g_T is local (Ag_T indecomposable), no two Ag_T are isomorphic in any shift,
      and with #types = #simples of the weight space (Webster's count, 23 section 10) the Ag_T are ALL the
      indecomposable projectives up to shift.
  (3) the pairs with dim 1 in regraded degree 1 against the 23 arrow list (closedD "arrows"), and the stored arrow
      element: non-zero at parameters 1, in that one-dimensional space, = n_T psi_w n_T' with psi_w = "basis_braid".
--count: only the number of (pair, degree) spaces to compute (combinatorial prefilter).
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
from sage.all import QQ, matrix  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


CT = {"A3_w2": ["A", 3], "D4_w1": ["D", 4], "A4_w2": ["A", 4]}


def runs(s):
    t = s.split()
    out, i = [], 0
    while i < len(t) - 1:
        if t[i][0] != "W" and t[i] == t[i + 1]:
            out.append((i + 1, int(t[i])))   # 1-based left position, colour
            i += 2
        else:
            i += 1
    return out


def main():
    a = sys.argv[1:]
    case = a[0]
    R = int(a[a.index("--maxreg") + 1]) if "--maxreg" in a else 1
    d = json.load(open(os.path.join(HERE, "23_data", "closedD_%s.json" % case)))
    types = d["types"]
    names = sorted(types)
    s_of = {n: types[n]["state"] for n in names}
    A = Alg(CT[case], s_of[names[0]], base=QQ)
    K, D = A.K, A.D
    GN = [str(x) for x in D.gens()]
    DN = [n for n in GN if n.startswith("x_")]
    DIDX = [GN.index(n) for n in DN]
    GEN = dict(zip(GN, D.gens()))
    log("%s: %d types; generators of the base ring: %s" % (case, len(names), GN))
    c_of = {n: len(runs(s_of[n])) for n in names}
    bad_off = [n for n in names if c_of[n] != types[n]["offset"]]
    log("claimed offsets: c_T = number of runs of s_T; differs from the stored 'offset' at %d types; runs %s" % (
        len(bad_off), dict(Counter(c_of.values()))))
    st = {n: A.state(s_of[n]) for n in names}

    def bq(b):
        bd = K.braid_degree(b)
        return int(bd) if isinstance(bd, int) else int(bd.ordinary_grading())
    BR = {}
    DG = {}

    def braids(n1, n2):
        key = (n1, n2)
        if key not in BR:
            BR[key] = [(b, bq(b)) for b in K.KLRWBraid.braids_by_states(st[n1], st[n2])]
        return BR[key]

    def bdegs(n1, n2):
        # degrees only (memory: the braids themselves are cached only for the pairs that are computed)
        key = (n1, n2)
        if key not in DG:
            DG[key] = sorted(set(bq(b) for b in K.KLRWBraid.braids_by_states(st[n1], st[n2])))
        return DG[key]
    # ------------------------------------------------------------------ prefilter
    todo = []
    for n1 in names:
        for n2 in names:
            top = R + c_of[n1] - c_of[n2]
            degs = bdegs(n1, n2)
            ms = sorted(set(m for m in range(min(degs), top + 1) if any(m >= dg and (m - dg) % 2 == 0 for dg in degs)))
            for m in ms:
                todo.append((n1, n2, m))
    log("prefilter: %d (pair, degree) spaces with regraded degree <= %d to compute (%d pairs)" % (
        len(todo), R, len(set((x, y) for x, y, _ in todo))))
    if "--count" in a:
        return
    # ------------------------------------------------------------------ (1) idempotents
    nT = {}
    rr = {}
    badid = 0
    for n in names:
        x = A.e(s_of[n])
        S = s_of[n]
        rm = D.one()
        for (i, c) in runs(S):
            x = x * (A.dot(S, i) * A.x(S, i))
            rm = rm * A.r(c)
        nT[n] = x
        rr[n] = rm
        if x * x != rm * x:
            badid += 1
    log("(1) n_T n_T = r^{runs} n_T (parameters symbolic): failures %d of %d" % (badid, len(names)))
    if "--neg" in a:
        # negative controls: (i) the first two divided types use e_s instead of the divided-power idempotent;
        # (ii) the first ordinary type gets offset c_T = 1 instead of 0
        dv = [n for n in names if c_of[n] > 0][:2]
        for n in dv:
            nT[n] = A.e(s_of[n])
        on = [n for n in names if c_of[n] == 0][0]
        c_of[on] = 1
        log("NEGATIVE CONTROL: e_s instead of g_T for %s; offset of %s set to 1" % (dv, on))
        todo = [(x, y, m) for (x, y, m) in todo if x in dv or y in dv or x == on or y == on]
        extra = []
        for n2 in names:
            for (x, y) in ((on, n2), (n2, on)):
                top = R + c_of[x] - c_of[y]
                degs = bdegs(x, y)
                for m in range(min(degs), top + 1):
                    if any(m >= dg and (m - dg) % 2 == 0 for dg in degs) and (x, y, m) not in todo:
                        extra.append((x, y, m))
        todo = todo + extra
        for n in dv:
            c_of[n] = c_of[n]

    def at1(el):
        out = defaultdict(lambda: QQ(0))
        for b, poly in el:
            for e, c in poly.dict().items():
                out[(b, tuple(e[i] for i in DIDX))] += c
        return {k: v for k, v in out.items() if v}

    def parse(terms):
        tot = None
        for t in terms:
            b = K.KLRWBraid._element_constructor_(A.state(t["right_state"].replace("V", "")), tuple(t["word"]))
            mono = D.one()
            for nm, e in t["dots"].items():
                mono *= GEN[nm] ** int(e)
            z = K.term(b, QQ(t["coeff"]) * mono)
            tot = z if tot is None else tot + z
        return tot
    badst = 0
    for n in names:
        g1 = at1(parse(types[n]["idempotent"]))
        if g1 != at1(nT[n]):
            badst += 1
    log("    stored idempotent = my g_T at parameters 1 (up to the r-factor): failures %d" % badst)
    # ------------------------------------------------------------------ (2) spaces

    def dmono(de):
        m = D.one()
        for nm, e in zip(DN, de):
            if e:
                m *= GEN[nm] ** e
        return m

    def span(n1, n2, m):
        out = []
        for b, dg in braids(n1, n2):
            if m < dg or (m - dg) % 2:
                continue
            k = (m - dg) // 2
            for combo in combinations_with_replacement(range(len(DN)), k):
                de = [0] * len(DN)
                for i in combo:
                    de[i] += 1
                out.append(K.term(b, dmono(de)))
        return out

    def rank_of(ds):
        ks = sorted(set(k for z in ds for k in z), key=str)
        if not ks:
            return 0
        return matrix(QQ, [[z.get(k, 0) for k in ks] for z in ds]).rank()
    dims = {}
    t2 = time.time()
    plain = 0
    for j, (n1, n2, m) in enumerate(todo):
        ys = span(n1, n2, m)
        if c_of[n1] == 0 and c_of[n2] == 0:
            dims[(n1, n2, m)] = len(ys)          # e_s A e_t: the basis theorem itself
            plain += 1
            continue
        vs = []
        for y in ys:
            z = nT[n1] * y * nT[n2]
            if z != 0:
                z1 = at1(z)
                if z1:
                    vs.append(z1)
        dims[(n1, n2, m)] = rank_of(vs)
        if j % 2000 == 0:
            log("   %d / %d spaces [%.0fs]" % (j, len(todo), time.time() - t2))
    log("(2) %d spaces computed (%d between two ordinary states: basis count) [%.0fs]" % (len(dims), plain, time.time() - t2))
    viol = Counter()
    loops = []
    reg1 = {}
    plainset = set(n for n in names if c_of[n] == 0 and nT[n] == A.e(s_of[n]))
    for (n1, n2, m), dm in dims.items():
        rg = m - c_of[n1] + c_of[n2]
        if rg < 0 and dm:
            viol["negative regraded degree, %s" % ("T = T'" if n1 == n2 else "T != T'")] += 1
        if rg == 0:
            if n1 == n2 and dm != 1:
                viol["End_0 != Q"] += 1
            if n1 != n2 and dm:
                viol["regraded degree 0 between different types"] += 1
        if rg == 1:
            if n1 == n2 and dm:
                loops.append((n1, dm))
            elif dm:
                reg1[(n1, n2)] = dm
    for n in names:
        if (n, n, c_of[n] - c_of[n]) not in dims:
            viol["(g A g)_0 not computed"] += 1
    log("    positivity violations (regraded degree <= 0): %s" % (dict(viol) if viol else "none"))
    log("    regraded degree 1: loops %d %s; pairs T != T' with a non-zero space %d; dims %s" % (
        len(loops), loops[:3], len(reg1), dict(Counter(reg1.values()))))
    # ------------------------------------------------------------------ (3) against 23's arrows
    arr = d["arrows"]
    theirs = set((v["klrw_from"], v["klrw_to"]) for v in arr.values())
    mine = set(reg1)
    log("(3) arrow pairs: mine %d, 23's %d, common %d, only mine %d, only 23 %d" % (
        len(mine), len(theirs), len(mine & theirs), len(mine - theirs), len(theirs - mine)))
    bada = Counter()
    for v in arr.values():
        n1, n2 = v["klrw_from"], v["klrw_to"]
        el = parse(v["element"])
        e1 = at1(el)
        if not e1:
            bada["stored element zero at 1"] += 1
            continue
        mine_el = nT[n1] * A.word(s_of[n1], tuple(v["basis_braid"])) * nT[n2]
        m1 = at1(mine_el)
        if not m1:
            bada["n psi_w n' zero"] += 1
            continue
        if rank_of([e1, m1]) != 1:
            bada["stored element not proportional to n_T psi_w n_T'"] += 1
        degs = set(bq(b) + 2 * sum(de) for (b, de) in m1)
        if degs != {1 + c_of[n1] - c_of[n2]}:
            bada["degree != 1 + c_T - c_T'"] += 1
        if v["degree"] != 1 + c_of[n1] - c_of[n2]:
            bada["stored degree != 1 + c_T - c_T'"] += 1
    log("    stored arrow elements: problems %s (of %d)" % (dict(bada) if bada else "none", len(arr)))
    if R >= 2:
        # (4) regraded degree 2 against F21c (Lemma 12.1(e): dim B'_2(T, U) = X2gen(T, U) + #colours * delta_TU), labels of
        # F21c's types by 23_chars.label_types (fixed set + Ext; input mapping only)
        import importlib
        CH = importlib.import_module("23_chars")
        cfg = CH.CASES[case]
        spath = os.path.join(HERE, cfg["states"])
        ftypes, _ = CH.FP.load_top(os.path.join(HERE, cfg["top"]), spath)
        wt, kof = CH.weights(spath)
        fn = CH.label_types(ftypes, wt, kof, list(CH.components(cfg["ct"])))
        pos = json.load(open(os.path.join(HERE, "F21c_data", "pos_top_%s.json" % case)))
        x2 = defaultdict(int)
        for (T, U, k) in pos["regraded_X2gen"]:
            x2[(fn[T], fn[U])] += k
        ncol = len(set(x for x in s_of[names[0]].split() if x[0] != "W"))
        cmp = Counter()
        for n1 in names:
            for n2 in names:
                m = 2 + c_of[n1] - c_of[n2]
                mine2 = dims.get((n1, n2, m), 0)
                pred = x2.get((n1, n2), 0) + (ncol if n1 == n2 else 0)
                cmp["equal" if mine2 == pred else "DIFFERENT"] += 1
                if mine2:
                    cmp["non-zero"] += 1
        log("(4) regraded degree 2, all %d ordered pairs: KLRW dim vs F21c's X2gen + %d delta: %s" % (
            len(names) ** 2, ncol, dict(cmp)))
    json.dump(dict(case=case, R=R, dims=[[n1, n2, m, dm] for (n1, n2, m), dm in dims.items() if dm]),
              open(os.path.join(HERE, "R23e_logs", "proj_%s_R%d.json" % (case, R)), "w"))
    log("done")


if __name__ == "__main__":
    main()
