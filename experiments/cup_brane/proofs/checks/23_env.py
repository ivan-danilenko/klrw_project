"""
23, round 2 -- minimal models of the SINGLE envelopes S_J of a stored cup brane, type by type, compared with the
prediction P1 of 23 section 9.2:  sum_h dim Ext^h(Delta_J, L_T) t^h = t^{N-|J|} eta_{K_T, p_J}(t).

    sage -python 23_env.py 15_data/brane_CASE.json A|D N [--seed S] [--p P] [--json OUT]

Method: 21_top.run (imported unchanged: primitive idempotents of every vertex state, types by the pairing test, the top
complex T = P (x)_A A/J of the WHOLE brane, entries between summands of equal type and position).  The top complex of the
envelope S_J (its vertices, its internal components) is the restriction of that of the brane to the summands of the vertices
of S_J (entries are computed component by component), so the minimal model of S_J has, at (T, a, h), multiplicity
#summands - rank_h - rank_{h+1} of the restricted blocks.  Types are matched to the model components (23_hyp.py) by
(fixed-point set = envelope set, cup Ext polynomial), as in 23_match2.py / 23_modelD.py.
"""
import os
import sys
import json
import ast
import time
import importlib
import importlib.util
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TOP = importlib.import_module("21_top")
FX = importlib.import_module("23_fixed")
spec = importlib.util.spec_from_file_location("hyp", os.path.join(HERE, "23_hyp.py"))
HY = importlib.util.module_from_spec(spec)
spec.loader.exec_module(HY)
log = TOP.log
from sage.all import matrix  # noqa: E402


def main():
    path, kind, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    a = sys.argv
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 11
    p = int(a[a.index("--p") + 1]) if "--p" in a else 2147483629
    t0 = time.time()
    R = TOP.run(path, seed=seed, p=p)
    F = R["Lx"].F
    blocks, entries, result, shift = R["blocks"], R["entries"], R["result"], R["shift"]
    br = json.load(open(path))
    ct = ast.literal_eval(br["cartan"]) if isinstance(br["cartan"], str) else br["cartan"]
    elements = dict(ast.literal_eval(br["elements"]) if isinstance(br["elements"], str) else br["elements"])
    ideals = ast.literal_eval(br["ideals"]) if isinstance(br["ideals"], str) else br["ideals"]
    wt = {int(k): FX.wlabel(FX.weight_of_ideal(ct, int(br["kL"]), [elements[q] for q in J]), ct) for k, J in ideals.items()}
    lev = {int(k): len(J) for k, J in ideals.items()}
    log("envelopes -> fixed points, |J|: %s" % {k: (wt[k], lev[k]) for k in sorted(wt)})
    # minimal model of each envelope, per (T, a)
    env_mult = defaultdict(lambda: defaultdict(Counter))     # k -> T -> Counter{(h, a): mult}
    env_in = defaultdict(Counter)                             # k -> T -> summands of S_k before minimising
    for (T, apos), byh in blocks.items():
        ks = set(v[0] for hh in byh for (v, i) in byh[hh])
        for k in ks:
            sub = {hh: [x for x in lst if x[0][0] == k] for hh, lst in byh.items()}
            sub = {hh: lst for hh, lst in sub.items() if lst}
            rk = {}
            for hh in sub:
                src, tgt = sub[hh], sub.get(hh - 1, [])
                if not tgt:
                    continue
                si = {x: q for q, x in enumerate(src)}
                ti = {x: q for q, x in enumerate(tgt)}
                Mt = matrix(F, len(src), len(tgt))
                for (x, y), lam in entries[(T, apos)].items():
                    if x in si and y in ti:
                        Mt[si[x], ti[y]] += lam
                rk[hh] = Mt.rank()
            for hh, lst in sub.items():
                mlt = len(lst) - rk.get(hh, 0) - rk.get(hh + 1, 0)
                assert mlt >= 0
                env_in[k][T] += len(lst)
                if mlt:
                    env_mult[k][T][(hh, apos)] += mlt
    # cup data per type
    cupmult = defaultdict(Counter)
    for (T, apos), c in result.items():
        for hh, m in c.items():
            cupmult[T][hh] += m
    envset = defaultdict(set)
    for v in R["verts"]:
        for (_, T, apos) in R["summ"][v]:
            envset[T].add(v[0])
    # model
    comps, N = HY.gr_A(n) if kind == "A" else HY.gr_D(n)
    bykey = defaultdict(list)
    for ci, c in enumerate(comps):
        bykey[(tuple(sorted(c["per"])), c["codim"], tuple(c["ip"]))].append(ci)
    match = {}
    unmatched = []
    for T in sorted(cupmult):
        c = cupmult[T]
        h0 = min(c)
        co = [0] * ((max(c) - h0) // 2 + 1)
        for hh, m in c.items():
            co[(hh - h0) // 2] += m
        key = (tuple(sorted(wt[k] for k in envset[T])), h0, tuple(co))
        cand = bykey.get(key, [])
        if len(cand) == 1:
            match[T] = cand[0]
        else:
            unmatched.append((T, key, cand))
    log("types %d, matched to model components (fixed set + cup Ext) %d, unmatched/ambiguous %d %s" % (
        len(cupmult), len(match), len(unmatched), unmatched[:5]))
    # comparison with P1
    good = bad = 0
    nonlin = 0
    tot_env = 0
    rows = []
    for k in sorted(wt):
        pk, Jk = wt[k], lev[k]
        comp_k = {}
        for T, cnt in env_mult[k].items():
            pol = Counter()
            for (hh, apos), m in cnt.items():
                if apos - hh != shift[T]:
                    nonlin += 1
                pol[hh - Jk] += m
            comp_k[T] = pol
        tot_k = sum(sum(pol.values()) for pol in comp_k.values())
        tot_env += tot_k
        # predicted
        pred_k = {}
        for T, ci in match.items():
            if pk in comps[ci]["per"]:
                Jp, eta = comps[ci]["per"][pk]
                assert Jp == Jk, (pk, Jp, Jk)
                pred_k[T] = HY.lmul(HY.mono(N - Jk), eta)
        mism = []
        for T in set(comp_k) | set(pred_k):
            c1 = Counter({e: v for e, v in comp_k.get(T, {}).items() if v})
            c2 = Counter(pred_k.get(T, {}))
            if c1 == c2:
                good += 1
            else:
                bad += 1
                mism.append((T, HY.fmt(c1), HY.fmt(c2)))
        byh = Counter()
        for pol in comp_k.values():
            for e, v in pol.items():
                byh[e] += v
        log("  S_%d (p = %s, |J| = %d): brane summands %d -> minimal %d (types %d); by h %s; P1 mismatches %d %s" % (
            k, pk, Jk, sum(env_in[k].values()), tot_k, len(comp_k), [byh[h] for h in range(max(byh) + 1)] if byh else [],
            len(mism), mism[:6]))
        rows.append(dict(k=k, p=pk, J=Jk, minimal=tot_k, by_h=[byh[h] for h in range(max(byh) + 1)] if byh else [],
                         types={str(T): sorted(pol.items()) for T, pol in comp_k.items()},
                         mismatches=[list(m) for m in mism]))
    cup_tot = sum(sum(c.values()) for c in cupmult.values())
    log("P1 per (type, envelope): %d agree, %d disagree; summands at a position a - h != s_T inside an envelope: %d" % (
        good, bad, nonlin))
    log("P1': sum over envelopes of the minimal models = %d, cup minimal resolution = %d (%s)" % (
        tot_env, cup_tot, "no cancellation between envelopes" if tot_env == cup_tot else "DIFFERENT"))
    # P1' type by type: sum_J t^{|J|} Ext(Delta_J, L_T) = Ext(L, L_T)
    bad2 = 0
    for T in cupmult:
        s = Counter()
        for k in wt:
            for (hh, apos), m in env_mult[k].get(T, {}).items():
                s[hh] += m
        if s != Counter({hh: m for hh, m in cupmult[T].items() if m}):
            bad2 += 1
    log("P1' type by type: %d types with sum_J t^|J| Ext(Delta_J, L_T) != Ext(L, L_T)" % bad2)
    if "--json" in a:
        json.dump(dict(file=os.path.basename(path), seed=seed, p=p, rows=rows, good=good, bad=bad), open(a[a.index("--json") + 1], "w"),
                  indent=0)
    log("total %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
