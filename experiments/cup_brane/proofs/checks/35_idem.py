"""
35 -- step 2: the complement idempotents by the splitting formula, against the stored ones (26_koszul4's g_json).

For a complement type U with stored source state x (26 canon), every other summand V of P'_x has multiplicity 1 in
degree 0 (35_decomp, sl_6 w3 and D_5 w5 sources).  Formula (35 §2):
    g_U = g_x - sum_V eps_V,    eps_V = a_V b_V / lambda_V,   b_V a_V = lambda_V g_V,
  * V whole, state t: the unique delta = 0 double coset D: x -> t (26 Lemma 26.2), d its run-minimal representative,
        a_V = g_x psi_d psi_{w^t} g_t,   b_V = g_t psi_{d^-1} psi_{w^x} g_x          (push-pull elements, 32 §2)
    lambda_V = r^{f_t+f_x} pi^t_*(E_{t x} / e^x_K)  (Prop. 32.4(c) for the move d^-1, a constant here)
  * V a complement with source s_V (recursion): a_V = (g_x psi_d psi_{w} g_{s_V}) g_V, b_V = g_V (g_{s_V} psi_{d'} psi_{w'} g_x)
    for delta = 0 cosets d: x -> s_V, d': s_V -> x (the first ones, in the order of 35_lib.cosets_upto, with a non-zero
    sandwich), lambda_V from b_V a_V = lambda_V g_V.
Everything is computed in the polynomial representation (R32_lib.Rep: 01 Def. A.2, faithful), on M_x = run-symmetric
polynomials of x, where g_x acts as the identity.  The stored g_U (klrw element) is converted to its operator on M_x
and compared exactly.  Negative controls: (c1) lambda_V doubled for one summand, (c2) one summand omitted, (c3) the
push-pull through a wrong coset (delta = 2, if any) in place of the delta = 0 one: each must break g_U = stored.

    sage -python 35_idem.py CASE [--keep] [--from k] [--to k] [--controls]
"""
import os
import sys
import json
import time
import importlib
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
X = importlib.import_module("35_lib")
RL = X.RL
T0 = time.time()


def log(*a):
    import resource
    print("[%7.1fs]" % (time.time() - T0), *a, "{%.2f GB}" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30),
          flush=True)


def scal(R, op, c):
    return {k: v * c for k, v in op.items()}


def split_summand(O, F, x, V, G, wrong=False):
    """(eps_V operator on M_x, lambda_V, info) for the summand V of P'_x"""
    R = O.rep
    info = {}
    if F.whole[V]:
        t = F.state[V]
        cos = X.cosets_upto(O.adj, x, t, 2 if wrong else 0)
        c0 = [c for c in cos if c["delta"] == 0]
        assert len(c0) == 1 and all(c["delta"] >= 0 for c in cos), (x, t, [c["delta"] for c in cos])
        d = c0[0]["d"]
        info["ncc"] = X.ncc_of(x, d)
        di = X.inverse(d)
        a = O.phi_M(x, t, d)
        b = O.phi_M(t, x, di)
        lam = O.scalar_on(R.comp(b, a), t)
        mv = X.make_move(R, t, x, di)
        info["lam_closed"] = str(mv.id_formula()) if info["ncc"] == 0 else None
        info["closed_ok"] = (info["ncc"] == 0 and mv.id_formula() == lam)
        info["lam"] = str(lam)
        if wrong:
            c2 = [c for c in cos if c["delta"] == 2]
            if not c2:
                return None
            a = O.phi_M(x, t, c2[0]["d"])
            b = O.phi_M(t, x, X.inverse(c2[0]["d"]))
        eps = scal(R, R.comp(a, b), 1 / lam)
        return eps, lam, info
    sV = F.state[V]
    GV = G[V]
    cos = X.cosets_upto(O.adj, x, sV, 0)
    cosb = X.cosets_upto(O.adj, sV, x, 0)
    assert all(c["delta"] == 0 for c in cos + cosb)
    info["n_cosets"] = (len(cos), len(cosb))
    a = b = None
    for k, c in enumerate(cos):
        z = O.rep.sym(R.comp(O.phi_M(x, sV, c["d"]), GV), x)
        if z:
            a, info["a_coset"] = z, k
            break
    for k, c in enumerate(cosb):
        z = R.comp(GV, O.phi_M(sV, x, c["d"]))
        z = O.rep.sym(z, sV)
        if z:
            b, info["b_coset"] = z, k
            break
    assert a is not None and b is not None
    ba = O.rep.sym(R.comp(b, a), sV)
    lam = R.ratio_const(ba, GV)
    assert lam not in (None, 0), "b a is not a non-zero multiple of g_V"
    info["lam"] = str(lam)
    eps = scal(R, R.comp(a, b), 1 / lam)
    return eps, lam, info


def split_multi(O, F, x, V, c, G):
    """summand V of P'_x with multiplicity c (degree 0), whole or complement: candidate maps a_D = Phi_D g_V (D: x -> s_V,
    delta = 0), b_D' = g_V Phi_D' (D': s_V -> x, delta = 0); pairing matrix P[l][k] = scalar of b_l a_k (b_l a_k = P g_V);
    choose c of each with an invertible c x c minor (greedy, in coset order); eps = sum_{k,l} a_k (M^-1)_{kl} b_l."""
    from sage.all import matrix
    R = O.rep
    sV = F.state[V]
    GV = {R.ident: R.one} if F.whole[V] else G[V]
    GVs = R.sym(GV, sV)
    ca = [cc for cc in X.cosets_upto(O.adj, x, sV, 0) if cc["delta"] == 0]
    cb = [cc for cc in X.cosets_upto(O.adj, sV, x, 0) if cc["delta"] == 0]
    As = [(i, R.sym(R.comp(O.phi_M(x, sV, cc["d"]), GV), x)) for i, cc in enumerate(ca)]
    As = [(i, z) for i, z in As if z]
    Bs = [(j, R.sym(R.comp(GV, O.phi_M(sV, x, cc["d"])), sV)) for j, cc in enumerate(cb)]
    Bs = [(j, z) for j, z in Bs if z]
    P = [[R.ratio_const(R.sym(R.comp(b, a), sV), GVs) for (_, a) in As] for (_, b) in Bs]
    assert all(p is not None for row in P for p in row), "b a not a multiple of g_V"
    # greedy choice of c rows and c columns with an invertible minor
    rows, cols = [], []
    for l in range(len(Bs)):
        for k in range(len(As)):
            if k in cols:
                continue
            rr, kk = rows + [l], cols + [k]
            Mm = matrix(R.F, [[P[i][j] for j in kk] for i in rr])
            if Mm.rank() == len(rr):
                rows, cols = rr, kk
                break
        if len(rows) == c:
            break
    assert len(rows) == c, "no invertible %d x %d pairing minor" % (c, c)
    M = matrix(R.F, [[P[i][j] for j in cols] for i in rows])      # M[l][k] = b_{rows[l]} a_{cols[k]}
    Mi = M.inverse()
    eps = {}
    for k in range(c):
        for l in range(c):
            if Mi[k, l]:
                eps = R.lin((1, eps), (Mi[k, l], R.comp(As[cols[k]][1], Bs[rows[l]][1])))
    info = dict(mult=c, a_cosets=[As[k][0] for k in cols], b_cosets=[Bs[l][0] for l in rows], n_cosets=(len(ca), len(cb)),
                lam=str(M.det()), M=str(list(M)))
    return eps, M.det(), info


GENERIC = [False]      # --generic: every summand through split_multi (test of that code path)


def build_all(O, F, rows, save_only=None):
    """formula idempotents of all complements of a case (dict U -> operator on M_x), cached in the scratchpad
    (35_parts/G_CASE_p1.pkl; regenerable: this function); save_only: a dict to store instead of building"""
    import pickle
    path = os.path.join(X.MYPARTS, "G_%s_%s.pkl" % (F.case, "params" if O.rep.keep else "p1"))
    if save_only is not None:
        pickle.dump({U: list(op.items()) for U, op in save_only.items()}, open(path, "wb"))
        return save_only
    if os.path.exists(path):
        d = pickle.load(open(path, "rb"))
        return {U: {k: O.rep.F(v) for k, v in items} for U, items in d.items()}
    G = {}
    for U in range(F.nW, F.nT):
        G[U], _ = build(O, F, U, [e["V"] for e in rows[U]["source_summands"]], G, mults=mults_of(rows[U]))
    build_all(O, F, rows, save_only=G)
    return G


def mults_of(row):
    """{V: multiplicity} of the (degree-0) source summands of a 35_decomp row"""
    return {e["V"]: int(e["mult"]["0"]) for e in row["source_summands"]}


def build(O, F, U, summands, G, control=None, cache=None, mults=None):
    """g_U on M_x; `cache` (dict) keeps the eps_V of the honest run so that a control recomputes one summand only"""
    R = O.rep
    x = F.state[U]
    eps_tot = {}
    infos = {}
    for j, V in enumerate(summands):
        if control == ("omit", j):
            continue
        if cache is not None and V in cache and control != ("wrong", j):
            eps, lam, info = cache[V]
        elif mults is not None and (mults.get(V, 1) > 1 or GENERIC[0]):
            if control == ("wrong", j):
                return None, None
            res = split_multi(O, F, x, V, mults[V], G)
            eps, lam, info = res
            if cache is not None and control is None:
                cache[V] = (eps, lam, info)
        else:
            res = split_summand(O, F, x, V, G, wrong=(control == ("wrong", j)))
            if res is None:
                return None, None
            eps, lam, info = res
            if cache is not None and control is None:
                cache[V] = (eps, lam, info)
        if control == ("double", j):
            eps = scal(R, eps, R.one / 2)
        infos[V] = info
        eps_tot = R.lin((1, eps_tot), (1, eps))
    gx = O.rep.sym(O.gdiv(x), x)
    GU = O.rep.sym(R.lin((1, gx), (-1, eps_tot)), x)
    return GU, infos


def main():
    a = sys.argv[1:]
    case = a[0]
    keep = "--keep" in a
    controls = "--controls" in a
    GENERIC[0] = "--generic" in a
    F = X.Fam(case)
    dec = json.load(open(os.path.join(HERE, "35_data", "decomp_%s.json" % case)))
    rows = {r["U"]: r for r in dec["rows"]}
    comps = list(range(F.nW, F.nT))
    lo = int(a[a.index("--from") + 1]) if "--from" in a else 0
    hi = int(a[a.index("--to") + 1]) if "--to" in a else len(comps)
    L = len(F.state[0])
    O = X.Ops(case, L, keep=keep)
    R = O.rep
    log("%s: complements %d..%d of %d, parameters %s" % (case, lo, hi, len(comps), "kept" if keep else "1"))
    G = {}
    stat = Counter()
    out = []
    for k, U in enumerate(comps):
        need = k < hi
        if not need:
            break
        x = F.state[U]
        summ = [e["V"] for e in rows[U]["source_summands"]]
        mults = {}
        for e in rows[U]["source_summands"]:
            assert set(e["mult"]) == {"0"}, ("shifted summand at a source state", U, e)   # 26's sources: G_ss >= 0
            mults[e["V"]] = int(e["mult"]["0"])
            stat["summand multiplicity %d" % mults[e["V"]]] += 1
        cache = {}
        GU, infos = build(O, F, U, summ, G, cache=cache, mults=mults)
        G[U] = GU
        if k < lo:
            continue
        stored = R.sym(R.from_json(x, F.P0["g_json"][U]), x)
        eq = R.equal(GU, stored)
        idem = R.equal(R.sym(R.comp(GU, GU), x), GU)
        stat["g_U(formula) == stored: %s" % eq] += 1
        stat["g_U(formula) idempotent: %s" % idem] += 1
        for V, info in infos.items():
            kind = "whole" if F.whole[V] else "complement"
            if F.whole[V] and "closed_ok" in info:
                stat["whole summand: closed Gysin formula == lambda: %s" % info["closed_ok"]] += 1
            stat["%s summand lambda = %s" % (kind, info["lam"])] += 1
        rec = dict(U=U, x=X.fmt(x), eq=eq, idem=idem,
                   summands={str(V): dict(whole=F.whole[V], **info) for V, info in infos.items()})
        if controls:
            det = []
            for j in range(len(summ)):
                for ctl in (("double", j), ("omit", j), ("wrong", j)):
                    if ctl[0] == "wrong" and not F.whole[summ[j]]:
                        continue
                    Gc, _ = build(O, F, U, summ, G, control=ctl, cache=cache, mults=mults)
                    if Gc is None:
                        stat["control %s: not applicable (no delta=2 coset)" % ctl[0]] += 1
                        continue
                    hit = not R.equal(Gc, stored)
                    stat["control %s detected: %s" % (ctl[0], hit)] += 1
                    det.append((ctl[0], j, hit))
            rec["controls"] = det
        out.append(rec)
        log("U=%d x=%s: %d summands, lambdas %s, == stored: %s, idempotent: %s%s" % (
            U, X.fmt(x), len(summ), [infos[V]["lam"] for V in summ], eq, idem,
            (", controls detected %d/%d" % (sum(1 for c in rec["controls"] if c[2]), len(rec["controls"])))
            if controls else ""))
    for kk, v in sorted(stat.items()):
        log("  %5d  %s" % (v, kk))
    if lo == 0 and hi == len(comps) and not GENERIC[0]:
        build_all(O, F, rows, save_only=G)
    tag = "%s_%s_%d_%d%s%s" % (case, "params" if keep else "p1", lo, hi, "_ctl" if controls else "",
                               "_generic" if GENERIC[0] else "")
    json.dump(dict(case=case, keep=keep, rows=out, stats=dict(stat)),
              open(os.path.join(HERE, "35_data", "idem_%s.json" % tag), "w"), indent=0)
    log("done")


if __name__ == "__main__":
    main()
