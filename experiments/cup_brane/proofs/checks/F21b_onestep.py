"""
F21b (fixer after R21b) -- recompute the VALUES of the stored minimal complex 21_data/minres_A3_w2.json from the brane,
over the Laurent ring, by Gaussian elimination and by the one-step formula of 21 section 7.3.  The referee
(R21b_onestep.py) tested only the support of the corrections.

    sage -python F21b_onestep.py [--twin xpsi|psix] [--neg]

Nothing of 21_top / 21_minres is used.  Ingredients:
  * the brane: project loader 15_load (components as klrw elements), converted to Laurent objects (R21b_onestep);
  * the surviving idempotents g_a and the stored d_min (JSON); Laurent products of R21b_minres (klrw products of the
    parameter-free basis terms, exponents added);
  * the 32 cancelled summands, built here:
      - at the 16 Serre vertices that keep one summand g_a: the complement f_v = e_v - g_a (checked: idempotent,
        orthogonal to g_a);
      - at the 8 adjacent-twin vertices (no survivor): the nil-Hecke idempotents e1 = r_c^{-1} x_i psi_i (--twin xpsi,
        default) or e1 = r_c^{-1} psi_i x_i (--twin psix), e2 = e - e1, at the adjacent pair (i, i+1) of colour c;
  * isomorphism test for a restricted component p = g_Y d g_X: an inverse u in g_X A g_Y with p u = g_Y AND u p = g_X,
    solved at parameters 1 on the basis-theorem basis (each basis element carrying the Laurent monomial forced by its
    multidegree), both identities then checked over the Laurent ring.
Steps:
  1. roles: a cancelled summand can be a pivot source Y (iso component to a cancelled summand one degree down) and/or a
     pivot target X (iso component from one one degree up).  Summands that can play both roles are "ambiguous"; every
     assignment of roles to them is tried.
  2. for every role assignment with |Y| = |X|: sequential Gaussian elimination (greedy) with pivots Y -> X only,
     d'^2 = 0 checked, result compared with the stored d_min over the Laurent ring; the elimination is repeated in the
     reversed greedy order (in the complete assignments here it finds the same pairing, so this tests nothing more).
  3. for the assignment that reproduces d_min: a perfect matching of pivots, the cross components g_{Y_i} d g_{X_j}
     (i != j), and the explicit one-step formula
         d_1step(a, b) = g_a d g_b - sum_i (g_a d g_{X_i}) u_i (g_{Y_i} d g_b)
     compared with d_min; counts of the corrections (changed / created / removed components).
  4. "is the cancelling partner forced?": for every twin summand, the summands of the brane (stored decomposition:
     survivors + cancelled) with which it has an isomorphism component.
--neg: negative control (step 3 with one inverse u_i doubled: the comparison must fail).
"""
import os
import sys
import json
import time
import importlib
from itertools import combinations_with_replacement
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
M = importlib.import_module("R21b_minres")       # Laurent objects + klrw products (referee's layer, alg.py's algebra)
O = importlib.import_module("R21b_onestep")      # to_laurent (klrw element of the brane -> Laurent object)
LD = importlib.import_module("15_load")
from sage.all import QQ, matrix, vector  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


A, K = M.A, M.K
PN, DN = M.PN, M.DN
ZP = tuple([0] * len(PN))


def from_alg(el, pshift=None):
    """klrw element of alg.py's algebra (polynomial parameters) -> Laurent object; pshift added to every exponent"""
    out = defaultdict(lambda: defaultdict(lambda: QQ(0)))
    for b, poly in el:
        for exp, c in poly.dict().items():
            pe = tuple(exp[i] for i in M.PIDX)
            if pshift:
                pe = tuple(x + y for x, y in zip(pe, pshift))
            out[(b, tuple(exp[i] for i in M.DIDX))][pe] += QQ(c)
    return M.clean(out)


def eS(st):
    return from_alg(K.idempotent(st))


# ------------------------------------------------------------------ multidegrees (as in R21b_minres D)
_e0 = None
PDEG = None
KEYS = None
PM = None


def init_degrees(st0):
    global PDEG, KEYS, PM, _e0
    e0 = K.idempotent(st0)
    (bid, _), = list(e0)
    deg0 = e0.degree()
    PDEG = [K.term(bid, M.GEN[n]).degree() - deg0 for n in PN]
    KEYS = sorted(set(k for v in PDEG for k in v.monomial_coefficients()), key=str)
    PM = matrix(QQ, [[v.monomial_coefficients().get(k, 0) for v in PDEG] for k in KEYS])
    _e0 = deg0
    return deg0


def tdeg(k, pexp):
    (b, de) = k
    dg = K.term(b, M.dmono(de)).degree()
    for e, v in zip(pexp, PDEG):
        if e:
            dg = dg + e * v
    return dg


def degree_of(x):
    degs = set(tdeg(k, p) for k, P in x.items() for p in P)
    assert len(degs) == 1, "inhomogeneous element"
    return degs.pop()


def forced_monomial(target, k):
    """Laurent exponent vector e with tdeg(k, e) = target, or None"""
    dv = (target - tdeg(k, ZP)).monomial_coefficients()
    rhs = vector(QQ, [dv.get(key, 0) for key in KEYS])
    try:
        sol = PM.solve_right(rhs)
    except ValueError:
        return None
    if PM * sol != rhs or any(x.denominator() != 1 for x in sol):
        return None
    return tuple(int(x) for x in sol)


def qdeg_braid(b):
    bd = K.braid_degree(b)
    return int(bd) if isinstance(bd, int) else int(bd.ordinary_grading())


def basis(s, t, m):
    out = []
    for b in K.KLRWBraid.braids_by_states(s, t):
        bq = qdeg_braid(b)
        if m < bq or (m - bq) % 2:
            continue
        k = (m - bq) // 2
        for combo in combinations_with_replacement(range(len(DN)), k):
            de = [0] * len(DN)
            for i in combo:
                de[i] += 1
            out.append((b, tuple(de)))
    return out


def inverse(p, sY, sX, gY, gX):
    """u in g_X A g_Y with p u = g_Y and u p = g_X (Laurent), or None if p is not an isomorphism"""
    target = _e0 - degree_of(p)
    qd = int(target.ordinary_grading())
    cands = []
    for k in basis(sX, sY, qd):
        e = forced_monomial(target, k)
        if e is None:
            continue
        w = M.mul(M.mul(gX, {k: {e: QQ(1)}}), gY)
        if w:
            cands.append(w)
    if not cands:
        return None
    prods = [M.at_one(M.mul(p, w)) for w in cands]
    goal = M.at_one(gY)
    keys = sorted(set(k for z in prods for k in z) | set(goal), key=str)
    Mx = matrix(QQ, [[z.get(k, 0) for z in prods] for k in keys])
    rhs = vector(QQ, [goal.get(k, 0) for k in keys])
    try:
        c = Mx.solve_right(rhs)
    except ValueError:
        return None
    u = {}
    for ci, w in zip(c, cands):
        if ci:
            u = M.add(u, w, ci)
    if M.mul(p, u) != gY or M.mul(u, p) != gX:
        return "one-sided"
    return u


def iso_inverse(x, sa, sb):
    u = inverse(x, sa["st"], sb["st"], sa["g"], sb["g"])
    return None if (u is None or u == "one-sided") else u


def nkey(n):
    """deterministic order of summand names (str of a frozenset depends on the hash seed)"""
    return (n[0], n[1]) if n[0] == "min" else (n[0], n[1][0], tuple(sorted(n[1][1])))


def vlabel(n):
    return "%s@k%d{%s}" % (n[0], n[1][0], ",".join(sorted(n[1][1])))


def eliminate(D0, alive0, Ys, Xs, summ, rev=False):
    """sequential Gaussian elimination, pivots Y -> X with Y in Ys, X in Xs (greedy, in nkey order or reversed);
    returns (D, alive, pivots)"""
    D = defaultdict(dict)
    for a, r in D0.items():
        D[a] = dict(r)
    alive = set(alive0)
    pivots = []
    global NZPROD
    NZPROD = 0
    while True:
        piv = None
        for Y in sorted(Ys & alive, key=nkey, reverse=rev):
            for X in sorted(D[Y], key=nkey, reverse=rev):
                if X in Xs and X in alive:
                    u = iso_inverse(D[Y][X], summ[Y], summ[X])
                    if u is not None:
                        piv = (Y, X, u)
                        break
            if piv:
                break
        if not piv:
            break
        Y, X, u = piv
        ins = [a for a in alive if X in D[a] and a != Y]
        outs = [b for b in D[Y] if b in alive and b != X]
        for a in ins:
            left = M.mul(D[a][X], u)
            for b in outs:
                c = M.mul(left, D[Y][b])
                if c:
                    NZPROD += 1
                    nv = M.add(D[a].get(b, {}), c, -1)
                    if nv:
                        D[a][b] = nv
                    else:
                        D[a].pop(b, None)
        alive -= {Y, X}
        for a in alive:
            D[a].pop(Y, None)
            D[a].pop(X, None)
        pivots.append((Y, X))
    return D, alive, pivots


def compare(D, dmin, ids, byh, S):
    same, diff = 0, []
    for a in ids:
        for b in byh.get(S[a]["h"] - 1, []):
            x = dmin[a].get(b, {})
            y = D.get(("min", a), {}).get(("min", b), {})
            if not x and not y:
                continue
            if x == y:
                same += 1
            else:
                diff.append((a, b))
    return same, diff


def dsq_zero(D, alive):
    for a in alive:
        acc = {}
        for b, x in D[a].items():
            if b not in alive:
                continue
            for c, y in D.get(b, {}).items():
                if c in alive:
                    acc[c] = M.add(acc.get(c, {}), M.mul(x, y))
        if any(acc.values()):
            return False
    return True


def main(neg=False):
    br = LD.load_brane(os.path.join(HERE, "15_data", "brane_A3_w2.json"))
    env, gm, ideal = br["env"], br["g"], br["ideal"]
    verts = [(k, U) for k in sorted(env) for U in env[k].vertices()]
    hv = {(k, U): len(ideal[k]) + len(U) for (k, U) in verts}
    stv = {(k, U): M.state(" ".join(repr(z) for z in env[k].state(U))) for (k, U) in verts}
    comp = {}
    for k in sorted(env):
        for U in env[k].vertices():
            for U2, x in env[k].d(U).items():
                comp[((k, U), (k, U2))] = O.to_laurent(x)
    for (k, m), G in gm.items():
        for U, row in G.items():
            for U2, x in row.items():
                comp[((k, U), (m, U2))] = O.to_laurent(x)
    log("brane: %d vertices, %d components (Laurent objects)" % (len(verts), len(comp)))
    byname = {(k, tuple(sorted(U))): (k, U) for (k, U) in verts}
    d = json.load(open(os.path.join(HERE, "21_data", "minres_A3_w2.json")))
    S = {s["id"]: s for s in d["summands"]}
    ids = sorted(S)
    vkey = {a: byname[(S[a]["envelope"], tuple(S[a]["vertex"]))] for a in ids}
    g = {a: M.parse(S[a]["idempotent"]) for a in ids}
    dmin = defaultdict(dict)
    for c in d["differential"]:
        dmin[c["src"]][c["tgt"]] = M.parse(c["element"])
    top = json.load(open(os.path.join(HERE, "21_data", "top_A3_w2.json")))
    vsum = {byname[(v["k"], tuple(sorted(v["U"])))]: v["summands"] for v in top["vertex_summands"]}
    init_degrees(stv[verts[0]])
    surv_at = defaultdict(list)
    for a in ids:
        surv_at[vkey[a]].append(a)
    byh = defaultdict(list)
    for a in ids:
        byh[S[a]["h"]].append(a)
    # ---------------------------------------------------------- all summands: survivors + cancelled
    summ = {}
    for a in ids:
        summ[("min", a)] = dict(v=vkey[a], g=g[a], st=stv[vkey[a]], h=S[a]["h"],
                                kind="Serre" if len(vsum[vkey[a]]) == 2 else "whole")
    bad = 0
    kinds = Counter()
    for v in verts:
        n, ns = len(vsum[v]), len(surv_at[v])
        if ns == n:
            continue
        e = eS(stv[v])
        if ns > 0:
            assert n - ns == 1, "more than one cancelled summand at a vertex with survivors"
            f = e
            for a in surv_at[v]:
                f = M.add(f, g[a], -1)
            if M.mul(f, f) != f or any(M.mul(f, g[a]) or M.mul(g[a], f) for a in surv_at[v]):
                bad += 1
            summ[("S", v)] = dict(v=v, g=f, st=stv[v], h=hv[v], kind="Serre")
            kinds["Serre vertex, complement of the survivor"] += 1
        else:
            assert n == 2, "vertex without survivors and %d summands" % n
            toks = [repr(z).replace("V", "") for z in stv[v]]
            pos = [i for i in range(len(toks) - 1) if toks[i] == toks[i + 1] and not toks[i].startswith("W")]
            assert len(pos) == 1, (toks, pos)
            i = pos[0] + 1
            c = int(toks[i - 1])
            seq = " ".join(toks)
            if TWIN == "xpsi":
                el = A.dot(seq, i) * A.word(seq, (i,))              # x_i psi_i
            else:
                el = A.word(seq, (i,)) * A.dot(seq, i)              # psi_i x_i
            rexp = [0] * len(PN)
            rexp[PN.index(str(A.r(c)))] = -1
            e1 = from_alg(el, tuple(rexp))
            e2 = M.add(e, e1, -1)
            for z in (e1, e2):
                if M.mul(z, z) != z:
                    bad += 1
            if M.mul(e1, e2) or M.mul(e2, e1):
                bad += 1
            summ[("T1", v)] = dict(v=v, g=e1, st=stv[v], h=hv[v], kind="twin")
            summ[("T2", v)] = dict(v=v, g=e2, st=stv[v], h=hv[v], kind="twin")
            kinds["twin vertex (2 summands)"] += 1
    Kset = set(n for n in summ if n[0] != "min")
    log("cancelled summands built: %d (%s); idempotent / orthogonality failures: %d" % (len(Kset), dict(kinds), bad))
    names = sorted(summ, key=nkey)
    D0 = defaultdict(dict)
    for a in names:
        for b in names:
            if summ[a]["h"] != summ[b]["h"] + 1:
                continue
            key = (summ[a]["v"], summ[b]["v"])
            if key not in comp:
                continue
            x = M.mul(M.mul(summ[a]["g"], comp[key]), summ[b]["g"])
            if x:
                D0[a][b] = x
    log("brane in summand form: %d summands, %d non-zero components; d^2 = 0 in summand form: %s" % (
        len(names), sum(len(r) for r in D0.values()), dsq_zero(D0, set(names))))
    # ---------------------------------------------------------- 1. roles
    isoK = {}
    for Y in Kset:
        for X in D0[Y]:
            if X in Kset:
                u = iso_inverse(D0[Y][X], summ[Y], summ[X])
                if u is not None:
                    isoK[(Y, X)] = u
    canY = set(Y for (Y, X) in isoK)
    canX = set(X for (Y, X) in isoK)
    amb = sorted(canY & canX, key=nkey)
    log("isomorphism components between cancelled summands: %d; possible sources Y: %d, targets X: %d, both: %d %s; "
        "neither: %d" % (len(isoK), len(canY), len(canX), len(amb),
                         [(vlabel(n), "h=%d" % summ[n]["h"]) for n in amb], len(Kset - canY - canX)))
    log("   twin summands: as Y only %d, as X only %d, both %d" % (
        sum(1 for n in Kset if summ[n]["kind"] == "twin" and n in canY and n not in canX),
        sum(1 for n in Kset if summ[n]["kind"] == "twin" and n in canX and n not in canY),
        sum(1 for n in Kset if summ[n]["kind"] == "twin" and n in canX and n in canY)))
    # ---------------------------------------------------------- 2. every role assignment
    hits = []
    for mask in range(2 ** len(amb)):
        asY = set(amb[j] for j in range(len(amb)) if mask >> j & 1)
        Ys = (canY - canX) | asY
        Xs = (canX - canY) | (set(amb) - asY)
        if len(Ys) != len(Xs):
            log("   assignment %d: |Y| = %d != |X| = %d, skipped" % (mask, len(Ys), len(Xs)))
            continue
        D, alive, piv = eliminate(D0, set(names), Ys, Xs, summ)
        nzp = NZPROD
        complete = not (alive & Kset)
        sq = dsq_zero(D, alive)
        same, diff = compare(D, dmin, ids, byh, S)
        D2, alive2, piv2 = eliminate(D0, set(names), Ys, Xs, summ, rev=True)
        order_same = (alive2 == alive and all(D2[a].get(b, {}) == D[a].get(b, {}) for a in alive for b in alive))
        log("   assignment %d (ambiguous summands used as Y: %s): pivots %d (non-zero correction products %d), all cancelled eliminated %s, d'^2 = 0 %s; "
            "= stored d_min: %d components agree, %d differ %s; reversed greedy order: other pairing %s, same result %s" % (
                mask, [vlabel(n) for n in sorted(asY, key=nkey)], len(piv), nzp, complete, sq, same, len(diff), diff[:6],
                set(piv2) != set(piv), order_same))
        if complete and not diff:
            hits.append((mask, Ys, Xs, piv))
    log("role assignments reproducing the stored d_min exactly over the Laurent ring: %d" % len(hits))
    if not hits:
        return
    # ---------------------------------------------------------- 3. one-step formula for the reproducing assignment
    mask, Ys, Xs, piv = hits[0]
    pivots = [(Y, X, isoK[(Y, X)]) for (Y, X) in piv]
    cross = 0
    for (Yi, Xi, _) in pivots:
        for (Yj, Xj, _) in pivots:
            if Yi != Yj and Xj in D0[Yi]:
                cross += 1
    def origin_of(vY, vX):
        if vY[0] != vX[0]:
            return "gluing, order %d" % (len(ideal[vY[0]]) - len(ideal[vX[0]]))
        ks = set()
        for (U2, sg, mono, sign) in env[vY[0]].d_terms(vY[1]):
            if U2 == vX[1]:
                ks.add("exchange" if any(a != b for a, b in sg.items()) else "delta0")
        return "envelope, " + "+".join(sorted(ks))
    origin = Counter(origin_of(summ[Y]["v"], summ[X]["v"]) for (Y, X, _) in pivots)
    log("assignment %d: pivots %d, by kind %s, by origin %s; cross components g_{Y_i} d g_{X_j} (i != j): %d" % (
        mask, len(pivots), dict(Counter((summ[Y]["kind"], summ[X]["kind"]) for (Y, X, _) in pivots)),
        dict(origin), cross))
    if neg:
        Y, X, u = pivots[0]
        pivots[0] = (Y, X, M.add(u, u))
        log("NEGATIVE CONTROL: inverse of pivot %s -> %s doubled" % (Y, X))
    agree, disagree, ncorr, cls = 0, [], 0, Counter()
    nprod = 0
    for a in ids:
        A_ = ("min", a)
        for b in byh.get(S[a]["h"] - 1, []):
            B_ = ("min", b)
            r = D0[A_].get(B_, {})
            corr = {}
            for (Y, X, u) in pivots:
                if X in D0[A_] and B_ in D0[Y]:
                    c = M.mul(M.mul(D0[A_][X], u), D0[Y][B_])
                    if c:
                        nprod += 1
                    corr = M.add(corr, c)
            val = M.add(r, corr, -1)
            x = dmin[a].get(b, {})
            if not val and not x and not r:
                continue
            if val == x:
                agree += 1
            else:
                disagree.append((a, b))
            if corr:
                ncorr += 1
                cls["changed" if (r and x) else ("created" if x else ("removed" if r else "zero"))] += 1
    log("one-step formula d_SS - d_SX U d_YS (U = diag(u_i)): %d non-zero correction products; pairs with a non-zero "
        "correction: %d %s" % (nprod, ncorr, dict(cls)))
    log("one-step formula = stored d_min exactly over the Laurent ring: %d pairs agree, %d disagree %s" % (
        agree, len(disagree), disagree[:8]))
    if neg:
        return
    # ---------------------------------------------------------- 4. is the cancelling partner forced?
    partners = {}
    for Z in sorted(Kset, key=nkey):
        if summ[Z]["kind"] != "twin":
            continue
        lst = []
        for W in names:
            for (src, tgt) in ((W, Z), (Z, W)):
                if tgt in D0.get(src, {}):
                    if iso_inverse(D0[src][tgt], summ[src], summ[tgt]) is not None:
                        lst.append((W, summ[W]["kind"], "survivor" if W[0] == "min" else "cancelled"))
        partners[Z] = lst
    log("twin summands: %d; number of brane summands with an isomorphism component to/from it: %s" % (
        len(partners), dict(sorted(Counter(len(v) for v in partners.values()).items()))))
    log("   partners by (kind, status): %s" % dict(Counter((k, s) for v in partners.values() for (_, k, s) in v)))
    log("   twin summands whose only partner is the cancelled one: %d" % sum(
        1 for v in partners.values() if len(v) == 1))


NZPROD = 0
TWIN = sys.argv[sys.argv.index("--twin") + 1] if "--twin" in sys.argv else "xpsi"

if __name__ == "__main__":
    log("twin idempotent e1 = r^{-1} %s" % ("x_i psi_i" if TWIN == "xpsi" else "psi_i x_i"))
    main(neg="--neg" in sys.argv)
