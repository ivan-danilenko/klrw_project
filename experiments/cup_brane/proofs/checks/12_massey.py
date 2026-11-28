"""
12 section 5: the second-order (Massey) equation with GENERATED first-order maps and the stored N
second-order components of 10's full gluings (batch records, klrw envelopes).

    python3 12_massey.py A3_w2        (or D4_w1)

1. first-order: G_kj = sigma-generator with the global Koszul sign (-1)^{#{q in J_j : q before p}} (12_higher);
2. vertex signs eps_k(U) and component signs s_kj with  G_kj = s_kj m_kj eps_k B_kj eps_j  for every stored
   first-order component B_kj (m_kj a monomial), solved over GF(2) from all common coordinates;
3. for every second-order component B_km (J_m < J_k, two movers): g2 = eps_k B_km eps_m, R = sum_l G_kl G_lm;
   test whether d_k g2 + g2 d_m = -beta R for a scalar beta (direct composition, all sources).
"""
import os
import sys
import json
import importlib
from collections import defaultdict, Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("12_lib")
DA = importlib.import_module("12_data")
SG = importlib.import_module("12_sigma")
H = importlib.import_module("12_higher")
log = L.log


class Two:
    def __init__(self, S, T):
        self.S, self.T = S, T


def coords(M):
    out = {}
    for U, row in M.items():
        for w, x in row.items():
            for b, cf in x:
                for e, c in cf.iterator_exp_coeff():
                    out[(U, w, tuple(b.word()), tuple(e))] = c
    return out


if __name__ == "__main__":
    case = sys.argv[1]
    ci = DA.CaseInfo(case)
    P = ci.P
    ctx = L.Ctx(P)
    envs = H.envs_of(ci, ctx)
    ideal = ci.ideal
    D = json.load(open(os.path.join(DA.DATA10, "batch_%s_nfin5.json" % case)))
    recs = {r["step"]: r for r in D["steps"]}
    # stored maps, all components
    B = {}
    for k, r in recs.items():
        for j in sorted({t["tgt_env"] for t in r["rep_terms"]}):
            M, n = DA.component_map(ci, ctx, Two(envs[k], envs[j]), r, k, j)
            B[(k, j)] = M
    # generated first-order maps
    G = {}
    for (k, j) in B:
        if len(ideal[k] - ideal[j]) != 1:
            continue
        (p,) = ideal[k] - ideal[j]
        step = L.StepData(ctx, ideal[j], p, chains=ci.chains_for(k, j))
        step.S, step.T = envs[k], envs[j]
        g0 = SG.SigmaGen(step).G
        gs = (-1) ** sum(1 for q in ideal[j] if P.index[q] < P.index[p])
        Mg = {}
        for U in envs[k].vertices():
            row = {w: gs * x for w, x in g0(U).items()}
            if row:
                Mg[U] = row
        G[(k, j)] = Mg
    log("%s: %d stored components (%d first order)" % (case, len(B), len(G)))
    # GF(2) system: eps_k(U) + eps_j(U2) + s_kj = sign(G/B) on every common coordinate
    from sage.all import GF, matrix, vector
    var = {}

    def v(key):
        if key not in var:
            var[key] = len(var)
        return var[key]
    rows, rhs = [], []
    monos = {}
    for (k, j), Mg in G.items():
        A, Bc = coords(Mg), coords(B[(k, j)])
        # monomial shift between the two (as in 12_compare)
        da = {(x[0], x[1], x[2]): x[3] for x in A}
        shift = None
        for x in Bc:
            if (x[0], x[1], x[2]) in da:
                shift = tuple(a - b for a, b in zip(da[(x[0], x[1], x[2])], x[3]))
                break
        Bs = {(x[0], x[1], x[2], tuple(a + s for a, s in zip(x[3], shift))): c for x, c in Bc.items()}
        common = set(A) & set(Bs)
        bad = len(set(A) ^ set(Bs))
        monos[(k, j)] = (shift, len(common), bad)
        for key in common:
            rr = A[key] / Bs[key]
            assert rr in (1, -1), rr
            rows.append({v(("e", k, key[0])): 1, v(("e", j, key[1])): 1, v(("s", k, j)): 1})
            rhs.append(0 if rr == 1 else 1)
    F = GF(2)
    Mx = matrix(F, len(rows), len(var), {(i, c): 1 for i, r in enumerate(rows) for c in r}, sparse=True)
    bx = vector(F, rhs)
    try:
        sol = Mx.solve_right(bx)
        log("vertex-sign system: %d equations, %d unknowns: SOLVABLE" % (len(rows), len(var)))
    except ValueError:
        log("vertex-sign system: NOT solvable (first-order maps not consistently related to the stored ones)")
        sys.exit(0)
    for kj, (sh, nc, bad) in sorted(monos.items()):
        log("   first order S_%d -> S_%d: %d common coordinates, %d not common" % (kj[0], kj[1], nc, bad))

    def eps(k, U):
        i = var.get(("e", k, U))
        return 1 if i is None or sol[i] == 0 else -1
    # higher orders, increasing.  Every map is kept as (scalar in Frac(R), polynomial map); the true map is
    # scalar * map.  g_km := c_km * (eps B_km eps), c_km fitted from d g + g d = -sum_l g_kl g_lm.
    one = ctx.D.one()
    GG = {kj: (one / one, M) for kj, M in G.items()}
    orders = sorted({len(ideal[k] - ideal[m]) for (k, m) in B if ideal[m] < ideal[k]})
    for order in [o for o in orders if o >= 2]:
        for (k, m), Bm in sorted(B.items()):
            if not ideal[m] < ideal[k] or len(ideal[k] - ideal[m]) != order:
                continue
            mids = [l for l in ideal if ideal[m] < ideal[l] < ideal[k]]
            g2 = {U: {w: eps(k, U) * eps(m, w) * x for w, x in row.items()} for U, row in Bm.items()}
            dk, dm = envs[k], envs[m]
            terms = [(GG[(k, l)], GG[(l, m)]) for l in mids if (k, l) in GG and (l, m) in GG]
            scal = [a[0] * b[0] for a, b in terms]
            den = one
            for c in scal:
                den = den.lcm(c.denominator()) if hasattr(den, "lcm") else den * c.denominator()
            E, R = {}, {}
            for U in dk.vertices():
                acc = defaultdict(lambda: ctx.zero)
                for u, a in dk.d(U).items():
                    for w, b in g2.get(u, {}).items():
                        acc[w] += a * b
                for u, a in g2.get(U, {}).items():
                    for w, b in dm.d(u).items():
                        acc[w] += a * b
                E[U] = {w: x for w, x in acc.items() if not x.is_zero()}
                acc = defaultdict(lambda: ctx.zero)
                for (ca, Ma), (cb, Mb), c in zip([t[0] for t in terms], [t[1] for t in terms], scal):
                    f_ = ctx.D(c * den)
                    for u, a in Ma.get(U, {}).items():
                        for w, b in Mb.get(u, {}).items():
                            acc[w] += f_ * (a * b)
                R[U] = {w: x for w, x in acc.items() if not x.is_zero()}
            E = {U: r for U, r in E.items() if r}
            R = {U: r for U, r in R.items() if r}
            beta = H.proportional(E, R)          # E = beta * (den * R_true)
            movers = sorted(ideal[k] - ideal[m], key=lambda q: int(q[1:]))
            ok = beta is not None
            if ok:
                c_km = -1 / (beta * den)          # d (c g2) + (c g2) d = -R_true
                GG[(k, m)] = (c_km, g2)
            log("order %d: S_%d -> S_%d movers %s: stored %d terms, lower products %d; d g + g d = -sum g g with g = (%s) * stored: %s" % (
                order, k, m, movers, sum(len(list(x)) for r in Bm.values() for x in r.values()),
                sum(len(r) for r in R.values()), c_km if ok else None, ok))
    # components that are zero in N: the lower products must cancel (then D^2 = 0 on the whole brane)
    nz = 0
    for k in ideal:
        for m in ideal:
            if not ideal[m] < ideal[k] or (k, m) in B or len(ideal[k] - ideal[m]) < 2:
                continue
            mids = [l for l in ideal if ideal[m] < ideal[l] < ideal[k]]
            terms = [(GG[(k, l)], GG[(l, m)]) for l in mids if (k, l) in GG and (l, m) in GG]
            den = one
            for a, b in terms:
                c = a[0] * b[0]
                den = den.lcm(c.denominator())
            bad = 0
            for U in envs[k].vertices():
                acc = defaultdict(lambda: ctx.zero)
                for (ca, Ma), (cb, Mb) in terms:
                    f_ = ctx.D(ca * cb * den)
                    for u, a in Ma.get(U, {}).items():
                        for w, b in Mb.get(u, {}).items():
                            acc[w] += f_ * (a * b)
                bad += sum(1 for x in acc.values() if not x.is_zero())
            nz += 1
            log("zero in N: S_%d -> S_%d (%d paths): sum of lower products vanishes: %s" % (k, m, len(terms), bad == 0))
    log("checked %d components that are zero in N" % nz)
