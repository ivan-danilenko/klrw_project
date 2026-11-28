"""
12 section 5: second-order components.  All first-order components G_{kj} are generated (sigma-symmetric
generator) with ONE chain per envelope (the dump's / 10's chains, 12_data.CaseInfo), and for every pair
J_m < J_k with |J_k - J_m| = 2 the composite R = sum_l G_kl G_lm (first-then) is computed by direct composition.

  * incomparable movers (two intermediate envelopes l1, l2): test whether G_{k l1}G_{l1 m} and
    G_{k l2}G_{l2 m} are proportional (then R = 0 for the right relative normalisation: no second-order
    component needed, as N has none, 10 Rule 8.3);
  * comparable movers: R must equal -(d g2 + g2 d); with the stored N second-order component g2 of the batch
    records (10, full gluing; converted by the vertex signs found from the first-order comparison) test
    d g2 + g2 d + R = 0 by direct composition, and describe the support of g2.

    python3 12_higher.py A3_w2
"""
import os
import sys
import importlib
from collections import defaultdict, Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("12_lib")
DA = importlib.import_module("12_data")
SG = importlib.import_module("12_sigma")
log = L.log


def envs_of(ci, ctx):
    out = {}
    for k, (ch, nl) in ci.chain.items():
        out[k] = L.Env(ctx, list(ch[:nl]), list(reversed(ch[nl:])))
    return out


def compose_maps(A, B, srcs):
    out = {}
    for U in srcs:
        acc = {}
        for u, a in A(U).items():
            for w, b in B(u).items():
                x = a * b
                acc[w] = acc[w] + x if w in acc else x
        acc = {w: x for w, x in acc.items() if not x.is_zero()}
        if acc:
            out[U] = acc
    return out


def proportional(M1, M2):
    """M1 = s * M2 for a scalar s (in the fraction field)?  returns s or None"""
    s = None
    keys = set((U, w) for U in M1 for w in M1[U]) | set((U, w) for U in M2 for w in M2[U])
    for (U, w) in keys:
        x = M1.get(U, {}).get(w)
        y = M2.get(U, {}).get(w)
        if x is None or y is None:
            return None
        dx, dy = dict(x), dict(y)
        if set(dx) != set(dy):
            return None
        for b in dx:
            r = dx[b] / dy[b]
            if s is None:
                s = r
            elif r != s:
                return None
    return s


if __name__ == "__main__":
    case = sys.argv[1]
    base = case
    ci = DA.CaseInfo(base)
    P = ci.P
    ctx = L.Ctx(P)
    envs = envs_of(ci, ctx)
    ideal = ci.ideal
    # first-order components
    G = {}
    for k in ideal:
        for j in ideal:
            if ideal[j] < ideal[k] and len(ideal[k] - ideal[j]) == 1:
                (p,) = ideal[k] - ideal[j]
                step = L.StepData(ctx, ideal[j], p, chains=ci.chains_for(k, j))
                step.S, step.T = envs[k], envs[j]
                g0 = SG.SigmaGen(step).G
                gs = (-1) ** sum(1 for q in ideal[j] if P.index[q] < P.index[p]) if "--no-global" not in sys.argv else 1
                G[(k, j)] = (lambda U, _g=g0, _s=gs: {w: _s * x for w, x in _g(U).items()})
    log("%s: %d first-order components generated" % (case, len(G)))
    for k in ideal:
        for m in ideal:
            if not (ideal[m] < ideal[k] and len(ideal[k] - ideal[m]) == 2):
                continue
            a, b = sorted(ideal[k] - ideal[m], key=lambda q: int(q[1:]))
            comp = P.comparable(a, b)
            mids = [l for l in ideal if ideal[m] < ideal[l] < ideal[k]]
            srcs = list(envs[k].vertices())
            prods = {l: compose_maps(G[(k, l)], G[(l, m)], srcs) for l in mids}
            n_nonzero = {l: sum(len(r) for r in M.values()) for l, M in prods.items()}
            if not comp:
                s = proportional(prods[mids[0]], prods[mids[1]]) if len(mids) == 2 else None
                log("S_%d -> S_%d movers %s,%s incomparable: products %s; ratio of the two paths: %s -> R = 0: %s" % (
                    k, m, a, b, n_nonzero, s, s == -1))
            else:
                log("S_%d -> S_%d movers %s<%s comparable (via S_%s): product has %s non-zero components" % (
                    k, m, a, b, mids, n_nonzero))
