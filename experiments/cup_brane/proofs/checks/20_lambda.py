"""
20 -- Task C(3): where the normalisation monomial comes from at the level of H_0.  For a first-order record
G(0->0) = lambda * rho_p, and for every one-element vertex w' of S_J' (an element q up), the set of monomials m | lambda
with  d_J'(w' -> 0) * m rho_p  in the image of d_J at the state of w'  is an up-set; we compute its minimal elements
among the divisors of lambda (exhaustively if lambda has <= 14 prime factors, counted with multiplicity), and test
whether lambda_min = lcm over w' of the local minimal monomials.

    sage -python 20_lambda.py 15_data/first_A4_w2_s0.json ...
"""
import os
import sys
import json
import itertools
import importlib
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("20_lib")
LD = importlib.import_module("15_load")
MM = importlib.import_module("20_modmaps")
F = importlib.import_module("15_lib")
log = L.log


def divisors(exps):
    items = [(i, a) for i, a in enumerate(exps) if a]
    for choice in itertools.product(*[range(a + 1) for _, a in items]):
        e = [0] * len(exps)
        for (i, _), c in zip(items, choice):
            e[i] = c
        yield tuple(e)


def leq(a, b):
    return all(x <= y for x, y in zip(a, b))


if __name__ == "__main__":
    out = open(os.path.join(HERE, "20_data", "lambda_local.jsonl"), "a")
    for path in sys.argv[1:]:
        rec = LD.load_first(path)
        ctx, step = rec["ctx"], rec["step"]
        D = ctx.D
        gens = [str(g) for g in D.gens()]
        gen = rec["G"][frozenset()][frozenset()]
        (b, cf), = list(gen)
        (lam_e, lam_c), = list(cf.iterator_exp_coeff())
        B = MM.BraneModules.from_envs(ctx, {1: step.S, 0: step.T}, "formal")
        S = B.env[1]
        s0 = S.state(frozenset())
        ndiv = 1
        for a in lam_e:
            ndiv *= a + 1
        greedy = ndiv > 3000
        divs = [] if greedy else list(divisors(lam_e))

        def mono(e):
            m = D.one()
            for g, a in zip(gens, e):
                if a:
                    m *= D(g) ** a
            return m

        local = {}
        good_all = None
        for wp in B.ones[1]:
            y = S.d(wp).get(frozenset())
            if y is None:
                continue
            s1 = S.state(wp)

            def cond(e):
                x = ctx.KLRW.term(b, mono(e))
                c = B.sp.vec(x.degree(check_if_homogeneous=True))
                R1 = F.vadd(c, B.D(1, wp))
                cs = B.sp.coords(y * x)
                if not cs:
                    return True
                I1 = B.image(s1, 0, R1)
                key = {}
                M = MM.span_matrix(I1 + [cs], key)
                r = MM.span_matrix(I1, dict(key)).rank() if I1 else 0
                return M.rank() == r

            (q,) = tuple(wp)
            if not greedy:
                good = [e for e in divs if cond(e)]
                mins = [e for e in good if not any(f != e and leq(f, e) for f in good)]
                gs = set(good)
                good_all = gs if good_all is None else good_all & gs
            else:
                # greedy descent from lambda in three variable orders (one minimal element each)
                zero = tuple(0 for _ in lam_e)
                if cond(zero):
                    mins = [zero]
                else:
                    mins = []
                    import random as _r
                    for seed in range(3):
                        e = list(lam_e)
                        order = [i for i, a in enumerate(lam_e) if a]
                        _r.Random(seed).shuffle(order)
                        changed = True
                        while changed:
                            changed = False
                            for i in order:
                                if e[i]:
                                    e[i] -= 1
                                    if cond(tuple(e)):
                                        changed = True
                                    else:
                                        e[i] += 1
                        if tuple(e) not in mins:
                            mins.append(tuple(e))
            local[q] = mins
        if greedy:
            # global: the lcm of the local minimal monomials (exact only if every local up-set is principal)
            mins_all = [tuple(max(v[0][i] for v in local.values()) for i in range(len(gens)))]
        else:
            mins_all = [e for e in good_all if not any(f != e and leq(f, e) for f in good_all)]
        fmt = lambda e: "*".join("%s^%d" % (g, a) if a > 1 else g for g, a in zip(gens, e) if a) or "1"
        principal = all(len(v) == 1 for v in local.values())
        lcm = tuple(max(v[0][i] for v in local.values() if v) for i in range(len(gens))) if principal else None
        nontriv = {q: v for q, v in local.items() if v != [tuple(0 for _ in lam_e)]}
        log("%s%s: p = %s, lambda = %s; global minimal: %s; elements q whose vertex {q} needs a monomial: %s; local minimal there: %s; all local principal: %s%s" % (
            os.path.basename(path), " (greedy)" if greedy else "", step.p, fmt(lam_e), [fmt(e) for e in mins_all], sorted(nontriv),
            {q: [fmt(e) for e in v] for q, v in nontriv.items()},
            principal,
            "" if lcm is None else "; lcm of local = global minimal: %s" % ([lcm] == mins_all)))
        out.write(json.dumps(dict(path=path, p=step.p, lam=fmt(lam_e), global_min=[fmt(e) for e in mins_all],
                                  local={q: [fmt(e) for e in v] for q, v in local.items()}, principal=principal,
                                  lcm_equals=(lcm is not None and [lcm] == mins_all))) + "\n")
        out.flush()
    log("DONE")
