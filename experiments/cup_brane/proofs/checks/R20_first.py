"""
R20 -- referee's own check of 20 section 3.4 on first-order records of 15 (15_load.load_first): G(0 -> 0) one term?,
Hom(Delta_J', Delta_J) in its degree (formal and one), module map / non-zero, bare diagram, and the set of monomials
m | lambda with m rho_p a module map (exhaustive over the divisors of lambda if <= LIMIT, minimal elements reported).

    sage -python R20_first.py 15_data/first_A4_w2_s0.json ... [--limit 400]
"""
import os
import sys
import itertools
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R20_lib as R  # noqa: E402
H = importlib.import_module("R20_hom")
LD = importlib.import_module("15_load")
log = R.log


class StepB(H.B):
    def __init__(self, ctx, S, T, mode):
        self.ctx = ctx
        self.env = {1: S, 0: T}
        self.ideal = {1: frozenset([1]), 0: frozenset()}
        self.g = {}
        self.K = ctx.KLRW
        self.P = R.Pieces(self.K, mode, fast=True)
        self.gr = self.P.gr
        self.mode = mode
        self._D = {}
        self.inc = {}


def main():
    args = sys.argv[1:]
    limit = 400
    if "--limit" in args:
        i = args.index("--limit")
        limit = int(args[i + 1])
        del args[i:i + 2]
    for path in args:
        rec = LD.load_first(path)
        ctx, step, G = rec["ctx"], rec["step"], rec["G"]
        gen = G[frozenset()][frozenset()]
        terms = list(gen)
        name = os.path.basename(path)
        for mode in ("formal", "one"):
            Bm = StepB(ctx, step.S, step.T, mode)
            c = Bm.gr.vec(gen.degree(check_if_homogeneous=True))
            r = Bm.hom(1, 0, c, gen)
            log("%s [%s]: G(0->0) has %d term(s) %s; dim V0 %d, image %d, Hom %d; module map %s, non-zero %s" % (
                name, mode, len(terms), " + ".join("%s*psi%s" % (cf, tuple(b.word())) for b, cf in terms),
                r["dimV0"], r["dimI0"], r["dimHom"], r.get("gen_is_map"), r.get("gen_nonzero_mod_image")))
            if mode != "formal" or len(terms) != 1:
                continue
            (b, cf), = terms
            (e, q), = list(cf.iterator_exp_coeff())
            pn = [(n, a) for n, a in zip(Bm.gr.names, e) if a and not n.startswith("x_")]
            D = Bm.K.base()
            bare = Bm.K.term(b, D(q))
            rb = Bm.hom(1, 0, Bm.gr.vec(bare.degree(check_if_homogeneous=True)), bare)
            log("   bare diagram: Hom %d, module map %s" % (rb["dimHom"], rb.get("gen_is_map")))
            ndiv = 1
            for _, a in pn:
                ndiv *= a + 1
            adm = {}
            if ndiv <= limit:
                for ex in itertools.product(*[range(a + 1) for _, a in pn]):
                    m = D(q)
                    for (n, _), x in zip(pn, ex):
                        m *= D(n) ** x
                    y = Bm.K.term(b, m)
                    ry = Bm.hom(1, 0, Bm.gr.vec(y.degree(check_if_homogeneous=True)), y)
                    adm[ex] = bool(ry.get("gen_is_map"))
                mins = [ex for ex, ok in adm.items() if ok and not any(
                    ok2 and ex2 != ex and all(u <= v for u, v in zip(ex2, ex)) for ex2, ok2 in adm.items())]
                # up-set check
                upset = all(adm[ex2] for ex, ok in adm.items() if ok for ex2 in adm
                            if all(u >= v for u, v in zip(ex2, ex)))
                fmt = lambda ex: "*".join("%s^%d" % (n, x) if x > 1 else n for (n, _), x in zip(pn, ex) if x) or "1"
                log("   exhaustive over %d divisors of lambda = %s: admissible set is an up-set %s; minimal elements: %s; "
                    "lambda / minimal = %s" % (ndiv, fmt(tuple(a for _, a in pn)), upset, [fmt(x) for x in mins],
                                               ["*".join(n if a - x == 1 else "%s^%d" % (n, a - x) for (n, a), x in zip(pn, mn) if a - x) or "1" for mn in mins]))
            else:
                # minimal elements by descent: all single divisions of lambda, and of every admissible lambda / v
                def ok(ex):
                    m = D(q)
                    for (n, _), x in zip(pn, ex):
                        m *= D(n) ** x
                    y = Bm.K.term(b, m)
                    return bool(Bm.hom(1, 0, Bm.gr.vec(y.degree(check_if_homogeneous=True)), y).get("gen_is_map"))
                top = tuple(a for _, a in pn)
                frontier, seen, minimal = [top], set(), []
                while frontier:
                    ex = frontier.pop()
                    if ex in seen:
                        continue
                    seen.add(ex)
                    down = [tuple(x - (i == j) for j, x in enumerate(ex)) for i in range(len(ex)) if ex[i]]
                    good = [d for d in down if ok(d)]
                    if not good:
                        minimal.append(ex)
                    frontier.extend(good)
                fmt = lambda ex: "*".join("%s^%d" % (n, x) if x > 1 else n for (n, _), x in zip(pn, ex) if x) or "1"
                log("   %d divisors > limit; descent through all admissible single divisions (%d monomials tested): "
                    "minimal admissible monomials %s; lambda / minimal = %s" % (
                        ndiv, len(seen), [fmt(x) for x in minimal],
                        ["*".join(n if a - x == 1 else "%s^%d" % (n, a - x) for (n, a), x in zip(pn, mn) if a - x) or "1" for mn in minimal]))
    log("DONE")


if __name__ == "__main__":
    main()
