"""
R09 referee: the H_0 non-triviality criterion of 12 §0, implemented independently, applied to the Rule 2.1 map
(R09_rule21.make_G) at Theorem-2.3 steps of new cases, with a positive control (a null-homotopic map d h - h d
built from a random homogeneous h must be detected as lying in the span).

Criterion: if G = d h - h d (first-then), then G(empty -> empty) = - sum_{|w'| = 1} h(empty, w') d_J(w', empty);
so if G(empty -> empty) is not in  sum_{|w'|=1} e_empty A e_{w'} d_J(w', empty)  (finite-dimensional over QQ in a
fixed degree), G is not null-homotopic.

    python3 R09_h0.py TYPE RANK NODE [--steps i,j]
"""
import sys
import os
import random
import importlib
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("12_lib")
R21 = importlib.import_module("R09_rule21")
from sage.all import matrix, vector, QQ, ZZ  # noqa: E402


def log(*a):
    print(*a, flush=True)


class Monos:
    """monomials in the base ring (dots and parameters) of a given degree, by a positive functional"""

    def __init__(self, ctx, state):
        self.ctx = ctx
        self.gens = list(ctx.D.gens())
        e = ctx.Braid._element_constructor_(state, ())
        self.vec = [ctx.KLRW.term(e, g).degree(check_if_homogeneous=True)._vector_() for g in self.gens]
        # positive weights: dots 2, r 1, t 2, u 2 (consistent: q=1, sigma=1, delta=0, eps=1 on (F2))
        w = []
        for g in self.gens:
            s = str(g)
            w.append(2 if s.startswith("x_") else 1 if s.startswith("r_") else 2)
        M = matrix(QQ, self.vec)
        self.f = M.solve_right(vector(QQ, w))
        assert all(M.row(i) * self.f == w[i] for i in range(len(w)))
        self.w = w
        self.cache = {}

    def of_degree(self, deg):
        """dot monomial (enumerated, total weight bounded) x parameter monomial (unique by the independence of the
        parameter degrees: solved exactly, must be a non-negative integer vector)"""
        v = vector(QQ, deg._vector_())
        key = tuple(v)
        if key in self.cache:
            return self.cache[key]
        # number of dots is fixed by the degree: g = functional with g(dot) = 1, g(parameter) = 0 (the q-coefficient / 2)
        dots = [i for i, g in enumerate(self.gens) if str(g).startswith("x_")]
        pars = [i for i, g in enumerate(self.gens) if not str(g).startswith("x_")]
        if not hasattr(self, "g"):
            M = matrix(QQ, self.vec)
            self.g = M.solve_right(vector(QQ, [1 if i in dots else 0 for i in range(len(self.gens))]))
        nd = v * self.g
        Mp = matrix(QQ, [self.vec[i] for i in pars])
        out = []
        if nd in ZZ and nd >= 0:
            import itertools as _it
            for combo in _it.combinations_with_replacement(range(len(dots)), int(nd)):
                exps = [0] * len(dots)
                for i in combo:
                    exps[i] += 1
                rest = v - sum((e * vector(QQ, self.vec[dots[i]]) for i, e in enumerate(exps)), vector(QQ, [0] * len(v)))
                try:
                    sol = Mp.solve_left(rest)
                except ValueError:
                    continue
                if all(x in ZZ and x >= 0 for x in sol):
                    out.append((exps, [int(x) for x in sol]))
        res = []
        for de, pe in out:
            m = self.ctx.D.one()
            for i, e in zip(dots, de):
                m *= self.gens[i] ** e
            for i, e in zip(pars, pe):
                m *= self.gens[i] ** e
            res.append(m)
        self.cache[key] = res
        return res


def span_test(step, g, return_gens=False):
    S, T, ctx = step.S, step.T, step.ctx
    E = frozenset()
    degg = g.degree(check_if_homogeneous=True)
    MO = Monos(ctx, S.state(E))
    gens = []
    hgens = []
    for q in T.slots:
        w1 = frozenset([q])
        dx = T.d(w1).get(E)
        if dx is None:
            continue
        need = degg - dx.degree(check_if_homogeneous=True)
        for br in ctx.Braid.braids_by_states(S.state(E), T.state(w1)):
            bdeg = ctx.KLRW.braid_degree(br)
            for m in MO.of_degree(need - bdeg):
                h = ctx.KLRW.term(br, m)
                hgens.append((w1, h))
                gens.append(h * dx)
    keys = {}

    def vec(x):
        out = {}
        for b, cf in x:
            for e, c in cf.iterator_exp_coeff():
                k = (b.word(), tuple(e))
                if k not in keys:
                    keys[k] = len(keys)
                out[keys[k]] = c
        return out
    cols = [vec(x) for x in gens]
    tv = vec(g)
    if not cols:
        return True, 0, hgens
    A = matrix(QQ, len(keys), len(cols), {(i, j): c for j, col in enumerate(cols) for i, c in col.items()}, sparse=True)
    b = vector(QQ, len(keys), tv, sparse=True)
    try:
        A.solve_right(b)
        return False, len(cols), hgens
    except ValueError:
        return True, len(cols), hgens


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opts = sys.argv[1:]
    t, rank, node = args[0], int(args[1]), int(args[2])
    which = [int(x) for x in opts[opts.index("--steps") + 1].split(",")] if "--steps" in opts else None
    P = L.Poset.minuscule(t, rank, node)
    ctx = L.Ctx(P)
    rng = random.Random(3)
    for n, (J, p) in enumerate(P.adjacent_steps()):
        if which is not None and n not in which:
            continue
        mult, mfJ, mfK, Kp = R21.classify(P, J, p)
        if not (mult == 1 and (mfJ and mfK or "--unique" in opts)):
            continue
        step = L.StepData(ctx, J, p)
        R = R21.rule(P, frozenset(J), Kp, p)
        G = R21.make_G(step, R)
        g = G(frozenset())[frozenset()]
        nontriv, ncols, hgens = span_test(step, g)
        # positive control: G0 = (d h - h d)(empty -> empty) = - h(empty, w') d_J(w', empty) for random h of the degree
        if hgens:
            comb = ctx.zero
            for (w1, h) in rng.sample(hgens, min(3, len(hgens))):
                comb += rng.choice([1, -1, 2]) * h * step.T.d(w1)[frozenset()]
            ctrl, _, _ = span_test(step, -comb) if not comb.is_zero() else (False, 0, None)
        else:
            ctrl = None
        log("step %d J=%s p=%s (blocks multiplicity-free: %s): G(empty->empty) not in span -> %s (span of %d generators); control (null-homotopic) detected in span: %s"
            % (n, ",".join(sorted(J, key=lambda q: int(q[1:]))) or "-", p, mfJ and mfK, nontriv, ncols, (ctrl is False) if ctrl is not None else "n/a"))


if __name__ == "__main__":
    main()
