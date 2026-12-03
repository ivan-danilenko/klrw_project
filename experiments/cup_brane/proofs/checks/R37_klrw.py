"""
R37 -- the operator identity of 37 at the level of ELEMENTS of A, with klrw products (R26b's Laurent wrapper
R26b_d2.Lau over alg.py), no polynomial representation in the check itself:
      Phi_TU * Phi_UV  ==  sum_D x_D(U) * Psi_D           (D the delta = 2 double cosets s_T -> s_V)
with Phi_TU = g_T psi_{d} psi_{w^U} g_U, Psi_D = g_T psi_{d_D} psi_{w^V} g_V built one generator at a time (bubble-sort
words, stored idempotents g_json), and the coordinates x_D(U) from the referee's operator computation (R37_lib):
  * --params: x_D(U) with all parameters kept (signed Laurent monomials), identity checked exactly over Q[params^{+-1}];
  * otherwise: x_D(U) at parameters 1, identity checked after specialising every parameter to 1 (a ring map; the
    stored basis of A stays a basis).
Sample: K 2-paths at whole pairs with b >= 1, half of them at pairs with b >= 2 (a delta = 2 coset with a same-colour
inversion) when such pairs exist; seed fixed.
Negative controls: (c1) one non-zero x_D negated; (c2) one Psi_D with psi_{w^V} omitted (where V's runs receive two
blocks); (c3) one Psi_D replaced by the push-pull of another coset of the same pair.  Each must break the identity.

    sage -python R37_klrw.py CASE K [--params] [--seed S]
"""
import os
import sys
import time
import random
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R37_lib as L  # noqa: E402
from R37_rule import solve_symbolic  # noqa: E402
from R26b_d2 import Lau  # noqa: E402
from sage.all import QQ  # noqa: E402
RL = L.RL
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def main():
    case, K = sys.argv[1], int(sys.argv[2])
    keep = "--params" in sys.argv
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 3790
    C = L.Case(case, keep=keep)
    R = C.R
    P = C.pairs()
    rnd = random.Random(seed)
    whole = [pr for pr, Us in P.items() if C.whole_pair(pr[0], pr[1], Us)]
    rnd.shuffle(whole)
    big, small = [], []
    for (T, V) in whole:
        b = sum(1 for c in C.cos(T, V) if c["delta"] == 2)
        if b >= 2 and len(big) < K:
            big.append((T, V))
        elif b == 1 and len(small) < K:
            small.append((T, V))
        if len(big) >= K and len(small) >= K:
            break
    paths = []
    for (T, V) in big[:K // 2] + small:
        U = rnd.choice(P[(T, V)])
        paths.append((T, U, V))
        if len(paths) >= K:
            break
    E = Lau(list(RL.CT[case]), RL.state_text(C.st[0]))
    gel = {}

    def g(X):
        if X not in gel:
            gel[X] = E.parse(C.P0["g_json"][X])
        return gel[X]

    def letters(s, word, x):
        for i in word:
            t = RL.apply_word_state(s, [i])
            x = E.mul(x, E.parse([{"right_state": RL.state_text(t), "word": [i], "dots": {}, "coeff": "1",
                                   "laurent": {}}]))
            s = t
        return x, s

    def pp(T, V, d, omit_w=False):
        s, v = C.st[T], C.st[V]
        x, s1 = letters(s, L.bubble_word(d), g(T))
        assert s1 == v
        if not omit_w:
            x, s2 = letters(v, L.bubble_word(L.block_rev(s, v, d)), x)
            assert s2 == v
        return E.mul(x, g(V))

    def spec1(x):
        out = defaultdict(lambda: QQ(0))
        for k, P_ in x.items():
            out[k] += sum(P_.values())
        return {k: c for k, c in out.items() if c}

    def lin(terms):
        """sum of (scalar, element); scalar = dict pexp -> coeff (Laurent) or a rational (parameters 1)"""
        acc = defaultdict(lambda: defaultdict(lambda: QQ(0)))
        for sc, el in terms:
            for kk, P_ in el.items():
                for pe, c in P_.items():
                    if keep:
                        for pe2, c2 in sc.items():
                            acc[kk][tuple(a + b for a, b in zip(pe, pe2))] += c * c2
                    else:
                        acc[kk][pe] += c * sc
        return E.clean(acc)

    def as_laurent(x):
        """x in Q(params) (signed monomial) -> {pexp (E.PN order): coeff}"""
        if x == 0:
            return {}
        n, d = x.numerator(), x.denominator()
        assert len(n.monomials()) == 1 and len(d.monomials()) == 1
        en, ed = n.exponents()[0], d.exponents()[0]
        c = QQ(n.coefficients()[0]) / QQ(d.coefficients()[0])
        gens = [str(v) for v in R.R.gens()]
        pe = [0] * len(E.PN)
        for i, nm in enumerate(gens):
            e = en[i] - ed[i]
            if e:
                assert nm in E.PN, nm
                pe[E.PN.index(nm)] += e
        return {tuple(pe): c}

    def equal(a, b):
        if keep:
            return E.clean(lin([({tuple([0] * len(E.PN)): QQ(1)}, a), ({tuple([0] * len(E.PN)): QQ(-1)}, b)])) == {}
        a1, b1 = spec1(a), spec1(b)
        return a1 == b1

    st = Counter()
    for (T, U, V) in paths:
        cs = C.cos(T, V)
        D2 = [c for c in cs if c["delta"] == 2]
        psis_op = [C.pushpull(T, V, c["d"]) for c in D2]
        path_op = C.path(T, U, V)
        if keep:
            x, why = solve_symbolic(R, psis_op, path_op, rnd)
            assert why == "ok", why
            xs = [as_laurent(a) for a in x]
        else:
            sols, _ = L.solve_points(R, psis_op, path_op, 2, rnd)
            assert sols[0] == sols[1] and sols[0] not in (None, "singular")
            xs = [QQ(a.numerator) / QQ(a.denominator) for a in sols[0]]
        lhs = E.mul(pp(T, U, C.arrow_coset(T, U)[0]["d"]), pp(U, V, C.arrow_coset(U, V)[0]["d"]))
        psis = [pp(T, V, c["d"]) for c in D2]
        rhs = lin(list(zip(xs, psis)))
        ok = equal(lhs, rhs)
        tag = "b=%d%s" % (len(D2), ", inversion coset" if any(c["ncc"] for c in D2) else "")
        st["%s: identity %s" % (tag, "HOLDS (exact)" if ok else "FAILS")] += 1
        nz = [j for j in range(len(D2)) if xs[j]]
        if not nz:
            st["(path with all coordinates 0: lhs == 0 %s)" % (lhs == {} or spec1(lhs) == {})] += 1
            continue
        j = nz[0]
        xs2 = list(xs)
        xs2[j] = ({k: -c for k, c in xs[j].items()} if keep else -xs[j])
        st["control c1 (x_D negated): %s" % ("detected" if not equal(lhs, lin(list(zip(xs2, psis)))) else
                                             "NOT detected")] += 1
        s, v = C.st[T], C.st[V]
        if L.fU(s, v, D2[j]["d"]) > 0:
            ps2 = list(psis)
            ps2[j] = pp(T, V, D2[j]["d"], omit_w=True)
            st["control c2 (psi_w omitted): %s" % ("detected" if not equal(lhs, lin(list(zip(xs, ps2)))) else
                                                   "NOT detected")] += 1
        else:
            st["control c2: vacuous (no merge)"] += 1
        others = [c for c in cs if c is not D2[j] and c["delta"] != 2] or [c for c in D2 if c is not D2[j]]
        if others:
            ps3 = list(psis)
            ps3[j] = pp(T, V, others[0]["d"])
            st["control c3 (wrong coset): %s" % ("detected" if not equal(lhs, lin(list(zip(xs, ps3)))) else
                                                 "NOT detected")] += 1
        else:
            st["control c3: vacuous (one coset only)"] += 1
        E.pc.clear()
        E.clear_klrw()
        log("  (%d, %d, %d) %s: %s" % (T, U, V, tag, ok))
    log("RESULT %s (%s): %d 2-paths" % (case, "parameters kept, exact Laurent" if keep else "parameters 1", len(paths)))
    for k, v in sorted(st.items()):
        log("   %s: %d" % (k, v))


if __name__ == "__main__":
    main()
