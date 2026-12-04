"""
R38 -- tests of 38 Lemmas 38.5, 38.6 and of the mechanism of Theorem 38.4, on full operators O = sum_pi c_pi f^pi on
V_s (left idempotent included) of push-pull elements Psi_D (delta = 2 self cosets of whole states).  Evaluation along a line through a point of the relevant locus:
values in the field F_p(eps) (sage), p = 2^61 - 1, the referee's own operator recursion (R38_lib conventions).

  (L5) Lemma 38.5: for random same-colour pairs a < b and P(eps) = P0 + eps*e_a with P0_a = P0_b (P0 otherwise
       generic): every eps*c_pi(P(eps)) is regular at eps = 0 (at most a simple pole) and the residues of c_pi and
       c_{tau pi} (tau = (a b)) add to 0.
  (L6) Lemma 38.6 with Lambda = the diagonal of the 2-cycles of d: P(eps) = P0 + eps*w (P0 generic on Lambda, w generic):
       f_v(eps) = Delta_Lambda(P(eps)) c_v(P(eps)) is regular at 0 and f_v(0) = sgn(v) f_e(0) for all v in W_Lambda.
  (T4) for O = Psi_D: f_d(0) != 0 (the non-vanishing at the heart of Theorem 38.4, here with D the only coset).
  controls: (n1) the trivial character instead of sgn must fail; (n2) the operator restricted to the classes of D only
       (not polynomial-preserving) must violate (L6) or (L5) somewhere.

    sage -python R38_lemmas.py CASE NTYPES [--seed S]
"""
import os
import sys
import time
import gzip
import json
import random
import itertools
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R38_lib as L  # noqa: E402
from sage.all import GF, PolynomialRing  # noqa: E402
T0 = time.time()
Fp = GF(L.PR)
RE = PolynomialRing(Fp, "eps")
FE = RE.fraction_field()
EPS = FE(RE.gen())


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def op_field(s, gens, P, par, scalar):
    """operator of the generator sequence at the point P (entries in FE): dict pi -> FE value"""
    n = len(s)
    sts = L.states_along(s, gens)
    cur = {tuple(range(n)): FE(scalar)}
    for idx in range(len(gens) - 1, -1, -1):
        g = gens[idx]
        st = sts[idx]
        new = defaultdict(lambda: FE(0))
        if g[0] == "x":
            for sg, v in cur.items():
                new[sg] += P[sg[g[1]]] * v
        else:
            j = g[1]
            a, b = st[j], st[j + 1]
            for sg, v in cur.items():
                ssw = list(sg)
                ssw[j], ssw[j + 1] = sg[j + 1], sg[j]
                ssw = tuple(ssw)
                yj, yj1 = P[sg[j]], P[sg[j + 1]]
                if a > 0 and a == b:
                    cf = FE(par.r[a]) / (yj - yj1)
                    new[sg] += cf * v
                    new[ssw] -= cf * v
                elif L.key(a) < L.key(b):
                    new[ssw] += v
                else:
                    new[ssw] += par.Q(b, a, yj, yj1) * v
        cur = {k: v for k, v in new.items() if v != 0}
    return cur


class ParF:
    def __init__(self, cs):
        self.r = {c: Fp(1) for c in range(1, cs.n + 1)}
        self.u = {c: Fp(1) for c in range(1, cs.n + 1)}
        self.t = {e: Fp(1) for e in cs.adj}
        self.adj = cs.adj

    def Q(self, b, a, yl, yr):
        if b > 0 and a > 0:
            if b != a and (b, a) in self.adj:
                return self.t[(b, a)] * yl + self.t[(a, b)] * yr
            return FE(1)
        if b > 0 and a < 0:
            return self.u[b] * yl if b == -a else FE(1)
        if b < 0 and a > 0:
            return self.u[a] * yr if a == -b else FE(1)
        return FE(1)


def val(f):
    if f == 0:
        return 10 ** 9
    return f.numerator().valuation() - f.denominator().valuation()


def at0(f):
    if f == 0:
        return Fp(0)
    n, d = f.numerator(), f.denominator()
    return n(0) / d(0)


def perm_sign(v, C):
    sg = 1
    for (p, q) in C:
        if v[p] == q:
            sg = -sg
    return sg


def main():
    name, K = sys.argv[1], int(sys.argv[2])
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 3838
    rnd = random.Random(seed)
    cs = L.case(name)
    par = ParF(cs)
    z = json.load(gzip.open(os.path.join(HERE, "26_data", "iso_%s.json.gz" % name), "rt"))
    cl = z["classes"]
    idx = list(range(len(cl)))
    rnd.shuffle(idx)
    st = Counter()
    done = 0
    for i in idx:
        if done >= K:
            break
        s = L.parse(cl[i][0])
        cos = [D for D in L.double_cosets(cs.adj, s, s) if D["delta"] == 2]
        if not cos:
            continue
        done += 1
        n = len(s)
        blacks = [p for p in range(n) if s[p] > 0]
        # elements: Psi_D for every delta = 2 coset
        ops = [("Psi", D["d"]) for D in cos]
        for kind, d in ops:
            # ---- Lambda = diagonal of the 2-cycles of d
            C = [(p, d[p]) for p in range(n) if d[p] > p]
            P0 = [Fp(rnd.randrange(1, L.PR)) for _ in range(n)]
            for (p, q) in C:
                P0[q] = P0[p]
            w = [Fp(rnd.randrange(1, L.PR)) for _ in range(n)]
            P = [FE(P0[k]) + EPS * w[k] for k in range(n)]
            a1, g1 = L.idem_mod(s, L.ParamsMod(cs, ones=True))
            gens = g1 + [("psi", j) for j in L.bubble_word(d)] + \
                [("psi", j) for j in L.bubble_word(L.block_reversal(s, s, d))] + g1
            O = op_field(s, gens, P, par, a1)
            DL = FE(1)
            for (p, q) in C:
                DL *= (P[p] - P[q])
            WL = []
            for bits in itertools.product((0, 1), repeat=len(C)):
                v = list(range(n))
                for bt, (p, q) in zip(bits, C):
                    if bt:
                        v[p], v[q] = q, p
                WL.append(tuple(v))
            fv = {v: DL * O.get(v, FE(0)) for v in WL}
            reg = all(val(f) >= 0 for f in fv.values())
            st["(L6) Delta_Lambda c_v regular on Lambda (all v in W_Lambda): %s" % ("yes" if reg else "NO")] += 1
            if reg:
                e = tuple(range(n))
                f0 = {v: at0(f) for v, f in fv.items()}
                ok = all(f0[v] == perm_sign(v, C) * f0[e] for v in WL)
                st["(L6) rho(c_v) = sgn(v) rho(c_e): %s" % ("yes" if ok else "NO")] += 1
                triv = all(f0[v] == f0[e] for v in WL)
                st["(n1) trivial character instead: %s" % ("fails (detected)" if not triv else "holds (not detected)")] += 1
                st["(T4) rho(c_d) != 0 for Psi_D: %s" % ("yes" if f0[tuple(d)] != 0 else "NO")] += 1
            # (n2): the D-part only (classes in D), as an operator -- not polynomial-preserving in general
            Dset = set()
            for pi in O:
                if L.run_minimal_of(s, s, pi) == tuple(d):
                    Dset.add(pi)
            fvD = {v: DL * O.get(v, FE(0)) if v in Dset else FE(0) for v in WL}
            regD = all(val(f) >= 0 for f in fvD.values())
            okD = regD and all(at0(fvD[v]) == perm_sign(v, C) * at0(fvD[tuple(range(n))]) for v in WL)
            st["(n2) D-part alone satisfies (L6): %s" % ("no (detected)" if not okD else "yes (not detected)")] += 1
            # ---- (L5): a random same-colour pair a < b
            pairs = [(a, b) for a in blacks for b in blacks if a < b and s[a] == s[b]]
            for (a, b) in rnd.sample(pairs, min(2, len(pairs))):
                Q0 = [Fp(rnd.randrange(1, L.PR)) for _ in range(n)]
                Q0[b] = Q0[a]
                Pe = [FE(Q0[k]) for k in range(n)]
                Pe[a] = Pe[a] + EPS
                O2 = op_field(s, gens, Pe, par, a1)
                simple = all(val(c) >= -1 for c in O2.values())
                st["(L5) at most simple poles along y_a = y_b: %s" % ("yes" if simple else "NO")] += 1
                res = {pi: at0(EPS * c) for pi, c in O2.items()}
                okr = True
                for pi, r in res.items():
                    tp = tuple(b if pi[k] == a else a if pi[k] == b else pi[k] for k in range(n))
                    if r + res.get(tp, Fp(0)) != 0:
                        okr = False
                st["(L5) residues of c_pi and c_{tau pi} add to 0: %s" % ("yes" if okr else "NO")] += 1
                nres = sum(1 for r in res.values() if r != 0)
                st["(L5) non-vacuous (some non-zero residue)"] += (nres > 0)
        if done % 20 == 0:
            log("%d types" % done)
    log("RESULT %s" % name)
    for k, v in sorted(st.items()):
        print("   %s: %d" % (k, v))


if __name__ == "__main__":
    main()
