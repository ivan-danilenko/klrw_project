"""
23, round 5 -- the arrow scalars lambda (23_closedD.py --geom ihcanon) with the CANONICAL geometric maps of 23_canon.py:
are they +-1 up to the trivial rescalings, on the arrows whose geometric map is canonically normalised (restriction:
1 -> 1; Gysin: 1 -> [K]), the other arrows (mu-pairs, and Gysin maps into components without a fixed point over which both
resolutions are local isomorphisms) being free?

Method: p = 2q + 1 a safe prime; lambda = +-1 * (c mu_t / mu_s) for all canonical arrows  <=>  the linear system
    dlog(lambda_{s->t}) = gamma + l_t - l_s   (mod q)
over the canonical arrows is solvable (the sign -1 has dlog q = 0 mod q).  If so, the residual signs
eps = lambda / (c mu_t / mu_s) in {+-1} are computed, and the gauge-invariant sign data reported: the 2-cycle products
kappa = eps(s->t) eps(t->s) on divisor pairs (invariant: vertex gauge cancels, c^2 = 1) and the holonomy on commuting
squares (compared with -sigma, sigma the KLRW sign of the square, 23_closedD.py), and a search for a rule for kappa.

    sage -python 23_scalars.py CASE
"""
import os
import sys
import json
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
from sage.all import GF, matrix, vector  # noqa: E402


def main():
    case = sys.argv[1]
    d = json.load(open(os.path.join(HERE, "23_data", "closedD_%s_ihcanon.json" % case)))
    G = json.load(open(os.path.join(HERE, "23_data", "ihcanon_%s.json" % case)))
    p = d["p"]
    q = (p - 1) // 2
    F = GF(p)
    gen = F.multiplicative_generator()
    kind = G["kind"]
    lam = {k: F(v) for k, v in d["lam"].items()}
    canon = sorted(k for k in lam if kind.get(k) in ("restriction", "gysin"))
    free = sorted(k for k in lam if k not in canon)
    nodes = sorted(d["types"])
    ni = {nm: i for i, nm in enumerate(nodes)}
    Fq = GF(q)
    rows, rhs = [], []
    for k in canon:
        s, t = k.split("->")
        r = [0] * (len(nodes) + 1)
        r[ni[t]] += 1
        r[ni[s]] -= 1
        r[-1] = 1
        rows.append(r)
        rhs.append(int(lam[k].log(gen)) % q)
    E = matrix(Fq, rows)
    Y = vector(Fq, rhs)
    rk = E.rank()
    ok = E.augment(Y.column()).rank() == rk
    print("%s: %d arrows: canonical %d (restriction %d, Gysin %d), free %d (%s); system rank %d on %d unknowns; "
          "lambda = +-1 up to trivial rescalings on all canonical arrows: %s" % (
              case, len(lam), len(canon), sum(1 for k in canon if kind[k] == "restriction"),
              sum(1 for k in canon if kind[k] == "gysin"), len(free), dict(Counter(kind.get(k, "?") for k in free)), rk,
              len(nodes) + 1, ok))
    if not ok:
        # how many arrows can be satisfied?  greedy: drop arrows of the most frequent inconsistent cycles (report only)
        return
    sol = E.solve_right(Y)
    # exponentiate: mu_T = g^{2 l_T}? we need c, mu with c mu_t / mu_s = +- lambda: work with logs mod p-1: lift l mod q
    # to an integer; the residual lambda / g^{gamma + l_t - l_s} has dlog = 0 mod q, i.e. is +-1 ... but only if the lift
    # is consistent mod 2 as well -- it is: we only claim +-1, and g^{x} for x = (lift mod q) gives residual g^{k q} = +-1.
    lv = [int(x) for x in sol]
    eps = {}
    for k in canon:
        s, t = k.split("->")
        e = lv[-1] + lv[ni[t]] - lv[ni[s]]
        res = lam[k] / gen ** e
        assert res in (F(1), F(-1)), (k, res)
        eps[k] = 1 if res == 1 else -1
    print("   residual signs on canonical arrows: %s" % dict(Counter(eps.values())))
    # 2-cycles
    kap = {}
    for k in canon:
        s, t = k.split("->")
        k2 = "%s->%s" % (t, s)
        if k2 in eps and s < t:
            kap[(s, t)] = eps[k] * eps[k2]
    print("   2-cycle products kappa on canonical divisor pairs (gauge invariant): %s" % dict(Counter(kap.values())))
    # squares: holonomy eps(T3->A) eps(A->T1) / (eps(T3->B) eps(B->T1)) vs KLRW sigma
    sq = Counter()
    for qd in d["squares"]:
        T1, (A, B), T3 = qd["T1"], qd["via"], qd["T3"]
        ks = ["%s->%s" % (A, T1), "%s->%s" % (T3, A), "%s->%s" % (B, T1), "%s->%s" % (T3, B)]
        if not all(k in eps for k in ks):
            sq["free arrow"] += 1
            continue
        hol = eps[ks[0]] * eps[ks[1]] * eps[ks[2]] * eps[ks[3]]
        sig = 1 if qd["sigma"] == "1" else (-1 if qd["sigma"] == "-1" else None)
        sq[("hol", hol, "sigma", sig, "hol = -sigma" if sig is not None and hol == -sig else "")] += 1
    print("   commuting squares (all four arrows canonical): %s" % dict(sq))
    json.dump(dict(case=case, eps=eps, kappa={"%s|%s" % k: v for k, v in kap.items()}, free=free),
              open(os.path.join(HERE, "23_data", "scalars_%s.json" % case), "w"))


if __name__ == "__main__":
    main()
