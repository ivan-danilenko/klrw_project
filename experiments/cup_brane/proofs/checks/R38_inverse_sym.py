"""
R38 -- does the identity component see the difference between D and D^{-1}?  Test of the observation made at the
E_7 counterexample (R38_kernel.py): Id(Psi_D) = Id(Psi_{D^{-1}}) for self double cosets D != D^{-1}.

At random whole states (first state of the class, 26_data/iso_CASE.json.gz) every self double coset D with
D != D^{-1} (i.e. d^{-1} != d) and length(d) <= LMAX: identity components (pruned, R38_lib.id_component_mod; left
idempotent omitted) of Psi_D and Psi_{D^{-1}} at 3 random points mod p, with random parameter values (--params) or 1.
Control: Id(Psi_D) against Id(Psi_{D'}) for another coset D' of the same delta (should differ).

    python3 R38_inverse_sym.py CASE NTYPES [--lmax L] [--params] [--seed S]
"""
import os
import sys
import gzip
import json
import random
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R38_lib as L  # noqa: E402


def main():
    name, K = sys.argv[1], int(sys.argv[2])
    lmax = int(sys.argv[sys.argv.index("--lmax") + 1]) if "--lmax" in sys.argv else 16
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 3838
    keep = "--params" in sys.argv
    rnd = random.Random(seed)
    cs = L.case(name)
    cl = json.load(gzip.open(os.path.join(HERE, "26_data", "iso_%s.json.gz" % name), "rt"))["classes"]
    st = Counter()
    for i in rnd.sample(range(len(cl)), min(K, len(cl))):
        s = L.parse(cl[i][0])
        n = len(s)
        cos = L.double_cosets(cs.adj, s, s)
        dset = {D["d"]: D for D in cos}
        par = L.ParamsMod(cs, rnd, ones=not keep)
        Ps = [L.rand_point_mod(n, rnd) for _ in range(3)]
        cache = {}

        def idv(d):
            if d not in cache:
                sc, gens = L.pushpull_mod(s, s, d, par, left_g=False)
                cache[d] = L.id_component_mod(s, gens, Ps, par, sc)
            return cache[d]
        for D in cos:
            d = D["d"]
            if L.length(d) > lmax:
                continue
            dinv = [None] * n
            for p, q in enumerate(d):
                dinv[q] = p
            dinv = tuple(dinv)
            if dinv == d:
                continue
            assert dinv in dset and dset[dinv]["delta"] == D["delta"]
            if dinv < d:
                continue           # each pair once
            a, b = idv(d), idv(dinv)
            st["pairs {D, D^-1}, D != D^-1, delta %s: Id(Psi_D) = Id(Psi_D^-1): %s" % (
                D["delta"] if D["delta"] <= 6 else ">6", "yes" if a == b else "NO")] += 1
            st["Id(Psi_D) non-zero"] += any(a)
            others = [E["d"] for E in cos if E["delta"] == D["delta"] and E["d"] not in (d, dinv)
                      and L.length(E["d"]) <= lmax]
            if others:
                o = idv(rnd.choice(others))
                st["control: Id(Psi_D) = Id(Psi_D') for another coset of the same delta: %s" % (
                    "yes (not detected)" if o == a else "no (detected)")] += 1
    print("RESULT %s (parameters %s, lmax %d)" % (name, "random" if keep else "1", lmax))
    for k, v in sorted(st.items()):
        print("   %s: %d" % (k, v))


if __name__ == "__main__":
    main()
