"""
R16 -- the negative claim of 16 Sec. 5 item 1: "G_BC/mu0 is not polynomial at sl_6 omega_3 step 0 (144 of 528
coefficients not divisible by mu0; at 435234123: 15 of 66)".  Reads 16_data/onestack_*.json (Y side, R-tilde = G_BC
as a one-stack map), mu0 = coefficient of the bare move at the empty vertex, counts the terms whose coefficient
(parameter monomial x dots) is not divisible by mu0; reports the distribution of the non-divisible terms by source
size, by the missing factor (gcd), and whether the terms contain dots.

    python3 R16_mu0div.py FILE...
"""
import json, sys
from collections import Counter
from fractions import Fraction


def divides(mu, mono):
    return all(mono.get(k, 0) >= e for k, e in mu.items())


for path in sys.argv[1:]:
    d = json.load(open(path))
    for r in d["results"]:
        if "maps" not in r:
            continue
        rec = r["record"]
        Y = rec["Y"]
        R = r["maps"]["Y"]["R"]
        base = [c for c in R if c["src"] == [] and len(c["tgt"]) == 1]
        bare = base[0]["terms"][0]
        mu = {k: v for k, v in bare["mono"].items() if not k.startswith("x_")}
        n = 0
        bad = []
        for comp in R:
            for t in comp["terms"]:
                n += 1
                mono = {k: v for k, v in t["mono"].items() if not k.startswith("x_")}
                if not divides(mu, mono):
                    missing = tuple(sorted((k, e - mono.get(k, 0)) for k, e in mu.items() if mono.get(k, 0) < e))
                    dots = any(k.startswith("x_") for k in t["mono"])
                    bad.append((len(comp["src"]), missing, dots, len(comp["tgt"]) - len(comp["src"])))
        print("%s: Y word %s N=%s mu0=%s*%s: %d terms, %d not divisible by mu0" % (
            path.split("/")[-1], Y["word"], Y["N"], bare["coeff"], mu, n, len(bad)))
        print("   missing factors:", Counter(b[1] for b in bad).most_common(6))
        print("   by source size:", sorted(Counter(b[0] for b in bad).items()), " with dots:", sum(b[2] for b in bad))
