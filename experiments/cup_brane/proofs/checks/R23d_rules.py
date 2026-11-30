"""
R23d (referee of 23, round 4, section 16.1 "Rules" and "Signs on the commuting squares") -- recount from the stored file
23_data/closed_A3_w2.json, plain python.

    python3 R23d_rules.py [FILE]

  * idempotent kinds and their actual Laurent coefficients;
  * representative states: number of black strands between the two red strands vs dim K_T; the homological degree of
    the minres summand the representative was taken from, vs codim K_T;
  * lambda values, 2-cycle products kappa; the 21 pairs whose arrows are one red-black crossing in both directions and
    the rule "kappa = -1 iff the crossing is with the right red strand";
  * squares: counts of (sigma, eps, hol), hol = -sigma*eps, the types at the sigma = -1 squares;
  * Laurent monomials of lambda: number of arrows with trivial monomial, number of distinct monomials.
"""
import os
import sys
import json
from collections import Counter
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "23_data", "closed_A3_w2.json")
d = json.load(open(FILE))
types = d["types"]
DIM = {"X": 4, "D": 3, "Q": 2, "A": 2, "B": 2, "C": 1, "p": 0}


def dimK(n):
    return DIM[n[0]]


print("file", os.path.basename(FILE))
# idempotents
kinds = Counter()
for n, v in types.items():
    g = v["idempotent"]
    desc = tuple(sorted((len(t["word"]), t["coeff"], tuple(sorted(t["laurent"].items()))) for t in g))
    kinds[(v["idempotent_kind"], desc)] += 1
print("idempotent kinds (kind, (word length, coeff, laurent) per term): count")
for k, c in sorted(kinds.items(), key=str):
    print("   ", k, c)
# representative states
bad_between, bad_h, hs = [], [], Counter()
for n, v in types.items():
    toks = v["state"].split()
    reds = [i for i, t in enumerate(toks) if t.startswith("W")]
    between = reds[1] - reds[0] - 1
    if between != dimK(n):
        bad_between.append((n, v["state"]))
    codim = 4 - dimK(n)
    hs[(v["minres_h"] == codim, v["idempotent_kind"])] += 1
    if v["minres_h"] != codim:
        bad_h.append((n, codim, v["minres_h"], v["idempotent_kind"]))
print("black strands between the reds = dim K_T: %d / %d (failures %s)" % (len(types) - len(bad_between), len(types), bad_between))
print("representative taken from the minres summand with h = codim K_T: %d / %d; (h == codim, kind): %s" % (
    len(types) - len(bad_h), len(types), dict(hs)))
print("   types with h != codim (name, codim, h, kind): %s" % bad_h)
# lambda and kappa
lam = {tuple(k.split("->")): Fraction(v) for k, v in d["lam"].items()}
print("lambda values: %s" % dict(Counter(str(v) for v in lam.values())))
kap = {}
for (s, t), v in lam.items():
    if (t, s) in lam and s < t:
        kap[(s, t)] = v * lam[(t, s)]
print("kappa over %d unordered pairs: %s" % (len(kap), dict(Counter(str(v) for v in kap.values()))))
# single red-black crossings
arrows = d["arrows"]
byp = {}
for k, v in arrows.items():
    byp[(v["klrw_from"], v["klrw_to"])] = v
single = []
for (s, t) in kap:
    # representation arrows s->t and t->s; klrw elements: from = target of the rep arrow
    a1 = arrows.get("%s->%s" % (s, t))
    a2 = arrows.get("%s->%s" % (t, s))
    sides = []
    for a in (a1, a2):
        w = a["basis_braid"]
        if len(w) != 1:
            sides.append(None)
            continue
        toks = types[a["klrw_from"]]["state"].split()
        i = w[0] - 1
        pair = (toks[i], toks[i + 1])
        reds = [j for j, x in enumerate(toks) if x.startswith("W")]
        if not any(x.startswith("W") for x in pair):
            sides.append(None)
            continue
        r = i if toks[i].startswith("W") else i + 1
        sides.append("left" if r == reds[0] else "right")
    if None not in sides:
        single.append(((s, t), sides, kap[(s, t)]))
agree = sum(1 for (_, sides, k) in single if len(set(sides)) == 1 and ((sides[0] == "right") == (k == -1)))
print("pairs with a single red-black crossing in both directions: %d; same red strand both ways: %d; "
      "kappa = -1 iff right red: %d; (side, kappa): %s" % (
          len(single), sum(1 for x in single if len(set(x[1])) == 1), agree,
          dict(Counter((x[1][0] if len(set(x[1])) == 1 else "mixed", str(x[2])) for x in single))))
# squares
sq = d["squares"]
print("squares: %d; (sigma, eps, hol): %s" % (len(sq), dict(Counter((q["sigma"], q["eps"], q["hol"]) for q in sq))))
okhol = sum(1 for q in sq if q["eps"] != "None" and Fraction(q["hol"]) == -Fraction(q["sigma"]) * Fraction(q["eps"]))
print("   hol = -sigma*eps: %d / %d" % (okhol, len(sq)))
neg = [q for q in sq if q["sigma"] == "-1"]
print("   sigma = -1 squares (T1, T3, via; idempotent kinds of T1, T3, via):")
for q in neg:
    print("     ", q["T1"], q["T3"], q["via"], types[q["T1"]]["idempotent_kind"], types[q["T3"]]["idempotent_kind"],
          [types[x]["idempotent_kind"] for x in q["via"]])
ser = [n for n, v in types.items() if v["idempotent_kind"] != "e_s"]
serC = [n for n in ser if n[0] == "C"]
print("   Serre types: %d (%s); curve types among them: %d" % (len(ser), sorted(ser), len(serC)))
sqSS = [q for q in sq if q["T1"] in ser and q["T3"] in ser]
print("   squares with both ends Serre types: %d, of which sigma = -1: %d" % (len(sqSS), sum(1 for q in sqSS if q["sigma"] == "-1")))
sqSC = [q for q in sq if q["T1"] in serC and q["T3"] in serC]
print("   squares with both ends Serre CURVE types: %d, of which sigma = -1: %d" % (len(sqSC), sum(1 for q in sqSC if q["sigma"] == "-1")))
# Laurent monomials
lm = Counter(tuple(sorted(v["laurent_of_lambda"].items())) for v in arrows.values())
print("Laurent monomials of lambda: trivial on %d arrows; %d distinct non-trivial monomials; top: %s" % (
    lm.get((), 0), len([k for k in lm if k]), lm.most_common(4)))
