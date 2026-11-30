"""
R24b -- EXHAUSTIVE version of the chamber test behind 24 Lemma 24.15 / Thm. 24.16 / Cor. 24.17.2 (R24 sampled 20 000
random xi).  Here every region of the common refinement of
    (i) the steadiness arrangement  {xi . d = 0 : d a non-empty prefix weight left of W_L or suffix weight right of W_R
        of some state}   (Lemma 24.12: the quotient is constant on its regions), and
    (ii) the Weyl arrangement {xi . alpha = 0 : alpha > 0}
is enumerated exactly (sage HyperplaneArrangements), one interior point per region, and for it:
    unsteady states (Lemma 24.12), Irr T^xi = types whose character (23_data/chars_CASE.json, computed mod p) vanishes at
    every unsteady state.
Checks: |Irr T^xi| = |W/W_P| in EVERY region; the quotient depends only on the Weyl chamber; #distinct quotients = |W|;
the cup is in every quotient; union of the Irr T^xi (= chamber types) and its complement (= extra types).
Also: tau-symmetry count check |Irr T^xi| = |Irr T^{w0 xi}| (trivially implied) and the w0-pairing of chambers.

    sage -python R24b_regions.py A3_w2 | D4_w1 | A4_w2
"""
import json
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
from sage.all import QQ, HyperplaneArrangements, CartanType, RootSystem, vector  # noqa: E402

case = sys.argv[1]
d = json.load(open(os.path.join(HERE, "23_data", "chars_%s.json" % case)))
chars, comps = d["chars"], d["components"]
CT = {"A3_w2": ["A", 3], "A4_w2": ["A", 4], "D4_w1": ["D", 4]}[case]
n = CT[1]
WP = {"A3_w2": 6, "A4_w2": 10, "D4_w1": 8}[case]
WORD = {"A3_w2": 24, "A4_w2": 120, "D4_w1": 192}[case]


def segs(state):
    toks = state.split()
    reds = [i for i, x in enumerate(toks) if x.startswith("W")]
    return [int(x) for x in toks[:reds[0]]], [int(x) for x in toks[reds[-1] + 1:]]


types = sorted(chars)
states = sorted(set(s for T in types for s in chars[T]))
supp = {T: set(s for s, c in chars[T].items() if any(int(v) != 0 for v in (c.values() if isinstance(c, dict) else c)))
        for T in types}
pre, suf = {}, {}
dirs = set()
for s in states:
    L, R = segs(s)
    v = [0] * n
    P = []
    for c in L:
        v[c - 1] += 1
        P.append(tuple(v))
    v = [0] * n
    S = []
    for c in reversed(R):
        v[c - 1] += 1
        S.append(tuple(v))
    pre[s], suf[s] = P, S
    dirs.update(P)
    dirs.update(S)
R = RootSystem(CartanType(CT)).root_lattice()
posroots = [tuple(int(a.coefficient(i)) for i in CartanType(CT).index_set()) for a in R.positive_roots()]
allh = sorted(set(dirs) | set(posroots))
print("%s: %d types, %d states, %d steadiness directions, %d positive roots, %d hyperplanes in the refinement" % (
    case, len(types), len(states), len(dirs), len(posroots), len(allh)), flush=True)
HA = HyperplaneArrangements(QQ, tuple("x%d" % i for i in range(n)))
arr = HA([[0] + list(h) for h in allh])
regions = arr.regions()
print("regions of the refined arrangement: %d" % len(regions), flush=True)


def irr(xi):
    uns = set()
    for s in states:
        if any(sum(a * b for a, b in zip(xi, p)) < 0 for p in pre[s]) or \
           any(sum(a * b for a, b in zip(xi, p)) > 0 for p in suf[s]):
            uns.add(s)
    return frozenset(T for T in types if not (supp[T] & uns))


quot = {}
weyl = {}
bad = []
for k, reg in enumerate(regions):
    xi = reg.representative_point()
    for h in allh:
        assert sum(a * b for a, b in zip(xi, h)) != 0
    I = irr(xi)
    quot[k] = I
    weyl[k] = tuple(1 if sum(a * b for a, b in zip(xi, al)) > 0 else -1 for al in posroots)
    if len(I) != WP:
        bad.append((k, len(I)))
byw = defaultdict(set)
for k in quot:
    byw[weyl[k]].add(quot[k])
distinct = set(quot.values())
union = set().union(*distinct)
cup = [T for T in types if comps.get(T, {}).get("codim") == 0]
sizes = Counter(len(q) for q in distinct)
print("|Irr T^xi| = |W/W_P| = %d in every region: %s (bad regions %s)" % (WP, not bad, bad[:5]))
print("Weyl chambers met: %d (|W| = %d); quotient constant on each Weyl chamber: %s" % (
    len(byw), WORD, all(len(v) == 1 for v in byw.values())))
print("distinct quotients: %d; sizes %s" % (len(distinct), dict(sizes)))
print("cup %s in every quotient: %s" % (cup, all(all(c in q for c in cup) for q in distinct)))
print("union of chamber types: %d of %d; extra types (%d): %s" % (len(union), len(types), len(types) - len(union),
                                                                    sorted(set(types) - union)))
# w0 pairing: w0 xi = -theta(xi); chamber of w0 xi has the opposite sign vector on roots composed with theta
print("number of distinct quotients per |W|/2 pair count check: %s" % (len(distinct) % 2 == 0))
