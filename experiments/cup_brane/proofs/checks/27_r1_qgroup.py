"""
27 -- (R1) from the quantum group alone: for every type T the set of envelopes J with d_{J,T} != 0 (27_qgroup --env
output; = the fixed points of K_T by 23's P1), its Bruhat-minimal and -maximal elements, and the count per pair against
the Kostant partition function P(mu_min - mu_max).  No geometric input.

    python3 27_r1_qgroup.py CASE
"""
import sys, os, json, importlib.util
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("lib27", os.path.join(HERE, "27_lib.py"))
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)

case = sys.argv[1]
t_, n_, k_, ks_, N_ = L.CASES[case]
C = L.cartan(t_, n_)
nu = L.nu_of(C, k_, ks_)
Pk = L.make_qkostant(L.positive_roots(C))
def iota(b):
    b = list(b)
    if t_ == "A":
        return tuple(reversed(b))
    if t_ == "D" and n_ % 2 == 1:
        b[n_ - 2], b[n_ - 1] = b[n_ - 1], b[n_ - 2]
        return tuple(b)
    if t_ == "E":
        return (b[5], b[1], b[4], b[3], b[2], b[0])
    return tuple(b)
q = json.load(open(os.path.join(HERE, "27_data", "qgroup_%s.json" % case)))
env = q["envelopes"]
# envelope of the pure tensor with lambda = omega - b: fixed point with beta-coordinate (from the top) nu - iota(b)
ebeta = {j: tuple(x - y for x, y in zip(nu, iota(tuple(rec["beta"])))) for j, rec in env.items()}
ntypes = q["ntypes"]
pairs = Counter()
bad = 0
for T in range(ntypes):
    S = [j for j, rec in env.items() if rec["coeffs"][T]]
    # min: the envelope whose beta is below all others (closest to the top); max: above all
    mins = [a for a in S if all(all(x <= y for x, y in zip(ebeta[a], ebeta[b])) for b in S)]
    maxs = [a for a in S if all(all(x >= y for x, y in zip(ebeta[a], ebeta[b])) for b in S)]
    if len(mins) != 1 or len(maxs) != 1:
        bad += 1
        continue
    pairs[(mins[0], maxs[0])] += 1
ok = sum(1 for (a, b), c in pairs.items() if c == sum(Pk(tuple(y - x for x, y in zip(ebeta[a], ebeta[b])))))
# pairs with P > 0 but no type
allpairs = [(a, b) for a in env for b in env if all(x <= y for x, y in zip(ebeta[a], ebeta[b]))]
missing = [(a, b) for (a, b) in allpairs if (a, b) not in pairs and sum(Pk(tuple(y - x for x, y in zip(ebeta[a], ebeta[b])))) > 0]
print("%s: types %d (no unique min/max: %d); Bruhat pairs %d; pairs whose type count = P(beta): %d / %d occupied; empty pairs with P > 0: %d"
      % (case, ntypes, bad, len(allpairs), ok, len(pairs), len(missing)))
