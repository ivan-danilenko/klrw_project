"""
27 -- test of P27.5: the KL Ext polynomials of the families (S) u (R) form a sub-multiset of 26's Ext polynomials.
    python3 27_sr_multiset.py CASE ...
"""
import sys, os, json, importlib.util
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("tr27", os.path.join(HERE, "27_translates.py"))
TR = importlib.util.module_from_spec(spec); spec.loader.exec_module(TR)
RIP, L = TR.RIP, TR.L
for case in sys.argv[1:]:
    t_, n_, k_, ks_, N = L.CASES[case]
    M = RIP.Minuscule(t_, n_, k_)
    fam = TR.families(M, M.kl())
    need = Counter()
    for (S, dim), (ip, tags) in fam.items():
        e = [0] * (2 * N + 1)
        for i, a in enumerate(ip):
            e[N - dim + 2 * i] += a
        need[tuple(e)] += 1
    d, exts = L.load_terms(case)
    have = Counter(tuple(e[:2 * N + 1]) for e in exts)
    short = {k: (v, have.get(k, 0)) for k, v in need.items() if have.get(k, 0) < v}
    print("%s: family members %d, distinct KL Ext polynomials %d; contained in 26's multiset (%d types): %s; shortfalls %d %s"
          % (case, sum(need.values()), len(need), len(exts), not short, len(short), list(short.items())[:3]))
