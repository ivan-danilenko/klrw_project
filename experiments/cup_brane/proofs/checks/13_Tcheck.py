"""
13 -- check: 11's term-by-term transport T applied to the TREE terms of the prefix differential equals the
transport formula row (11 Def. 4.5) at every vertex I containing the step k:  T(d'_tree) = transport_row - zeta.
    sage -python 13_Tcheck.py TYPE RANK RED WORD [k]
"""
import sys, os, importlib
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R13 = importlib.import_module("13_lib"); L6 = importlib.import_module("06_lib")
TR = importlib.import_module("11_transport")
ct = [sys.argv[1], int(sys.argv[2])]; red = int(sys.argv[3]); word = tuple(int(c) for c in sys.argv[4])
R13.OPT["T_sign"] = os.environ.get("T_SIGN", "plain")
R = R13.Rec(ct, red, word)
S, m = R.S, R.m
k = int(sys.argv[5]) if len(sys.argv) > 5 else m
c = S.col(k)
nI = nbad = nterms = 0
for I in L6.subsets(m):
    if k not in I or any(x > k for x in I):
        continue
    nI += 1
    out = defaultdict(lambda: S.KLRW.zero())
    for sv in range(1, k):
        if S.col(sv) != c or sv in I:
            continue
        V = frozenset((I - {k}) | {sv})
        for K, el in R.tree_D(k - 1, V).items():
            for sigma, w, coeff in L6.terms_of(S, V, K, el):
                if [x for x in V if sigma[x - 1] not in K] != [sv]:
                    continue
                res = R.gen.T_term(V, K, sigma, coeff, k)
                if res:
                    out[res[1]] += res[2]; nterms += 1
    tr = TR.transport_row(S, I, k)
    for J in set(out) | set(tr):
        if J == I:
            continue
        if not (out.get(J, S.KLRW.zero()) - tr.get(J, S.KLRW.zero())).is_zero():
            nbad += 1
print("{}{} red {} {} step {}: {} vertices, {} transported tree terms, components where T(tree) != transport row: {}".format(
    ct[0], ct[1], red, sys.argv[4], k, nI, nterms, nbad))
# delta on tree terms (should be +1 for the plain T to be right):
OPT = R13.OPT
vals = defaultdict(int)
for I in L6.subsets(m):
    if k not in I or any(x > k for x in I):
        continue
    for sv in range(1, k):
        if S.col(sv) != c or sv in I:
            continue
        V = frozenset((I - {k}) | {sv})
        for K, el in R.tree_D(k - 1, V).items():
            for sigma, w, coeff in L6.terms_of(S, V, K, el):
                if [x for x in V if sigma[x - 1] not in K] != [sv]:
                    continue
                sh = list(sigma); sh[k - 1] = sigma[sv - 1]; sh[sv - 1] = k
                I2 = frozenset((V - {sv}) | {k})
                vals[R.gen.T_delta(V, K, sigma, sv, I2, sh)] += 1
print("delta on the transported tree terms:", dict(vals))
