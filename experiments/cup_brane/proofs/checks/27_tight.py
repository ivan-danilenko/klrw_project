"""
27 -- whole states = tight monomials (of the tensor product)?  For EVERY state s of the block (all arrangements of the
black content with W_omega before W_omega*), expand the divided-power monomial vector m_s in the canonical basis
{b_T} (26's types, as in 27_qgroup_fast.py) at a few numeric v; s is "tight" iff m_s = b_T for one T (coefficient vector a
unit vector at every point).  Compare with front 26's wholeness (26_data/whole_CASE.json: number of whole states, and the
number of states per whole class).  Also lists the tight monomials with no red strand inside (all black strands to the
left of both red strands = monomials of f) for the comparison with Lusztig's A_2 criterion.

    sage -python 27_tight.py CASE
"""
import sys, os, json, random, itertools, importlib.util
from collections import Counter, defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("qf27", os.path.join(HERE, "27_qgroup_fast.py"))
QF = importlib.util.module_from_spec(spec); spec.loader.exec_module(QF)
QG, L, P = QF.QG, QF.L, QF.P

case = sys.argv[1]
cs = QG.Case(case)
d, exts = L.load_terms(case)
types = d["types"]
nt = len(types)
Pk = L.make_qkostant(L.positive_roots(cs.C))
blocks = []
for j1 in range(len(cs.B1)):
    for j2 in range(len(cs.B2)):
        beta = cs.beta_of(j1, j2)
        if all(x >= 0 for x in beta):
            blocks.append((j1, j2, beta, sum(Pk(beta))))
dim = sum(b[3] for b in blocks)
offs = {}
o = 0
for (j1, j2, beta, m) in blocks:
    offs[(j1, j2)] = (o, beta)
    o += m
rnd = random.Random(5)
pts = [rnd.randrange(2, P - 1) for _ in range(3)]
E = QF.Vec(cs, pts)
E1 = QF.Vec(cs, pts[:1]); E1.tables = E.tables; E1.words = E.words; E1.widx = E.widx
Sbeta = {}
for beta in sorted({b[2] for b in blocks}, key=sum):
    if sum(beta):
        Sbeta[beta] = QF.select_S(E1, list(beta), sum(Pk(beta)), rnd)
shuf = {}
def coords(vec):
    out = np.zeros((dim, len(pts)), dtype=np.int64)
    for (w, j1, j2), c in vec.items():
        o0, beta = offs[(j1, j2)]
        if sum(beta) == 0:
            out[o0] = (out[o0] + c) % P
            continue
        E.W(beta)
        wi = E.widx[tuple(beta)][w]
        for k, ws in enumerate(Sbeta[beta]):
            if ws not in shuf:
                shuf[ws] = E.shuffle(ws)
            out[o0 + k] = (out[o0 + k] + c * shuf[ws][wi]) % P
    return out
def vec_of(comb):
    tot = {}
    for st, coef in comb:
        for key, c in E.state_vector(st).items():
            tot[key] = (tot.get(key, 0) + coef * c) % P
    return tot
cols = np.stack([coords(vec_of(T["combination"])) for T in types], axis=1)   # (dim, nt, npts)
from sage.all import GF, matrix, vector
F = GF(P)
Binv = [matrix(F, cols[:, :, j].tolist()).inverse() for j in range(len(pts))]
# all states
t_, n_, k_, ks_, N = L.CASES[case]
nu = cs.nu
letters = []
for i, c in enumerate(nu):
    letters += [str(i + 1)] * c
wl = "W%d" % (k_ + 1); wr = "W%d" % (ks_ + 1)
states = set()
for perm in set(itertools.permutations(letters)):
    m = len(perm)
    for a in range(m + 1):
        for b in range(a, m + 1):
            states.add(" ".join(list(perm[:a]) + [wl] + list(perm[a:b]) + [wr] + list(perm[b:])))
states = sorted(states)
tight = Counter()
tight_states = []
for s in states:
    cv = coords(E.state_vector(s))
    sols = [Binv[j] * vector(F, [int(x) for x in cv[:, j]]) for j in range(len(pts))]
    nz = [set(i for i, x in enumerate(sol) if x) for sol in sols]
    if all(len(z) == 1 for z in nz) and nz[0] == nz[1] == nz[2]:
        T = next(iter(nz[0]))
        if all(sol[T] == 1 for sol in sols):
            tight[T] += 1
            tight_states.append((s, T))
wh = json.load(open(os.path.join(HERE, "26_data", "whole_%s.json" % case)))
member_to_T = {T["member"]: i for i, T in enumerate(types) if T["member"]}
cls = Counter({member_to_T.get(c["member"]): c["nstates"] for c in wh["classes"]})
agree = sum(1 for T in set(tight) | set(cls) if tight.get(T, 0) == cls.get(T, 0))
print("%s: states %d; tight (m_s = one canonical basis element) %d; 26's whole states %d; whole classes %d, tight classes %d; "
      "classes with equal state counts %d / %d" % (case, len(states), sum(tight.values()), wh["nwhole"], len(cls), len(tight),
                                                     agree, len(set(tight) | set(cls))))
f_only = [s for s, T in tight_states if s.split().index(wl) == len(s.split()) - 2]
print("   tight monomials with all black strands left of both reds (monomials of f):", len(f_only), f_only[:12])
