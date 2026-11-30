"""
27 -- families (S) translated Schubert varieties and (R) Richardson varieties on the KLRW / quantum-group side, with no
geometric input: for every family member (fixed-point set S, dimension d, KL value IP) look for a type T whose envelope
support (27_qgroup --env: envelopes J with d_{J,T} != 0, = fixed points of K_T under 23's P1) is S and whose Ext polynomial
(26's data) is t^{N-d} IP(t^2).  Also reports (R1) (27_r1_qgroup.py logic).

    python3 27_sr_qgroup.py CASE
"""
import sys, os, json, importlib.util
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
def load_mod(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
TR = load_mod("tr27", "27_translates.py")
RIP, R, L = TR.RIP, TR.R, TR.L

case = sys.argv[1]
t_, n_, k_, ks_, N = L.CASES[case]
C = L.cartan(t_, n_)
nu = L.nu_of(C, k_, ks_)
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
ebeta = {j: tuple(x - y for x, y in zip(nu, iota(tuple(rec["beta"])))) for j, rec in env.items()}
d, exts = L.load_terms(case)
ntypes = q["ntypes"]
types_by_key = defaultdict(list)
for T in range(ntypes):
    S = frozenset(ebeta[j] for j, rec in env.items() if rec["coeffs"][T])
    types_by_key[S].append(tuple(exts[T][:2 * N + 1]))
M = RIP.Minuscule(t_, n_, k_)
P = M.kl()
fam = TR.families(M, P)
def beta_of_mu(mu):
    om = M.W[0]
    x = R.solve([list(r) for r in M.C], [om[i] - mu[i] for i in range(M.n)])
    return tuple(int(v) for v in x)
bW = [beta_of_mu(mu) for mu in M.W]
found = {"S": [0, 0], "R": [0, 0]}
miss = []
for (Sidx, dim), (ip, tags) in fam.items():
    S = frozenset(bW[i] for i in Sidx)
    e = [0] * (2 * N + 1)
    for i, a in enumerate(ip):
        e[N - dim + 2 * i] += a
    ok = tuple(e) in types_by_key.get(S, [])
    for tg in tags:
        found[tg][0] += 1
        found[tg][1] += ok
    if not ok:
        miss.append((sorted(S)[:3], dim, tags))
print("%s: (S) members %d, found as types (support + Ext) %d; (R) members %d, found %d; missing %s"
      % (case, found["S"][0], found["S"][1], found["R"][0], found["R"][1], miss[:3]))
