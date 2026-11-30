"""
27 -- type by type: the quantum-group per-envelope coefficient d_{J,T}(-q) = [b_T](P_{lambda_J}) (27_qgroup* --env)
against t^{N-|J|} eta_{K,p_J} of the component K matched to T, at every fixed point.  Matching types <-> components
by the key (envelope support = fixed set, Ext polynomial = t^codim IP); keys shared by several components (e.g. the
joins of Q^8) are compared as multisets within the key.  No 21/26 type maps are used.

    python3 27_typecmp.py CASE
"""
import sys, os, json, importlib.util
from collections import defaultdict, Counter
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("e27", os.path.join(HERE, "27_envcmp.py"))
E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)
R, L = E.R, E.L
case = sys.argv[1]
t_, n_, k_, ks_, N = L.CASES[case]
fn, st = E.GEO[case]
(typ, rk), roots, wt, leq = st()
q = json.load(open(os.path.join(HERE, "27_data", "qgroup_%s.json" % case)))
env = q["envelopes"]
d = json.load(open(os.path.join(HERE, "23_data", fn)))
comps = d["comps"]
if isinstance(comps, dict):
    comps = list(comps.values())
def etas(c):
    per = c.get("eta") or c.get("per")
    out = {}
    for p, v in per.items():
        if isinstance(v[0], int) and isinstance(v[1], list):
            v = v[1]
        out[p] = v
    return out
labels = sorted({p for c in comps for p in etas(c)})
top = [p for p in labels if all(leq(p, x) for x in labels)][0]
beta_of_label, rank = {}, {}
for p in labels:
    cc = R.solve(roots, [a - b for a, b in zip(wt(top), wt(p))])
    beta_of_label[tuple(int(x) for x in cc)] = p
    rank[p] = sum(cc)
C = L.cartan(t_, n_)
nu = L.nu_of(C, k_, ks_)
def iota(b):
    b = list(b)
    if t_ == "A":
        return tuple(reversed(b))
    if t_ == "D" and n_ % 2 == 1:
        b[n_ - 2], b[n_ - 1] = b[n_ - 1], b[n_ - 2]
        return tuple(b)
    return tuple(b)
lab = {j: beta_of_label[tuple(x - y for x, y in zip(nu, iota(tuple(rec["beta"]))))] for j, rec in env.items()}
dd, exts = L.load_terms(case)
def key_type(U):
    S = frozenset(lab[j] for j, rec in env.items() if rec["coeffs"][U])
    return (S, tuple(exts[U][:2 * N + 1]))
def key_comp(c):
    e = [0] * (2 * N + 1)
    for i, a in enumerate(c.get("IP") or c.get("ip")):
        e[c["codim"] + 2 * i] += a
    return (frozenset(etas(c)), tuple(e))
def prof_type(U):
    out = []
    for j, rec in env.items():
        p = lab[j]
        cf = rec["coeffs"][U]
        out.append((p, tuple(sorted((-int(e), c * (-1) ** int(e)) for e, c in cf.items()))))
    return tuple(sorted(out))
def prof_comp(c):
    et = etas(c)
    out = []
    for j in env:
        p = lab[j]
        sh = N - rank[p]
        out.append((p, tuple(sorted((e + sh, m) for e, m in et.get(p, [])))))
    return tuple(sorted(out))
T_by = defaultdict(list)
for U in range(q["ntypes"]):
    T_by[key_type(U)].append(prof_type(U))
C_by = defaultdict(list)
for c in comps:
    C_by[key_comp(c)].append(prof_comp(c))
keys_ok = sum(1 for k in T_by if k in C_by and len(T_by[k]) == len(C_by[k]))
prof_ok = sum(len(v) for k, v in T_by.items() if Counter(v) == Counter(C_by.get(k, [])))
amb = sum(1 for k, v in T_by.items() if len(v) > 1)
npairs = sum(1 for U in range(q["ntypes"]) for j, rec in env.items() if rec["coeffs"][U])
print("%s: types %d, components %d; keys (support, Ext) matched with equal multiplicity %d / %d (keys shared by >1 type: %d); "
      "types whose full per-envelope profile equals that of the matched component(s): %d / %d; non-zero (type, envelope) pairs %d"
      % (case, q["ntypes"], len(comps), keys_ok, len(T_by), amb, prof_ok, q["ntypes"], npairs))
