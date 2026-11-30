"""
27 -- D_5 omega_5: per envelope, the hyperbolic stalks t^{N-|J|} eta of 23's (partial, 1479 of 1630) components must form a
sub-multiset of the quantum-group per-envelope coefficients (27_qgroup_fast --env), and the missing part must be what the
151 unfound components contribute.  Also: per envelope, #types with non-zero coefficient vs #components found through p_J.

    python3 27_envcmp_partial.py
"""
import os, json, importlib.util
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
def load_mod(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
RP = load_mod("rp27", "27_richardson_partial.py")
R, L = RP.R, RP.L
case = "D5_w5"; N = 10
q = json.load(open(os.path.join(HERE, "27_data", "qgroup_%s.json" % case)))
d = json.load(open(os.path.join(HERE, "23_data", "ip_Dspin_5_combined.json")))
comps = d["comps"]
(typ, rk), roots, wt = RP.setup_spin(5)
labels = sorted({p for c in comps for p in c["fixed"]})
ref0 = labels[0]
coord = {p: tuple(R.solve(roots, [u - v for u, v in zip(wt(p), wt(ref0))])) for p in labels}
top = [p for p in labels if all(all(a - b >= 0 for a, b in zip(coord[p], coord[q2])) for q2 in labels)][0]
beta = {p: tuple(int(a - b) for a, b in zip(coord[top], coord[p])) for p in labels}
lab_of_beta = {b: p for p, b in beta.items()}
nu = L.nu_of(L.cartan("D", 5), 4, 3)
def iota(b):
    b = list(b); b[3], b[4] = b[4], b[3]; return tuple(b)
ok = 0
tot_missing = 0
for j1, rec in q["envelopes"].items():
    p = lab_of_beta[tuple(x - y for x, y in zip(nu, iota(tuple(rec["beta"]))))]
    sh = N - sum(beta[p])
    qms = Counter(tuple(sorted((-int(e), c * (-1) ** int(e)) for e, c in cf.items())) for cf in rec["coeffs"] if cf)
    gms = Counter(tuple(sorted((e + sh, m) for e, m in c["eta"][p])) for c in comps if p in c.get("eta", {}))
    sub = all(qms.get(k, 0) >= v for k, v in gms.items())
    ok += sub
    miss = sum(qms.values()) - sum(gms.values())
    tot_missing += miss
    print("  envelope %s (|J| = %d): types %d, components found %d, sub-multiset: %s, types not yet seen geometrically %d"
          % (p, sum(beta[p]), sum(qms.values()), sum(gms.values()), sub, miss))
print("D5_w5: envelopes where 23's stalks are a sub-multiset of the quantum-group coefficients: %d / 16" % ok)
