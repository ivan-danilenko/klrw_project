"""
27 -- sl_6 omega_3, TYPE BY TYPE: the quantum-group per-envelope coefficient d_{J,T} (27_qgroup_fast --env) against
t^{N-|J|} eta_{K_T, p_J} of the component matched to T (26 type U -> 21 type tid by 23_data/map26_A5_w3.json, tid ->
component by 23_data/gr36_eta.json), at every fixed point; sign convention d = (-1)^N [b_T](P_lambda)|_{v=-1/t}.

    python3 27_typecmp_A5w3.py
"""
import os, json, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("e27", os.path.join(HERE, "27_envcmp.py"))
E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)
R, L = E.R, E.L
case = "A5_w3"
N = 9
q = json.load(open(os.path.join(HERE, "27_data", "qgroup_A5_w3.json")))
m26 = json.load(open(os.path.join(HERE, "23_data", "map26_A5_w3.json")))["U_to_tid"]
eta = json.load(open(os.path.join(HERE, "23_data", "gr36_eta.json")))["comps"]
comp_of_tid = {c["type"]: c for c in eta.values()}
(typ, rk), roots, wt, leq = R.setup_A(6)
labels = sorted({p for c in eta.values() for p in c["eta"]})
top = [p for p in labels if all(leq(p, x) for x in labels)][0]
beta_of_label = {}
rank = {}
for p in labels:
    cc = R.solve(roots, [a - b for a, b in zip(wt(top), wt(p))])
    beta_of_label[tuple(int(x) for x in cc)] = p
    rank[p] = sum(cc)
nu = L.nu_of(L.cartan("A", 5), 2, 2)
def label_of(b):
    return beta_of_label[tuple(x - y for x, y in zip(nu, tuple(reversed(b))))]
env = q["envelopes"]
# match each type to the unique component with (fixed set, dim) = (envelope support, N - lowest Ext degree)
# (all 1120 keys are distinct, 23 section 20.1); 26 -> 21 -> component maps are not used
lab = {j: label_of(tuple(rec["beta"])) for j, rec in env.items()}
d26, exts = L.load_terms(case)
key_comp = {}
for c in eta.values():
    pass
ipf = json.load(open(os.path.join(HERE, "23_data", "ip_A_3_6.json")))["comps"]
for c in ipf:
    key_comp[(frozenset(c["fixed"]), c["dimK"])] = c
match = {}
for U in range(q["ntypes"]):
    supp = frozenset(lab[j] for j, rec in env.items() if rec["coeffs"][U])
    lo = next(h for h, x in enumerate(exts[U]) if x)
    match[U] = key_comp.get((supp, N - lo))
print("types matched to a component by (support, dim): %d / %d; distinct components: %d"
      % (sum(1 for v in match.values() if v is not None), q["ntypes"], len({id(v) for v in match.values() if v is not None})))
ok = bad = 0
for sgn_global in (1, -1):
    ok = bad = 0
    for U in range(q["ntypes"]):
        comp = match[U]
        if comp is None:
            bad += len(env); continue
        for j1, rec in env.items():
            p = label_of(tuple(rec["beta"]))
            cf = rec["coeffs"][U]
            # coefficient (v-exponent e) -> t-exponent -e, sign (-1)^e, times sgn_global
            qpoly = sorted((-int(e), sgn_global * c * (-1) ** int(e)) for e, c in cf.items())
            g = comp["eta"].get(p, [])
            sh = N - rank[p]
            gpoly = sorted((e + sh, m) for e, m in g)
            if qpoly == gpoly:
                ok += 1
            else:
                bad += 1
    print("global sign %+d: (type, envelope) pairs agreeing %d, differing %d" % (sgn_global, ok, bad))
