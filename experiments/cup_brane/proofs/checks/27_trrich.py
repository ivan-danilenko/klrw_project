"""
27 -- are all components W-translates of Richardson varieties?  For each complete case: all W-translates w R(u, v) (fixed
set w.[u, v], dim l(v) - l(u)), and which of them are components (equal fixed set and dim); components not of this form.

    python3 27_trrich.py
"""
import os, json, importlib.util
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("tr27", os.path.join(HERE, "27_translates.py"))
TR = importlib.util.module_from_spec(spec); spec.loader.exec_module(TR)
RIP, R = TR.RIP, TR.R

for name, fn, st in R.CASES:
    (typ, rk), roots, wt, leq = st()
    k = {"Gr(2,4)": 1, "Gr(2,5)": 1, "Gr(2,6)": 1, "Gr(3,6)": 2}.get(name, 0)
    M = RIP.Minuscule(typ, rk, k)
    P = M.kl()
    idx = {mu: i for i, mu in enumerate(M.W)}
    below = {mu: {nu for nu in M.W if (nu, mu) in P} for mu in M.W}
    G = TR.weyl_orbit_action(M)
    rich = {}
    for w in M.W:
        for u in below[w]:
            interval = frozenset(idx[x] for x in below[w] if u in below[x])
            rich[(interval, M.ell[w] - M.ell[u])] = (u, w)
    fam = TR.families(M, P)
    trans = {}
    for (S, d), uw in rich.items():
        ip = fam[(S, d)][0]
        for g in G:
            key = (frozenset(g[i] for i in S), d)
            if key in trans:
                assert trans[key] == ip
            trans[key] = ip
    d = json.load(open(os.path.join(HERE, "23_data", fn)))
    comps = d["comps"]
    if isinstance(comps, dict):
        comps = list(comps.values())
    labels = sorted({p for c in comps for p in (c.get("fixed") or list((c.get("per") or c.get("eta")).keys()))})
    top = [p for p in labels if all(leq(p, x) for x in labels)][0]
    lab_of_beta = {}
    for p in labels:
        c = R.solve(roots, [a - b for a, b in zip(wt(top), wt(p))])
        lab_of_beta[tuple(int(x) for x in c)] = p
    def beta_of_mu(mu):
        om = M.W[0]
        x = R.solve([list(r) for r in M.C], [om[i] - mu[i] for i in range(M.n)])
        return tuple(int(v) for v in x)
    lab = [lab_of_beta[beta_of_mu(mu)] for mu in M.W]
    inv = {l: i for i, l in enumerate(lab)}
    ncomp = 0
    ipeq = 0
    notrich = []
    for c in comps:
        fixed = c.get("fixed") or list((c.get("per") or c.get("eta")).keys())
        key = (frozenset(inv[p] for p in fixed), c["dimK"])
        if key in trans:
            ncomp += 1
            ipeq += (list(c.get("IP") or c.get("ip")) == trans[key])
        else:
            notrich.append((c.get("desc", ""), c["dimK"], len(fixed)))
    ntr = len(trans)
    ncomp_tr = sum(1 for key in trans if any(True for _ in [0]))
    print("%-8s components %5d; W-translates of Richardson varieties: %6d distinct; components among them: %5d; "
          "with equal IP: %d; components NOT translated Richardson: %d %s" % (name, len(comps), ntr, ncomp, ipeq, len(notrich), notrich[:3]))
