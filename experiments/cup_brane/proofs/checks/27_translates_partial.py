"""
27 -- test of P27.3 (27 section 6.0, recorded 08:25) on 23's partial component lists: every W-translate of a Schubert
variety and every Richardson variety whose Bruhat-maximal fixed point lies in a complete cell is a component, with the
Kazhdan-Lusztig IP where 23 computed IP.

    python3 27_translates_partial.py
"""
import os, json, gzip, importlib.util
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
def load_mod(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
TR = load_mod("tr27", "27_translates.py")
RP = load_mod("rp27", "27_richardson_partial.py")
RIP, R, L = TR.RIP, TR.R, TR.L

CASES = [("OGr(5,10)", "ip_Dspin_5_combined.json", ("D", 5, 4), lambda: RP.setup_spin(5)),
         ("Gr(3,7)", "ip_A_3_7_combined.json.gz", ("A", 6, 2), lambda: RP.setup_A(7)),
         ("Gr(4,8) new cells", "ip_A_4_8_new.json", ("A", 7, 3), lambda: RP.setup_A(8)),
         ("OGr(6,12)", "ip_Dspin_6_combined.json", ("D", 6, 5), lambda: RP.setup_spin(6)),
         ("E6/P1 cells 0-16", "ip_E6_cells0_16.json", ("E", 6, 0), RP.setup_E6)]

for name, fn, (typ, rk, k), st in CASES:
    (t2, r2), roots, wt = st()
    M = RIP.Minuscule(typ, rk, k)
    P = M.kl()
    fam = TR.families(M, P)
    op = gzip.open if fn.endswith(".gz") else open
    d = json.load(op(os.path.join(HERE, "23_data", fn)))
    comps = d["comps"]
    if isinstance(comps, dict):
        comps = list(comps.values())
    labels = sorted({p for c in comps for p in c["fixed"]} | {c["cell"] for c in comps})
    # all fixed points of X: the orbit; labels seen may not be all (fine: map orbit -> label via beta from top)
    ref0 = labels[0]
    coord = {p: tuple(R.solve(roots, [u - v for u, v in zip(wt(p), wt(ref0))])) for p in labels}
    top = max(labels, key=lambda p: [float(x) for x in coord[p]])   # placeholder, recomputed below
    # top = the label whose weight is highest: coord(top) - coord(p) >= 0 for all p
    top = [p for p in labels if all(all(a - b >= 0 for a, b in zip(coord[p], coord[q])) for q in labels)][0]
    lab_of_beta = {tuple(int(a - b) for a, b in zip(coord[top], coord[p])): p for p in labels}
    def beta_of_mu(mu):
        om = M.W[0]
        x = R.solve([list(r) for r in M.C], [om[i] - mu[i] for i in range(M.n)])
        return tuple(int(v) for v in x)
    lab = [lab_of_beta.get(beta_of_mu(mu)) for mu in M.W]
    if any(l is None for l in lab):
        print(name, "warning: some fixed points never seen in the data; members through them skipped")
    # complete cells (count = per-cell prediction), as in 27_richardson_partial
    Pk = L.make_qkostant(L.positive_roots(L.cartan(typ, rk)))
    cells = Counter(c["cell"] for c in comps)
    complete = set()
    for cell, cnt in cells.items():
        pred = 0
        for p in labels:
            x = [a - b for a, b in zip(coord[p], coord[cell])]
            if all(v >= 0 and v.denominator == 1 for v in x):
                pred += sum(Pk(tuple(int(v) for v in x)))
        if cnt == pred:
            complete.add(cell)
    geo = {}
    for c in comps:
        geo[(frozenset(c["fixed"]), c["dimK"])] = c.get("IP")
    tested = found = ipcomp = ipok = 0
    fails = []
    for key, (ip, tags) in fam.items():
        if any(lab[i] is None for i in key[0]):
            continue
        fixed = frozenset(lab[i] for i in key[0])
        # Bruhat-max fixed point = the one with the largest height from the top
        pmax = max(fixed, key=lambda p: sum(lab_of_beta_inv) if False else sum(a - b for a, b in zip(coord[top], coord[p])))
        if pmax not in complete:
            continue
        tested += 1
        g = geo.get((fixed, key[1]), "absent")
        if g == "absent":
            fails.append((sorted(fixed)[:4], key[1], tags))
            continue
        found += 1
        if g is not None:
            ipcomp += 1
            if list(g) == ip:
                ipok += 1
            else:
                fails.append(("IP", sorted(fixed)[:4], key[1], tags, g, ip))
    print("%-18s family members in complete cells: %5d; components: %5d; IP compared %5d, equal %5d; failures %d %s"
          % (name, tested, found, ipcomp, ipok, len(fails), fails[:2]))
