"""
27 -- the leading pure tensor of each canonical basis element b_T = b (x) v_lambda (x) v'_lambda' + (higher terms),
read off from the quantum-group vectors (27_qgroup.py output: 'support_blocks' = blocks (j1, j2) where b_T has a non-zero
coordinate; the leading block is the unique block of the support that is maximal for the product of the weight orders,
i.e. lowest weights), compared with the Richardson pair (p_min(K_T), p_max(K_T)) of the geometric model:
per pair, the multiset of Ext polynomials of the types with that leading block (26's data) against the multiset of
t^codim IP(K) of the components with that (p_min, p_max) (23's data), for each of a few candidate label maps.

    python3 27_leadcmp.py CASE
"""
import sys, os, json, importlib.util
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("lib27", os.path.join(HERE, "27_lib.py"))
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
spec = importlib.util.spec_from_file_location("e27", os.path.join(HERE, "27_envcmp.py"))
E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)
R = E.R


def leq_beta(a, b):
    return all(x <= y for x, y in zip(a, b))


def main():
    case = sys.argv[1]
    q = json.load(open(os.path.join(HERE, "27_data", "qgroup_%s.json" % case)))
    B1 = [tuple(b) for b in q["B1"]]
    B2 = [tuple(b) for b in q["B2"]]
    d, exts = L.load_terms(case)
    N = L.CASES[case][4]
    lead = []
    nonuniq = 0
    for sup in q["support_blocks"]:
        sup = [tuple(x) for x in sup]
        # leading block: the V(omega^*) index j2 with B2[j2] maximal (lowest weight lambda'), then within it the V(omega)
        # index j1 with B1[j1] maximal (lowest lambda)  [Theta raises the right factor, lowers the left one]
        m2 = [x for x in sup if all(leq_beta(B2[y[1]], B2[x[1]]) for y in sup)]
        j2s = {x[1] for x in m2}
        mx = []
        if len(j2s) == 1:
            sub = [x for x in sup if x[1] in j2s]
            mx = [x for x in sub if all(leq_beta(B1[y[0]], B1[x[0]]) for y in sub)]
        if len(mx) != 1:
            nonuniq += 1
            lead.append(None)
        else:
            lead.append(mx[0])
    print("%s: types %d, leading block unique for %d" % (case, len(lead), len(lead) - nonuniq))
    # geometry
    fn, st = E.GEO[case]
    (typ, rk), roots, wt, leq = st()
    dd = json.load(open(os.path.join(HERE, "23_data", fn)))
    comps = dd["comps"]
    if isinstance(comps, dict):
        comps = list(comps.values())
    geo = defaultdict(Counter)
    labels = set()
    for c in comps:
        fixed = c.get("fixed") or list((c.get("per") or c.get("eta")).keys())
        labels |= set(fixed)
        mn = [p for p in fixed if all(leq(p, x) for x in fixed)][0]
        mxp = [p for p in fixed if all(leq(x, p) for x in fixed)][0]
        ip = c.get("IP") or c.get("ip")
        e = [0] * (2 * N + 1)
        for i, a in enumerate(ip):
            e[c["codim"] + 2 * i] += a
        geo[(mn, mxp)][tuple(e)] += 1
    labels = sorted(labels)
    top = [p for p in labels if all(leq(p, x) for x in labels)][0]
    beta_lab = {}
    for p in labels:
        cc = R.solve(roots, [a - b for a, b in zip(wt(top), wt(p))])
        beta_lab[tuple(int(x) for x in cc)] = p
    # label maps for V(omega) index j1 (weight omega - B1[j1]) and V(omega^*) index j2 (weight omega^* - B2[j2]):
    # fixed point of weight omega - b is beta_lab[b]; for V(omega^*) weights, -(omega^* - b') = w0(omega) + b' ...
    # we try: p_min <-> beta_lab[B1[j1]] or its image under the label maps, p_max <-> beta_lab[b'] where b' runs over
    # candidates (B2[j2] read through the bijection b' -> nu - b'... ), report the best.
    Bset = set(B1)
    nu = tuple(a + b for a, b in zip(B1[-1], B2[0])) if False else None
    ext_by_lead = defaultdict(Counter)
    for T, ld in enumerate(lead):
        if ld is not None:
            ext_by_lead[ld][tuple(exts[T][:2 * N + 1])] += 1
    # weight of v'_{lambda'}: omega^* - b'. As a weight of V(omega): -(omega^* - b') = w_0 omega + b'.
    # The fixed point with weight w_0 omega + b' has beta (from top) = (omega - w_0 omega) - b' = B1[-1]?? use the
    # lowest weight's beta: betamax = max element of B1.
    betamax = max(B1, key=sum)
    cands = {}
    def lab1(j1, mode):
        b = B1[j1]
        if mode == "lam":
            return beta_lab.get(b)
        if mode == "w0lam":      # weight w_0 lambda: beta = betamax - (w_0-image)...: use -lambda read as w0
            return beta_lab.get(tuple(x - y for x, y in zip(betamax, b_w0[b])))
    def lab2(j2, mode):
        b2 = B2[j2]
        if mode == "-lam'":      # weight -lambda' = -(omega^* - b') = w_0 omega + b'  -> beta from top = betamax - b'
            return beta_lab.get(tuple(x - y for x, y in zip(betamax, b2)))
    results = []
    for m1 in ["lam"]:
        for m2 in ["-lam'"]:
            ok = 0
            tot = 0
            for ld, cnt in ext_by_lead.items():
                p = lab1(ld[0], m1)
                pp = lab2(ld[1], m2)
                tot += 1
                if p is not None and pp is not None and geo.get((p, pp)) == cnt:
                    ok += 1
            results.append((ok, tot, m1, m2))
            # swapped roles: p_min <-> V(omega^*) factor, p_max <-> V(omega)
            ok2 = 0
            for ld, cnt in ext_by_lead.items():
                pp = lab1(ld[0], m1)
                p = lab2(ld[1], m2)
                if p is not None and pp is not None and geo.get((p, pp)) == cnt:
                    ok2 += 1
            results.append((ok2, tot, "swap:" + m1, m2))
    for r in results:
        print("   label map %s / %s: pairs with equal Ext multisets %d / %d" % (r[2], r[3], r[0], r[1]))


if __name__ == "__main__":
    main()


def candidates(case):
    """for each leading block, the geometric pairs with the same Ext multiset"""
    import io, contextlib
    q = json.load(open(os.path.join(HERE, "27_data", "qgroup_%s.json" % case)))
    B1 = [tuple(b) for b in q["B1"]]; B2 = [tuple(b) for b in q["B2"]]
    d, exts = L.load_terms(case)
    N = L.CASES[case][4]
    fn, st = E.GEO[case]
    (typ, rk), roots, wt, leq = st()
    dd = json.load(open(os.path.join(HERE, "23_data", fn)))
    comps = dd["comps"]
    if isinstance(comps, dict):
        comps = list(comps.values())
    geo = defaultdict(Counter)
    for c in comps:
        fixed = c.get("fixed") or list((c.get("per") or c.get("eta")).keys())
        mn = [p for p in fixed if all(leq(p, x) for x in fixed)][0]
        mxp = [p for p in fixed if all(leq(x, p) for x in fixed)][0]
        ip = c.get("IP") or c.get("ip")
        e = [0] * (2 * N + 1)
        for i, a in enumerate(ip):
            e[c["codim"] + 2 * i] += a
        geo[(mn, mxp)][tuple(e)] += 1
    byl = defaultdict(Counter)
    for T, sup in enumerate(q["support_blocks"]):
        sup = [tuple(x) for x in sup]
        m2 = [x for x in sup if all(leq_beta(B2[y[1]], B2[x[1]]) for y in sup)]
        j2 = m2[0][1]
        sub = [x for x in sup if x[1] == j2]
        j1 = [x for x in sub if all(leq_beta(B1[y[0]], B1[x[0]]) for y in sub)][0][0]
        byl[(j1, j2)][tuple(exts[T][:2 * N + 1])] += 1
    out = {}
    for ld, cnt in sorted(byl.items()):
        out[ld] = [k for k, v in geo.items() if v == cnt]
    return out, B1, B2


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "--cand":
    out, B1, B2 = candidates(sys.argv[1])
    for ld, c in out.items():
        print(ld, B1[ld[0]], B2[ld[1]], c)
