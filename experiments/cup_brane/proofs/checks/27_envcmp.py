"""
27 -- compare, envelope by envelope, the quantum-group coefficients  [b_T](1 (x) v_mu (x) v'_{-mu})  (27_qgroup.py --env,
27_data/qgroup_CASE.json) with front 23's hyperbolic stalks  eta_{K,p_mu}  of the components K through p_mu
(23_data/hyp_*.json, ip_*.json), as multisets per envelope (types are not matched one by one here).

Transformation tested: eta(t) = sum_e c_e t^e  <->  coefficient(v) = sum_e c_e (-1)^e v^{-e}   (t = -q, q = v^{-1})
and its variants; the script reports which variant matches.

Also: the type-by-type identity  E_T(-q) = q^N sum_J coev_J [b_T](P_J)  is the definition; here we test that the
per-envelope pieces are individually the hyperbolic stalks (23's P1), i.e. P1 at the level of the quantum group.

    python3 27_envcmp.py CASE GEOFILE
"""
import sys, os, json, importlib.util
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("lib27", os.path.join(HERE, "27_lib.py"))
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
spec = importlib.util.spec_from_file_location("r27", os.path.join(HERE, "27_richardson.py"))
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)

GEO = {"A3_w2": ("hyp_A4.json", lambda: R.setup_A(4)), "A4_w2": ("hyp_A5.json", lambda: R.setup_A(5)),
       "A5_w2": ("hyp_A6.json", lambda: R.setup_A(6)), "D4_w1": ("hyp_D4.json", lambda: R.setup_D(4)),
       "D5_w1": ("hyp_D5.json", lambda: R.setup_D(5)), "A5_w3": ("ip_A_3_6.json", lambda: R.setup_A(6)),
       "D6_w1": ("ip_Dq_6.json", lambda: R.setup_D(6))}


def geo_eta(fn):
    d = json.load(open(os.path.join(HERE, "23_data", fn)))
    comps = d["comps"]
    if isinstance(comps, dict):
        comps = list(comps.values())
    by = defaultdict(list)
    for c in comps:
        per = c.get("eta") or c.get("per")
        for p, v in per.items():
            if isinstance(v[0], int) and isinstance(v[1], list):
                v = v[1]
            by[p].append(tuple(sorted((e, m) for e, m in v)))
    return by


def main():
    case = sys.argv[1]
    fn, st = GEO[case]
    (typ, rk), roots, wt, leq = st()
    q = json.load(open(os.path.join(HERE, "27_data", "qgroup_%s.json" % case)))
    env = q["envelopes"]
    geo = geo_eta(fn)
    labels = list(geo)
    top = [p for p in labels if all(leq(p, x) for x in labels)][0]
    beta_of_label = {}
    for p in labels:
        c = R.solve(roots, [a - b for a, b in zip(wt(top), wt(p))])
        beta_of_label[tuple(int(x) for x in c)] = p
    # label map: the pure tensor 1 (x) v_lambda (x) v'_{-lambda}, lambda = omega - b, belongs to the envelope of the fixed
    # point of weight w_0 lambda = omega - (nu - iota(b)), iota = -w_0 on simple roots (diagram automorphism)
    t_, n_, k_, ks_, N_ = L.CASES[case]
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
    nu = L.nu_of(L.cartan(t_, n_), k_, ks_)
    def label_of(b):
        return beta_of_label[tuple(x - y for x, y in zip(nu, iota(b)))]
    variants = {"t=-v^-1": lambda e: (-1) ** e * 1, "t=-v": None}
    allok = {s: 0 for s in (-1, 1)}
    rank = {p: sum(R.solve(roots, [a - b for a, b in zip(wt(top), wt(p))])) for p in labels}
    N = max(rank.values())
    for j1, rec in env.items():
        p = label_of(tuple(rec["beta"]))
        coeffs = [cf for cf in rec["coeffs"] if cf]
        sh = N - rank[p]
        geoms = [tuple(sorted((e + sh, m) for e, m in g)) for g in geo[p]]
        for sgn in (-1, 1):
            # coefficient(v) = sum_e c_e (-1)^e v^{sgn*e}  -> back to t-exponents
            ms = []
            for cf in coeffs:
                lst = []
                for e, c in cf.items():
                    e = int(e)
                    te = e * sgn
                    lst.append((te, c * (-1) ** te))
                ms.append(tuple(sorted(lst)))
            ok = Counter(ms) == Counter(geoms)
            if ok:
                allok[sgn] += 1
        tot = sum(m for g in geoms for e, m in g)
        print("  envelope %s (|J| = %d; lambda = omega - %s): types %d (geometry: components through p %d), summands %d, match t=-v^{-1}: %s, t=-v: %s"
              % (p, rank[p], rec["beta"], len(coeffs), len(geoms), tot,
                 Counter([tuple(sorted(((int(e) * -1), c * (-1) ** (int(e) * -1)) for e, c in cf.items())) for cf in coeffs]) == Counter(geoms),
                 Counter([tuple(sorted(((int(e)), c * (-1) ** (int(e))) for e, c in cf.items())) for cf in coeffs]) == Counter(geoms)))
    print("%s: envelopes matching the hyperbolic stalks as multisets: t = -v^{-1}: %d / %d ; t = -v: %d / %d"
          % (case, allok[-1], len(env), allok[1], len(env)))


if __name__ == "__main__":
    main()
