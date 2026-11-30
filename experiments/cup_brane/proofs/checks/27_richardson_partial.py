"""
27 -- test of the predictions P27.1 / P27.2 (27 section 4.3, recorded 08:10) on front 23's PARTIAL component lists:
  P27.1: #components with (p_min, p_max) = (p, p') <= P(mu_p - mu_p'), with equality when the cell of p' is complete;
  P27.2: per complete pair, the dim distribution equals the one seen for the same beta in the 7 complete cases (when beta
         occurs there; beta compared as a root-lattice vector of the same Dynkin type and rank, or of a smaller one after
         stripping zeros at the ends -- only exact equal vectors in the same type are compared).

    python3 27_richardson_partial.py
"""
import os, json, gzip, importlib.util, io, contextlib
from collections import Counter, defaultdict
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("lib27", os.path.join(HERE, "27_lib.py"))
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
spec = importlib.util.spec_from_file_location("r27", os.path.join(HERE, "27_richardson.py"))
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)


def load(fn):
    op = gzip.open if fn.endswith(".gz") else open
    d = json.load(op(os.path.join(HERE, "23_data", fn)))
    comps = d["comps"]
    if isinstance(comps, dict):
        comps = list(comps.values())
    return [(c["fixed"], c["dimK"], c["cell"]) for c in comps]


def setup_spin(n):
    roots = []
    for i in range(n - 1):
        v = [0] * n; v[i] = 1; v[i + 1] = -1
        roots.append(v)
    v = [0] * n; v[n - 2] = 1; v[n - 1] = 1
    roots.append(v)
    def wt(label):
        return [Fraction(1, 2) if c == "+" else Fraction(-1, 2) for c in label]
    return ("D", n), roots, wt


def setup_A(n):
    (t, r), roots, wt, leq = R.setup_A(n)
    return (t, r), roots, wt


def setup_E6():
    C = L.cartan("E", 6)
    W = sorted(L.minuscule_betas(C, 0), key=lambda b: (sum(b), b))     # 23_e6.weights(): label k <-> W[k] = omega_1 - mu
    # work directly in simple-root coordinates: "eps coords" = beta coordinates, roots = unit vectors
    roots = [[1 if j == i else 0 for j in range(6)] for i in range(6)]
    def wt(label):
        b = W[int(label)]
        return [-x for x in b]          # mu = omega_1 - b; differences only matter
    return ("E", 6), roots, wt


CASES = [
    # name, file, setup, complete cells (None = decide by the recorded per-cell prediction)
    ("OGr(5,10)", "ip_Dspin_5_combined.json", lambda: setup_spin(5)),
    ("Gr(3,7)", "ip_A_3_7_combined.json.gz", lambda: setup_A(7)),
    ("Gr(4,8) new cells", "ip_A_4_8_new.json", lambda: setup_A(8)),
    ("OGr(6,12)", "ip_Dspin_6_combined.json", lambda: setup_spin(6)),
    ("E6/P1 cells 0-16", "ip_E6_cells0_16.json", setup_E6),
]


def reference_dims():
    ref = {}
    for name, fn, st in R.CASES:
        with contextlib.redirect_stdout(io.StringIO()):
            groups = R.analyse(name, fn, st)
        (typ, rk), roots, wt, leq = st()
        for (a, b), lst in groups.items():
            beta = tuple(int(x) for x in R.solve(roots, [x - y for x, y in zip(wt(a), wt(b))]))
            dd = Counter(d for d, ip in lst)
            ref[(typ, beta)] = tuple(dd[i] for i in range(max(dd) + 1))
    return ref


def main():
    ref = reference_dims()
    for name, fn, st in CASES:
        (typ, rk), roots, wt = st()
        C = L.cartan(typ, rk)
        P = L.make_qkostant(L.positive_roots(C))
        comps = load(fn)
        labels = sorted({p for f, _, _ in comps for p in f} | {c for _, _, c in comps})
        ref0 = labels[0]
        coord = {p: tuple(R.solve(roots, [u - v for u, v in zip(wt(p), wt(ref0))])) for p in labels}
        def beta_of(a, b):
            return tuple(x - y for x, y in zip(coord[a], coord[b]))
        def leq(a, b):
            x = beta_of(a, b)
            return all(v >= 0 and v.denominator == 1 for v in x)
        # per-cell counts and per-cell predictions
        cells = Counter(c for _, _, c in comps)
        groups = defaultdict(list)
        bad_minmax = 0
        for fixed, dimK, cell in comps:
            mins = [p for p in fixed if all(leq(p, q) for q in fixed)]
            maxs = [p for p in fixed if all(leq(q, p) for q in fixed)]
            if len(mins) != 1 or len(maxs) != 1 or maxs[0] != cell:
                bad_minmax += 1
                continue
            groups[(mins[0], maxs[0])].append(dimK)
        allfixed = sorted({p for f, _, _ in comps for p in f})
        # complete cells: found count = predicted count sum_p P(mu_p - mu_cell) over all fixed points p of X
        # (all weights: labels of fixed points ever seen; for safety use the full weight list of V(omega))
        complete = {}
        for cell, cnt in cells.items():
            pred = 0
            for p in labels:
                x = beta_of(p, cell)
                if all(v >= 0 and v.denominator == 1 for v in x):
                    pred += sum(P(tuple(int(v) for v in x)))
            complete[cell] = (cnt, pred)
        n_eq = n_le = n_viol = 0
        n_ref = n_ref_ok = 0
        viol = []
        for (a, b), lst in groups.items():
            x = beta_of(a, b)
            beta = tuple(int(v) for v in x)
            Pb = sum(P(beta))
            cnt, pred = complete[b]
            if len(lst) > Pb:
                n_viol += 1; viol.append((a, b, beta, len(lst), Pb))
            elif cnt == pred:
                if len(lst) == Pb:
                    n_eq += 1
                else:
                    n_viol += 1; viol.append(("complete cell but fewer", a, b, beta, len(lst), Pb))
            else:
                n_le += 1
            if cnt == pred and len(lst) == Pb and (typ, beta) in ref:
                n_ref += 1
                dd = Counter(lst)
                D = tuple(dd[i] for i in range(max(dd) + 1))
                if D == ref[(typ, beta)]:
                    n_ref_ok += 1
                else:
                    viol.append(("P27.2", a, b, beta, D, ref[(typ, beta)]))
        ncomplete = sum(1 for c, (cnt, pred) in complete.items() if cnt == pred)
        print("%-18s comps %5d (min/max issues %d); cells %d, complete %d; pairs: complete & equal %d, in incomplete cells (<=) %d,"
              " violations %d; P27.2 comparable %d, equal %d"
              % (name, len(comps), bad_minmax, len(cells), ncomplete, n_eq, n_le, n_viol, n_ref, n_ref_ok))
        for v in viol[:8]:
            print("     ", v)


if __name__ == "__main__":
    main()
