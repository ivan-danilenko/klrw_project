"""
Comparison map G : C_Phi -> C (tree differential) in the complete ansatz: existence, uniqueness,
null-homotopic maps; G is stored term by term.

    sage -python 11_solve.py TYPE RANK RED WORD [RED WORD ...] [--nohtpy] [--nosave]
    sage -python 11_solve.py --file LIST [--nohtpy]        (LIST: lines "TYPE RANK RED WORD")

For each word prints: cyclic (find_cycle), tree d^2 = 0, number of unknowns, dim of the space of
chain maps C_Phi -> C, dim of its subspace of null-homotopic maps (d_Phi s + s d), and whether the
composite Gamma^(1)...Gamma^(m) of Conjecture H is a chain map equal to the solution with G_0 = 1.
If the composite is not a chain map, G is solved for directly (exact, over QQ, with G_0 = 1).
Data: 11_data/G_<T><n>_W<red>_<word>.jsonl (header; one record per component and bracket term:
klrw basis terms with coefficients in the labelled source dots, and the labelled-basis expansion).
"""
import os, sys, json, time, importlib
from collections import defaultdict
import numpy as np, scipy.sparse as sp
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L11 = importlib.import_module("11_lib")
L6 = L11.L6
A8 = importlib.import_module("08_alg")
from cupbrane import rank_mod_p          # noqa: E402
from cyclefree import find_cycle         # noqa: E402


def homotopy_rank(S, sys_, d):
    hs = L6.ChainMapSystem(S, S.dPhi, d, S.degPhi, S.deg, hdeg=1, sgn=-1)
    if not hs.vars:
        return 0, 0
    index = {}
    for k, (I, J, b) in enumerate(sys_.vars):
        (c,) = L6.coords(b).keys()
        index[(I, J), c] = k
    inv_rows = {v: k for k, v in hs.rows.items()}
    rows, cols, vals = [], [], []
    for (row, k), v in hs.entries.items():
        if v:
            key = inv_rows[row]
            rows.append(index[key]); cols.append(k); vals.append(v)
    if not vals:
        return 0, len(hs.vars)
    M = sp.csr_matrix((vals, (rows, cols)), shape=(len(sys_.vars), len(hs.vars)), dtype=np.int64)
    return rank_mod_p(M), len(hs.vars)


def solve_direct(S, sys_):
    """exact solution with G_0 = 1 (block elimination over QQ)."""
    cols = defaultdict(dict)
    for (row, k), v in sys_.entries.items():
        if v:
            cols[k][row] = v
    empty = frozenset()
    k0 = [k for k, (I, J, b) in enumerate(sys_.vars) if I == empty and J == empty][0]
    n = len(sys_.vars)
    col_list = [cols.get(k, {}) for k in range(n)]
    col_list[k0] = dict(col_list[k0]); col_list[k0]["norm"] = 1
    res = A8.solve_affine(col_list, {"norm": 1})
    if res is None:
        return None, None
    y0, ker = res
    return sys_.assemble(y0), len(ker)


def equal_maps(S, A, B):
    keys = set(A) | set(B)
    for I in keys:
        a, b = A.get(I, {}), B.get(I, {})
        for J in set(a) | set(b):
            if not (a.get(J, S.KLRW.zero()) - b.get(J, S.KLRW.zero())).is_zero():
                return False
    return True


def store(C, G, path, header):
    S = C.S
    with open(path, "w") as fh:
        fh.write(json.dumps({"header": header}) + "\n")
        for I in sorted(G, key=lambda I: (len(I), sorted(I))):
            src = C.Lb.std(I)
            for J in sorted(G[I], key=sorted):
                el = G[I][J]
                kl = []
                for sigma, word, coeff in L6.terms_of(S, I, J, el):
                    kl.append({"sigma": list(sigma), "cycles": L11.cyc(sigma), "word": list(word),
                               "coeff": str(C.conv_poly(src, coeff).factor())})
                br = []
                for tau, f in sorted(C.brackets(I, J, el).items()):
                    br.append({"tau": list(tau), "cycles": L11.cyc(tau), "poly": bool(L11.is_poly(f)),
                               "coeff": L11.poly_str(f)})
                fh.write(json.dumps({"I": sorted(I), "J": sorted(J), "klrw": kl, "brackets": br}) + "\n")


def run(ct, red, word, htpy=True, save=True):
    t0 = time.time()
    C = L11.Ctx(ct, red, word)
    S = C.S
    cyc = find_cycle(S.stack, max_pairs=4) is not None
    dT = S.full(S.d)
    d2 = all(not row for row in S.compose(dT, dT).values())
    sys_ = L6.ChainMapSystem(S, S.dPhi, S.d, S.degPhi, S.deg)
    A = sys_.scipy()
    dim = len(sys_.vars) - rank_mod_p(A)
    hrk, hn = homotopy_rank(S, sys_, S.d) if htpy else (None, None)
    Gc = C.G_composite()
    comp_ok = not C.is_chain_map(Gc)
    G, how = (Gc, "composite H") if comp_ok else (None, None)
    kerdim = None
    if G is None:
        Gp = C.G_composite(plus=True)
        if not C.is_chain_map(Gp):
            G, how = Gp, "composite H+"
    if G is None and d2:
        G, kerdim = solve_direct(S, sys_)
        how = "solved" if G is not None else "none"
    diag = None
    if G is not None:
        diag = all((G.get(I, {}).get(I, S.KLRW.zero()) - S.zI(I) * (1 if True else 1)).is_zero() or
                   (G.get(I, {}).get(I, S.KLRW.zero()) + S.zI(I)).is_zero() for I in L6.subsets(S.m))
    line = ("{}{} red {} word {}: cyclic {}, tree d^2=0 {}, unknowns {}, chain maps dim {}, null-homotopic {} "
            "(homotopy unknowns {}), composite H chain map {}, G from: {}, diag = +-zeta_I {}  [{:.0f}s]").format(
        ct[0], ct[1], red, "".join(map(str, word)), cyc, d2, len(sys_.vars), dim, hrk, hn, comp_ok, how, diag,
        time.time() - t0)
    print(line, flush=True)
    if save and G is not None:
        path = os.path.join(L11.DATA, "G_%s%d_W%d_%s.jsonl" % (ct[0], ct[1], red, "".join(map(str, word))))
        store(C, G, path, {"type": ct, "red": red, "word": "".join(map(str, word)), "cyclic": cyc,
                           "tree_d2": d2, "unknowns": len(sys_.vars), "chain_map_dim": dim,
                           "null_homotopic_dim": hrk, "G_from": how, "composite_H_ok": comp_ok})
    return dict(cyclic=cyc, d2=d2, dim=dim, htpy=hrk, comp=comp_ok, how=how)


if __name__ == "__main__":
    args = sys.argv[1:]
    htpy = "--nohtpy" not in args
    save = "--nosave" not in args
    args = [a for a in args if a not in ("--nohtpy", "--nosave")]
    cases = []
    if args[0] == "--file":
        for line in open(args[1]):
            if line.strip() and not line.startswith("#"):
                t, n, r, w = line.split()
                cases.append(([t, int(n)], int(r), tuple(int(c) for c in w)))
    else:
        ct = [args[0], int(args[1])]
        for r, w in zip(args[2::2], args[3::2]):
            cases.append((ct, int(r), tuple(int(c) for c in w)))
    for ct, r, w in cases:
        try:
            run(ct, r, w, htpy=htpy, save=save)
        except Exception as e:
            print("{}{} red {} word {}: ERROR {}".format(ct[0], ct[1], r, "".join(map(str, w)), repr(e)), flush=True)
