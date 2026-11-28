"""
The last step with h AND F unknown (11 Remark 1.1: a linear problem), on a whole cube, for an arbitrary
prefix differential d' (a file in 08's json format for the prefix word, or the tree formula), relative to
a base homotopy h0 (the transport formula of the tree terms of d', 11 Def. 4.5):

    E'_0 + [d_w, dh] - zeta_m eps = 0      on EVERY component I -> K (m in I, m not in K),
    E'_0 = Phi_m + sum_{J in C_R} d_w h0 - sum_{J in C_L} h0 d_w - zeta_m F_T,

dh: complete homogeneous ansatz (08_comb DFS, dots, extra N_m dots of the colour of m) on every cone
component; eps: complete dotted ansatz of r-degree >= RMIN on every component C_R -> C_L.  Reports the
rank, the dimension of the solution space, of its part with eps = 0, hence of the projection to F, and
the l1-minimal integer correction dh (relative to h0), grouped by component and bijection; saves it.

    sage -python 11_joint.py TYPE RANK RED WORD [prefix=FILE] [rmin=3] [base=tree|none] [save=NAME] [nomon]
"""
import sys, os, json, time, importlib, itertools
from collections import defaultdict
import numpy as np, scipy.sparse as sp
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L6 = importlib.import_module("06_lib")
TR = importlib.import_module("11_transport")
RP = importlib.import_module("11_repair")
LOC = importlib.import_module("11_local")
from cupbrane import solve_integer, rank_mod_p  # noqa: E402


def run(ct, red, word, prefix=None, rmin=3, base="tree", save=None, monotone=True, verbose=True):
    t0 = time.time()
    R = RP.Repair(ct, red, word, plus=True, rmin=rmin, prefix=prefix)
    S, m = R.S, R.m
    hc = {}
    def h(I):
        if I not in hc:
            hc[I] = TR.transport_row(S, I) if base == "tree" else {I: L6.step_formula_row(S, I, m)[I]}
        return hc[I]
    R.h = h
    V = list(L6.subsets(m))
    CR = [I for I in V if m in I]
    CL = [I for I in V if m not in I]
    cols = []
    for I in CR:
        for J in CL:
            if len(J) == len(I):
                for el in R.cands(I, J, {R.c: R.Nm}, rmin=1, monotone=monotone):
                    cols.append(("h", I, J, el))
    nh = len(cols)
    comps = [(I, K) for I in CR for K in CL if len(K) == len(I) - 1]
    for I, K in comps:
        for el in R.cands(I, K, {}, rmin=rmin, monotone=monotone):
            cols.append(("e", I, K, el))
    ne = len(cols) - nh
    if verbose:
        print("{}{} red {} {}: prefix {}; base {}; unknowns dh {}, eps {} (r >= {})  [{:.0f}s]".format(
            ct[0], ct[1], red, "".join(map(str, word)), os.path.basename(prefix) if prefix else "tree",
            base, nh, ne, rmin, time.time() - t0), flush=True)
    ridx = {}
    ent = defaultdict(int)
    def add(col, I, K, el, sgn):
        for cc, v in L6.coords(el).items():
            r = ridx.setdefault((I, K, cc), len(ridx))
            ent[r, col] += sgn * int(v)
    above = {I: R.sources_above(I) for I in CR}
    zc = {I: h(I)[I] for I in CR}
    for col, (kind, I, J, el) in enumerate(cols):
        if kind == "h":
            for Ipp in above[I]:
                add(col, Ipp, J, R.d(Ipp)[I] * el, +1)
            for K, b in R.d(J).items():
                add(col, I, K, el * b, -1)
        else:
            add(col, I, J, zc[I] * el, -1)
    rhs = defaultdict(int)
    nondiv = 0
    for I, K in comps:
        E = R.E0(I, K)
        if not E.is_zero() and LOC.divide_el(S, E, LOC.poly_of_diag(S, zc[I])) is None:
            nondiv += 1
        for cc, v in L6.coords(E).items():
            r = ridx.setdefault((I, K, cc), len(ridx))
            rhs[r] -= int(v)
    keys = list(ent)
    A = sp.csr_matrix(([ent[k] for k in keys], ([k[0] for k in keys], [k[1] for k in keys])), shape=(len(ridx), len(cols)), dtype=np.int64)
    b = sp.csc_matrix(([rhs[r] for r in rhs], (list(rhs), [0] * len(rhs))), shape=(len(ridx), 1), dtype=np.int64)
    rk = rank_mod_p(A)
    rka = rank_mod_p(sp.hstack([A, b]).tocsr())
    rkh = rank_mod_p(A[:, :nh]) if nh else 0
    res = {"word": "".join(map(str, word)), "type": ct, "red": red, "prefix": os.path.basename(prefix) if prefix else "tree",
           "nondivisible_with_base": nondiv, "unknowns_h": nh, "unknowns_eps": ne, "rank": rk, "solvable": rk == rka,
           "solution_dim": nh + ne - rk, "dim_eps_fixed": nh - rkh, "dim_F_projection": (nh + ne - rk) - (nh - rkh)}
    if verbose:
        print("  base: {} components not divisible; system {} x {}: rank {} (augmented {}): {}; solution space {}, "
              "with eps fixed {}, projection to F {}  [{:.0f}s]".format(
                  nondiv, A.shape[0], A.shape[1], rk, rka, "SOLVABLE" if rk == rka else "NOT solvable",
                  res["solution_dim"], res["dim_eps_fixed"], res["dim_F_projection"], time.time() - t0), flush=True)
    if rk == rka:
        x = solve_integer(A, b, weights=[1.0] * nh + [0.001] * ne)
        dh = defaultdict(lambda: S.KLRW.zero())
        for k in range(nh):
            if x[k]:
                kind, I, J, el = cols[k]
                dh[(I, J)] += S.D(int(x[k])) * el
        dh = {k: v for k, v in dh.items() if not v.is_zero()}
        res["l1_dh_terms"] = int(np.count_nonzero(x[:nh]))
        res["l1_eps_terms"] = int(np.count_nonzero(x[nh:]))
        res["l1_dh_components"] = len(dh)
        if verbose:
            print("  l1-minimal: |dh| = {} terms in {} components, |eps| = {} terms".format(
                res["l1_dh_terms"], len(dh), res["l1_eps_terms"]), flush=True)
            for (I, J), el in sorted(dh.items(), key=lambda kv: (sorted(kv[0][0]), sorted(kv[0][1]))):
                for sigma, w, coeff in L6.terms_of(S, I, J, el):
                    print("    dh {:>16} -> {:<16} sigma {:<26} len {:2d}  {}".format(
                        L6.fmt_set(I), L6.fmt_set(J), L6.cycles_str(sigma), len(w), coeff.factor()), flush=True)
        if save:
            out = []
            names = list(S.D.variable_names())
            for (I, J), el in dh.items():
                for sigma, w, coeff in L6.terms_of(S, I, J, el):
                    for e, c in coeff.dict().items():
                        out.append([sorted(I), sorted(J), list(sigma), {names[i]: int(p) for i, p in enumerate(e) if p}, int(c)])
            # the quotient F as well: F = F_T + eps
            F = []
            for k in range(nh, len(cols)):
                if x[k]:
                    kind, I, K, el = cols[k]
                    for sigma, w, coeff in L6.terms_of(S, I, K, S.D(int(x[k])) * el):
                        for e, c in coeff.dict().items():
                            F.append([sorted(I), sorted(K), list(sigma), {names[i]: int(p) for i, p in enumerate(e) if p}, int(c)])
            res["dh_terms"] = out
            res["eps_terms"] = F
            json.dump(res, open(os.path.join(HERE, "11_data", "joint_" + save + ".json"), "w"), indent=0)
    return res


if __name__ == "__main__":
    args = sys.argv[1:]
    opts = {a.split("=")[0]: a.split("=")[1] for a in args if "=" in a}
    pos = [a for a in args if "=" not in a and a != "nomon"]
    ct = [pos[0], int(pos[1])]
    run(ct, int(pos[2]), tuple(int(c) for c in pos[3]), prefix=opts.get("prefix"), rmin=int(opts.get("rmin", 3)),
        base=opts.get("base", "tree"), save=opts.get("save"), monotone="nomon" not in args)
