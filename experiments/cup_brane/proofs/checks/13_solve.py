"""
13 -- where the recursion fails: local joint solve of (star) for a correction dh of the GENERATED homotopy
(13_lib.Gen) together with eps = F - F_T (r-degree >= 3), with the prefix differential = our own recursion
D(m-1) (11 Remark 1.1: linear; 11_repair.Repair does the linear algebra, monotone complete ansatz).

    sage -python 13_solve.py TYPE RANK RED WORD [near=0|1] [opt=...]

Steps: run the recursion at the last step m on every source (whole cube, or the closure of tops=...), collect
the non-divisible components, solve for dh on the cone components out of the failing sources, print the
l1-minimal correction grouped by component and bijection.
"""
import sys, os, time, json, importlib, itertools
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R13 = importlib.import_module("13_lib")
RUN = importlib.import_module("13_run")
RP = importlib.import_module("11_repair")
L6 = importlib.import_module("06_lib")

import numpy as np, scipy.sparse as sp
from collections import defaultdict, Counter
from cupbrane import solve_integer, rank_mod_p  # noqa: E402


def restricted_run(self, failing, m_, srcs=None, monotone=True):
    S, m = self.S, self.m
    t0 = time.time()
    allv = [frozenset(c) for k in range(m + 1) for c in itertools.combinations(range(1, m + 1), k)]
    hcomp = set()
    if srcs is not None:          # dh on every cone component from the given sources
        for I in srcs:
            for J in allv:
                if m not in J and len(J) == len(I):
                    hcomp.add((I, J))
    for I0, K0 in failing:
        for J in allv:
            if m not in J and len(J) == len(I0) and K0 in self.d(J):
                hcomp.add((I0, J))
        pass   # (Jp -> K0) components omitted (restricted ansatz)
    cols = []        # (kind, I, J, element)
    for I, J in sorted(hcomp, key=lambda p: (sorted(p[0]), sorted(p[1]))):
        for el in self.cands(I, J, {self.c: self.Nm}, rmin=1, monotone=monotone):
            cols.append(("h", I, J, el))
    nh = len(cols)
    print("dh: {} components, {} candidates  [{:.0f}s]".format(len(hcomp), nh, time.time() - t0), flush=True)
    # rows touched by dh
    rows = set()
    allowed = None if srcs is None else set(srcs)
    self.allowed = allowed
    for kind, I, J, el in cols:
        for Ipp in self.sources_above(I):
            if allowed is not None and Ipp not in allowed:
                continue
            for K in self.d(J).keys() if False else []:
                pass
            rows.add(("up", Ipp, J))
        for K in self.d(J):
            rows.add(("dn", I, K))
    touched = set()
    for kind, I, J in rows:
        touched.add((I, J))
    touched |= set(failing)
    print("touched components: {}  [{:.0f}s]".format(len(touched), time.time() - t0), flush=True)
    for I, K in sorted(touched, key=lambda p: (sorted(p[0]), sorted(p[1]))):
        for el in self.cands(I, K, {}, rmin=self.rmin):
            cols.append(("e", I, K, el))
    print("eps candidates: {}  [{:.0f}s]".format(len(cols) - nh, time.time() - t0), flush=True)
    ridx = {}
    ent = defaultdict(int)

    def add(col, I, K, el, sgn):
        for cc, v in L6.coords(el).items():
            if (I, K) not in touched:
                raise RuntimeError("untouched component hit")
            r = ridx.setdefault((I, K, cc), len(ridx))
            ent[r, col] += sgn * int(v)
    zc = {}
    for col, (kind, I, J, el) in enumerate(cols):
        if kind == "h":
            for Ipp in self.sources_above(I):
                if allowed is not None and Ipp not in allowed:
                    continue
                add(col, Ipp, J, self.d(Ipp)[I] * el, +1)
            for K, b in self.d(J).items():
                add(col, I, K, el * b, -1)
        else:
            if I not in zc:
                zc[I] = self.h(I)[I]
            add(col, I, J, zc[I] * el, -1)
    rhs = defaultdict(int)
    for I, K in touched:
        for cc, v in L6.coords(self.E0(I, K)).items():
            r = ridx.setdefault((I, K, cc), len(ridx))
            rhs[r] -= int(v)
    keys = list(ent)
    A = sp.csr_matrix(([ent[k] for k in keys], ([k[0] for k in keys], [k[1] for k in keys])), shape=(len(ridx), len(cols)), dtype=np.int64)
    b = sp.csc_matrix(([rhs[r] for r in rhs], (list(rhs), [0] * len(rhs))), shape=(len(ridx), 1), dtype=np.int64)
    rk, rka = rank_mod_p(A), rank_mod_p(sp.hstack([A, b]).tocsr())
    print("system {} x {}: rank {}, augmented {}: {}  [{:.0f}s]".format(A.shape[0], A.shape[1], rk, rka,
          "SOLVABLE" if rk == rka else "not solvable", time.time() - t0), flush=True)
    if rk != rka:
        return None
    wts = [1.0] * nh + [0.01] * (len(cols) - nh)
    x = solve_integer(A, b, weights=wts)
    print("l1-minimal correction: |dh| = {}, |eps| = {}".format(int(np.count_nonzero(x[:nh])), int(np.count_nonzero(x[nh:]))))
    out = defaultdict(lambda: S.KLRW.zero())
    for k in range(nh):
        if x[k]:
            kind, I, J, el = cols[k]
            out[(I, J)] += S.D(int(x[k])) * el
    for (I, J), el in sorted(out.items(), key=lambda kv: (sorted(kv[0][0]), sorted(kv[0][1]))):
        for sigma, w, coeff in L6.terms_of(S, I, J, el):
            print("  dh {:>16} -> {:<16} sigma {:<28} len {:2d}  {}".format(L6.fmt_set(I), L6.fmt_set(J), L6.cycles_str(sigma), len(w), coeff.factor()))
    eps = defaultdict(lambda: S.KLRW.zero())
    for k in range(nh, len(cols)):
        if x[k]:
            kind, I, J, el = cols[k]
            eps[(I, J)] += S.D(int(x[k])) * el
    for (I, J), el in sorted(eps.items(), key=lambda kv: (sorted(kv[0][0]), sorted(kv[0][1]))):
        for sigma, w, coeff in L6.terms_of(S, I, J, el):
            print("  eps {:>16} -> {:<16} sigma {:<28} len {:2d}  {}".format(L6.fmt_set(I), L6.fmt_set(J), L6.cycles_str(sigma), len(w), coeff.factor()))
    self.dh = dict(out)
    return out



def main(argv):
    opts = dict(a.split("=", 1) for a in argv if "=" in a)
    pos = [a for a in argv if "=" not in a]
    RUN.set_opts(opts.get("opt"))
    t0 = time.time()
    if pos[0].endswith(".json"):
        data = json.load(open(pos[0]))
        ct, red, word = data["cartan_type"], data["red"], tuple(data["word"])
        srcs = sorted({frozenset(t[0]) for t in data["terms"]}, key=lambda I: (-len(I), sorted(I)))
    else:
        ct = [pos[0], int(pos[1])]; red = int(pos[2]); word = tuple(int(c) for c in pos[3])
        srcs = None
    Rc = R13.Rec(ct, red, word)
    m = Rc.m
    if srcs is None:
        srcs = sorted(L6.subsets(m), key=lambda I: (-len(I), sorted(I)))
    for I in srcs:
        if m in I:
            Rc.D(m, I)
    failing = [(I, K) for (I, K) in Rc.nondiv.get(m, [])]
    other = {k: len(v) for k, v in Rc.nondiv.items() if k != m}
    print("{}{} red {} {}: failing components at step {}: {} (other steps: {})  [{:.0f}s]".format(
        ct[0], ct[1], red, "".join(map(str, word)), m, len(failing), other, time.time() - t0), flush=True)
    for I, K in failing:
        print("   not divisible: {} -> {}".format(L6.fmt_set(I), L6.fmt_set(K)), flush=True)
    if not failing:
        return
    R = RP.Repair(ct, red, word, plus=True, rmin=int(opts.get("rmin", 3)))
    R.S = Rc.S
    R.h = lambda I: Rc.H(m, I)
    R.d = lambda I: Rc.D(m - 1, I)
    if opts.get("near", "0") == "none":
        ss = None
    elif opts.get("near", "0") == "1":
        ss = set()
        for I0, K0 in failing:
            ss.add(I0)
            for x in range(1, m):
                ss.add(I0 ^ {x})
        ss = sorted([I for I in ss if m in I], key=sorted)
    else:
        ss = sorted({I0 for I0, K0 in failing}, key=sorted)
    if opts.get("ansatz") == "transport":
        # structured ansatz for dh: (r,t-monomial) x (at most one extra dot, at the source) x the transport-type
        # drawing Z_j' LS_j' W_j' beta_sigma (j' = sigma^{-1}(m) not in I) -- the shape of every term of h found
        orig_cands = R.cands
        Wd = R.W
        def tcands(I, J, extra, rmin=0, monotone=True, _o=orig_cands):
            if not extra:
                return _o(I, J, extra, rmin=rmin, monotone=monotone)
            key = ("T", I, J)
            if key in R._cand:
                return R._cand[key]
            from collections import Counter as _C
            target = _C(Wd.D(I)); target.subtract(Wd.D(J))
            out = []
            if all(v >= 0 for v in target.values()):
                target = {kk: v for kk, v in target.items() if v}
                for sg in Wd._dfs_sigma(I, J, target, 0):
                    if monotone and any(x not in I and sg[x - 1] in J for x in Wd.slots):
                        continue
                    jp = [x for x in range(1, m + 1) if sg[x - 1] == m]
                    if not jp or jp[0] in I:
                        continue
                    for mono, a in RP.monomials_extra(Wd, Wd.deficit(I, J, sg), extra):
                        if sum(1 for _ in mono) == 0:
                            continue
                        a = dict(a)
                        a[R.c] = a.get(R.c, 0) - (R.Nm - 1)
                        if a[R.c] < 0:
                            continue
                        if a[R.c] == 0:
                            del a[R.c]
                        if sum(a.values()) > 1:
                            continue
                        par = Rc.S.D.one()
                        for nm, pw in mono:
                            par *= Rc.S.D(nm) ** pw
                        base = Rc.gen.transport_diagram(I, m, list(sg), J)
                        if not a:
                            out.append(par * base)
                        else:
                            (cc,) = list(a)
                            lab = Rc.S.labels(I)
                            for x in lab:
                                if x != "W" and Rc.S.col(x) == cc:
                                    out.append(par * Rc.S.dot_of(lab, x) * base)
            R._cand[key] = out
            return out
        R.cands = tcands
    if opts.get("comps") == "b":
        restricted_run(R, failing, m)
    else:
        R.run(failing, srcs=ss)
    # the generated cyclic elements at the failing sources, for comparison
    if ss is None:
        ss = sorted({I0 for I0, K0 in failing}, key=sorted)
    print("generated cyclic elements (components at the failing sources):", flush=True)
    for I in ss:
        for J, el in sorted(Rc.gen._extra[m, I].items(), key=lambda kv: sorted(kv[0])):
            if el is None:
                continue
            for sigma, w, coeff in L6.terms_of(Rc.S, I, J, el):
                print("  gen {:>16} -> {:<16} sigma {:<28} len {:2d}  {}".format(L6.fmt_set(I), L6.fmt_set(J), L6.cycles_str(sigma), len(w), coeff.factor()), flush=True)
    print("configurations at the failing sources:", flush=True)
    for I in ss:
        for j, Q, links in Rc.gen.configs(I, m):
            if len(links) > len(Q) - 1:
                print("  {}: arc ({},{}) Q {} links {}".format(L6.fmt_set(I), j, m, Q, [(Q[u], Q[v]) for u, v in links]), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
