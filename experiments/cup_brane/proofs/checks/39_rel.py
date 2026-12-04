"""
39 -- the LOCAL pipeline for the quadratic relations of the basic algebra B, block by block: for each first type T (a
range of types per run) every block R(T, V) (V joined to T by 2-paths; V = T included) from the states, the explicit
elements of the arrows (39_arrows.py: push-pull / Rule SHORT) and the complement idempotents (39_idem.py) only.  No
global elimination, no C' except the number b = [q^2]C'_TV at pairs with a complement end (the certificate).

Normalisation: the Phi normalisation -- the 2-paths are the products Z_TU Z_UV of the explicit elements (whole arrows
Phi_TU with scalar 1; complement arrows Rule SHORT with kappa = 1).

Three kinds of block (T = first type, V = last type, middles U_1 < ... < U_k):
  (W) T != V both whole: 37's rule (Thm 37.3'): the delta = 2 double cosets D: s_T -> s_V (b of them; (H-a) min delta >= 1
      checked), push-pull basis Psi_D (38 Thm 38.2's triangularity: det N != 0 always), coordinates x(U) = c(U) N^-1 with
      c(U) = the coefficients of Z_TU Z_UV at the classes of the d_D; R(T,V) = left kernel of X = (x_D(U)).
  (D) T = V whole: the basis of 38 Thm 38.2: {e_1(R) g_T : R a run of s_T} u {Psi_D : D a self coset, delta(D) = 2};
      FULL coordinates of every 2-cycle (beta_D from the classes of the d_D through N; p_R from the identity component
      minus sum beta_D Id(Psi_D), a linear form in the run sums, solved on many points and checked at all points);
      D(T) = left kernel.  Also the identity-component version D_id(T) (kernel of the identity components alone, which
      is 32's Rule 32.8 in identity-component form), compared with D(T); and (HI) recorded.
  (C) T or V a complement: no basis theorem; the class coefficients of the 2-paths at the base points of the Q value sets
      (all classes; for T = V at random points of the full orbits), compressed by a random projection; R = left kernel,
      CERTIFIED by rank = b = [q^2]C'_TV (then the kernel is exactly the relation space: rank <= dim span <= b).
All arithmetic mod P = 2^31 - 1 at Q value sets; constants (coordinates) must agree at all value sets and are recovered
by rational reconstruction; kernels then computed exactly over Q (W, D) or mod P and reconstructed (C).

    sage -python 39_rel.py CASE --types a:b [--compare] [--tag NAME]
Output: PARTS/<case>_rel/<a>_<b>.json.gz (scratch; merged by 39_merge.py).
"""
import os
import sys
import time
import random
import importlib
from fractions import Fraction
from collections import Counter, defaultdict, OrderedDict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
X = importlib.import_module("39_lib")
I = importlib.import_module("39_idem")
P = X.P


def load_arrow_table(case):
    p = os.path.join(X.DATA, "arrows_%s.json.gz" % case)
    if os.path.exists(p):
        d = X.jload(p)
    else:
        d = {}
        k = 0
        while True:
            fs = [f for f in os.listdir(X.DATA) if f.startswith("arrows_%s_p" % case)]
            break
        for f in fs:
            d.update(X.jload(os.path.join(X.DATA, f)))
    return {tuple(int(x) for x in k.split(",")): v for k, v in d.items()}


def load_stored(case):
    p31 = os.path.join(HERE, "R31_data", "rel_%s.json.gz" % case)
    p36 = os.path.join(HERE, "36_data", "rel_%s.json.gz" % case)
    p = p31 if os.path.exists(p31) else (p36 if os.path.exists(p36) else None)
    if p is None:
        return None, None
    d = X.jload(p)
    return d, p


def stored_block(st, T, V, Us):
    key = "%d,%d" % (T, V)
    rows = st["rel"].get(key, [])
    mids = st["mids"].get(key, [])
    if mids and sorted(int(u) for u in mids) != list(Us):
        return None
    pos = {U: i for i, U in enumerate(Us)}
    out = []
    for row in rows:
        r = [Fraction(0)] * len(Us)
        for u, c in row:
            r[pos[int(u)]] = Fraction(c)
        out.append(r)
    return out


class LRU(OrderedDict):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def get2(self, k):
        if k in self:
            self.move_to_end(k)
            return self[k]
        return None

    def put(self, k, v):
        self[k] = v
        if len(self) > self.n:
            self.popitem(last=False)


def compress(rows, m, rnd):
    """rows: list of 1-d int64 arrays (values < P).  Random projection to m columns (coefficients < 2^20), mod P."""
    M = np.array(rows, dtype=np.int64)
    if M.shape[1] <= m:
        return [list(map(int, r)) for r in M]
    Rm = np.array([[rnd.randrange(1, 2 ** 20) for _ in range(m)] for _ in range(M.shape[1])], dtype=np.int64)
    out = np.zeros((M.shape[0], m), dtype=np.int64)
    for c0 in range(0, M.shape[1], 1024):
        out = (out + (M[:, c0:c0 + 1024] @ Rm[c0:c0 + 1024]) % P) % P
    return [list(map(int, r)) for r in out]


def coords_const(vals_q):
    """vals_q: list over q of lists of ints mod P (one coordinate vector per value set); constant? -> Fractions"""
    v0 = vals_q[0]
    if any(v != v0 for v in vals_q[1:]):
        return None
    out = []
    for x in v0:
        f = X.ratrec(x)
        if f is None:
            return None
        out.append(f)
    return out


def main():
    a = sys.argv[1:]
    case = a[0]
    lo, hi = (int(x) for x in a[a.index("--types") + 1].split(":"))
    if "--pred" in a:
        X.print_pred(a[a.index("--pred") + 1])
    compare = "--compare" in a
    tag = a[a.index("--tag") + 1] if "--tag" in a else ""
    C = X.Case(case)
    E = C.E
    hi = min(hi, C.n)
    Gget = I.Gstore(case)
    arr = load_arrow_table(case)
    assert set(arr) == C.aset, "arrow table does not match the arrow list"
    st, stp = load_stored(case) if compare else (None, None)
    X.log("%s: types %d..%d of %d (%d complements), %d arrows, Q = %d, |G| = %d; c2 %s; compare with %s" % (
        case, lo, hi, C.n, C.n - C.nW, len(C.arrows), E.Q, E.nG, "available" if C.c2 is not None else "NOT available",
        stp))
    rnd = random.Random(3939 + lo)
    base_cache = LRU(60000)
    stat = Counter()
    res = {}
    t_start = time.time()

    def Zfull(T, U):
        return X.arrow_op(C, T, U, arr[(T, U)][0], Gget)

    def Zbase(U, V):
        z = base_cache.get2((U, V))
        if z is None:
            z = E.base(Zfull(U, V))
            base_cache.put((U, V), z)
        return z

    for T in range(lo, hi):
        s = C.st[T]
        rep = E.rep_table(s)
        A = {U: Zfull(T, U) for U in C.out[T]}
        mids = defaultdict(list)
        for U in C.out[T]:
            for V in C.out[U]:
                mids[V].append(U)
        for V in sorted(mids):
            Us = sorted(mids[V])
            k = len(Us)
            v = C.st[V]
            rec = {"m": Us}
            if T == V and C.whole[T]:
                kind = "D"
            elif C.whole[T] and C.whole[V]:
                kind = "W"
            else:
                kind = "C"
            rec["k"] = kind
            c2 = C.c2.get((T, V), 0) if C.c2 is not None else None
            if kind in ("W", "D"):
                cos = X.cosets(E.adj, s, v)
                D2 = [c for c in cos if c["delta"] == 2]
                b = len(D2)
                if kind == "W":
                    stat["W: (H-a) min delta >= 1: %s" % (min(c["delta"] for c in cos) >= 1)] += 1
                else:
                    stat["D: (HI) every delta=2 self coset has an involution as run-minimal representative: %s" % all(
                        all(c["d"][c["d"][p]] == p for p in range(len(s))) for c in D2)] += 1
                    runsR = runs_all(s)
                    b_full = b + len(runsR)
                    rec["HI"] = all(all(c["d"][c["d"][p]] == p for p in range(len(s))) for c in D2)
                if c2 is not None:
                    bb = b if kind == "W" else b + len(runs_all(s))
                    stat["%s: b (from cosets) = [q^2]C': %s" % (kind, bb == c2)] += 1
                keys = [int(rep[E.gindex(c["d"], s, v)]) for c in D2]
                assert len(set(keys)) == len(keys)
                psis = [E.pp(s, v, c["d"]) for c in D2]
                Nq = [[[int(psis[i][keys[j]][q, E.e]) if keys[j] in psis[i] else 0 for j in range(b)]
                       for i in range(b)] for q in range(E.Q)]
                Xm = []
                bad = False
                Bfull = {}
                for U in Us:
                    if kind == "D":
                        Bfull[U] = Zfull(U, V)
                        Bb = E.base(Bfull[U])
                    else:
                        Bb = Zbase(U, V)
                    cb = E.comp_base(A[U], Bb, s, keys) if b else {}
                    xs = []
                    for q in range(E.Q):
                        if b:
                            xq = X.solve_mod(Nq[q], [int(cb[kk][q]) for kk in keys])
                            if xq is None:
                                bad = True
                                xq = [0] * b
                        else:
                            xq = []
                        xs.append(xq)
                    xc = coords_const(xs)
                    if xc is None:
                        bad = True
                        xc = [Fraction(0)] * b
                    Xm.append(xc)
                if bad:
                    stat["%s: COORDINATES NOT CONSTANT or N singular" % kind] += 1
                if kind == "D":
                    # identity components; the linear form in the run sums
                    eidx = int(rep[E.e])
                    Id_psi = [psis[i].get(eidx, np.zeros((E.Q, E.nG), dtype=np.int64)) for i in range(b)]
                    e1 = []
                    pk = E.pk(s)
                    for (c, p0, ln) in runsR:
                        acc = np.zeros((E.Q, E.nG), dtype=np.int64)
                        for p in range(p0, p0 + ln):
                            acc = (acc + E.vals[pk[p]]) % P
                        e1.append(acc.reshape(-1))
                    npts = E.Q * E.nG
                    sel = rnd.sample(range(npts), min(npts, 3 * len(runsR) + 8))
                    idrows = []
                    for iu, U in enumerate(Us):
                        IdU = X.comp_class_full(E, A[U], Bfull[U], s, eidx)
                        idrows.append(IdU.reshape(-1))
                        L = IdU.copy()
                        for i in range(b):
                            L = (L - Xm[iu][i].numerator * pow(Xm[iu][i].denominator, P - 2, P) % P * Id_psi[i]) % P
                        L = L.reshape(-1)
                        # solve sum_R p_R e1_R = L on the selected points, check at all points
                        Mrows = [[int(e1[r][j]) for r in range(len(runsR))] + [int(L[j])] for j in sel]
                        sol = lsq_mod(Mrows, len(runsR))
                        ok = sol is not None
                        if ok:
                            chk = np.zeros(npts, dtype=np.int64)
                            for r in range(len(runsR)):
                                chk = (chk + sol[r] * e1[r]) % P
                            ok = bool((chk == L).all())
                        if not ok:
                            stat["D: IDENTITY COMPONENT NOT A LINEAR FORM IN THE RUN SUMS (basis failure)"] += 1
                            sol = [0] * len(runsR)
                        pr = [X.ratrec(x) for x in sol]
                        if any(x is None for x in pr):
                            stat["D: run-sum coordinate not reconstructed"] += 1
                            pr = [Fraction(0)] * len(runsR)
                        Xm[iu] = Xm[iu] + pr
                    ker = X.left_kernel_frac(Xm, k)
                    # identity-component version (32's Rule 32.8): kernel of the identity components at 40 points
                    pts = rnd.sample(range(npts), min(npts, max(40, 2 * k + 8)))
                    rk_id, ker_id = X.rank_mod([[int(r[j]) for j in pts] for r in idrows])
                    same = X.same_rowspace_mod(ker_id, X.frac_rows_mod(ker))
                    stat["D: identity components give the same D(T) as full coordinates: %s" % same] += 1
                    rec["idsame"] = same
                    rec["bfull"] = b_full
                    rk_full = k - len(ker)
                    stat["D: rank of the full coordinate matrix = dim B_2(T,T) (2-cycles span): %s" % (
                        rk_full == b_full)] += 1
                else:
                    ker = X.left_kernel_frac(Xm, k) if b else [[Fraction(int(i == j)) for j in range(k)]
                                                               for i in range(k)]
                    rk = k - len(ker)
                    stat["W: rank X = b: %s" % (rk == b)] += 1
                for row in Xm:
                    for x in row:
                        stat["%s: coordinate value %s" % (kind, x)] += 1
                rec["b"] = b
                rec["X"] = [[str(x) for x in row] for row in Xm]
                rec["r"] = [[str(x) for x in row] for row in ker]
            else:
                # complement block: evaluation functionals, certificate rank = b
                if T == V:
                    cols = []
                    for U in Us:
                        Cu = E.sym(E.comp(A[U], Zfull(U, V)), s)
                        cols.append(Cu)
                    keys = sorted(set(kk for Cu in cols for kk in Cu))
                    npts = E.Q * E.nG
                    pts = rnd.sample(range(npts), min(npts, 24))
                    rows = []
                    for Cu in cols:
                        r = []
                        for kk in keys:
                            arr_ = Cu.get(kk)
                            r.extend([int(arr_.reshape(-1)[j]) for j in pts] if arr_ is not None else [0] * len(pts))
                        rows.append(np.array(r, dtype=np.int64))
                else:
                    cbs = [E.comp_base(A[U], Zbase(U, V), s, None) for U in Us]
                    keys = sorted(set(kk for cb in cbs for kk in cb))
                    rows = [np.concatenate([cb[kk] if kk in cb else np.zeros(E.Q, dtype=np.int64) for kk in keys])
                            for cb in cbs]
                m = (c2 if c2 is not None else k) + 8
                cm = compress(rows, m, rnd)
                rk, kerm = X.rank_mod(cm)
                if c2 is not None:
                    cert = (rk == c2)
                    stat["C: certificate rank = [q^2]C': %s" % ("holds" if cert else ("FAILS (rank %s b)" % (
                        "<" if rk < c2 else ">")))] += 1
                else:
                    cert = None
                    stat["C: no [q^2]C' available (uncertified)"] += 1
                rr = []
                okr = True
                for row in kerm:
                    fr = [X.ratrec(x) for x in row]
                    if any(f is None for f in fr):
                        okr = False
                        fr = [Fraction(0)] * len(row)
                    rr.append(fr)
                if not okr:
                    stat["C: kernel row not reconstructed"] += 1
                rec["b"] = c2
                rec["rank"] = rk
                rec["cert"] = cert
                rec["r"] = [[str(x) for x in row] for row in rr]
                rec["rmod"] = kerm if not okr else None
                ctl_in = ("mod", cm)
            if kind in ("W", "D"):
                ctl_in = ("frac", Xm)
            if compare:
                sb = stored_block(st, T, V, Us)
                if sb is None:
                    stat["%s: stored block has different middles" % kind] += 1
                else:
                    if rec.get("rmod"):
                        eq = X.same_rowspace_mod(rec["rmod"], X.frac_rows_mod(sb))
                    else:
                        eq = X.rref_frac([[Fraction(x) for x in r] for r in rec["r"]]) == X.rref_frac(sb)
                    stat["%s: = stored relations: %s" % (kind, eq)] += 1
                    rec["eq"] = eq
                    # negative control (c1): one 2-path negated (a middle in the support of a stored relation, whose
                    # row is non-zero), when the stored block is neither 0 nor everything: must change the kernel
                    if 0 < len(sb) < k:
                        typ, M_ = ctl_in
                        supp = [i for i in range(k) if any(r[i] != 0 for r in sb) and any(x != 0 for x in M_[i])]
                        if supp:
                            i0 = supp[0]
                            if typ == "frac":
                                Mc = [list(r) for r in M_]
                                Mc[i0] = [-x for x in Mc[i0]]
                                kc = X.left_kernel_frac(Mc, k)
                                det = X.rref_frac(kc) != X.rref_frac(sb)
                            else:
                                Mc = [list(r) for r in M_]
                                Mc[i0] = [(P - x) % P for x in Mc[i0]]
                                _, kc = X.rank_mod(Mc)
                                det = not X.same_rowspace_mod(kc, X.frac_rows_mod(sb))
                            stat["%s: control (one 2-path negated) detected: %s" % (kind, det)] += 1
                    if not eq and stat["printed fails"] < 5:
                        stat["printed fails"] += 1
                        X.log("   MISMATCH", kind, T, V, Us, rec.get("r"), [[str(x) for x in r] for r in sb])
            res["%d,%d" % (T, V)] = rec
            stat["blocks %s" % kind] += 1
        if (T - lo + 1) % 50 == 0 or T + 1 == hi:
            el = time.time() - t_start
            X.log("  types %d..%d done (%d blocks, %.1f s, %.3f s/type); %s" % (
                lo, T + 1, len(res), el, el / (T - lo + 1), {k_: v_ for k_, v_ in stat.items() if v_}))
    X.log("RESULT %s types %d..%d:" % (case, lo, hi))
    for k_, v_ in sorted(stat.items()):
        if v_:
            X.log("   %8d  %s" % (v_, k_))
    od = os.path.join(X.PARTS, "%s_rel%s" % (case, ("_" + tag) if tag else ""))
    os.makedirs(od, exist_ok=True)
    X.jdump(dict(case=case, lo=lo, hi=hi, stat=dict(stat), res=res), os.path.join(od, "%d_%d.json.gz" % (lo, hi)))
    X.log("wrote", os.path.join(od, "%d_%d.json.gz" % (lo, hi)))


def runs_all(s):
    return [(c, p0, ln) for (c, p0, ln) in X.runs(s)]


def lsq_mod(rows, n):
    """rows: [a_1..a_n | b] mod P (more rows than n); a solution if the system is consistent and of rank n, else None"""
    M = [[x % P for x in r] for r in rows]
    piv = []
    r = 0
    for c in range(n):
        pr = next((i for i in range(r, len(M)) if M[i][c]), None)
        if pr is None:
            return None
        M[r], M[pr] = M[pr], M[r]
        iv = pow(M[r][c], P - 2, P)
        M[r] = [(x * iv) % P for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c]:
                f = M[i][c]
                M[i] = [(x - f * y) % P for x, y in zip(M[i], M[r])]
        piv.append(c)
        r += 1
    if any(M[i][n] for i in range(r, len(M))):
        return None
    return [M[i][n] for i in range(n)]


if __name__ == "__main__":
    main()
