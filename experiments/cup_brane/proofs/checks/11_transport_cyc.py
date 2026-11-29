"""
Transport principle after a cyclic step (11 §4.7): the prefix differential d' (an 08 file, e.g. N_T of the
cyclic prefix) has terms beyond the tree formula.  h = transport of the tree terms (11_transport.py) +
sum_T lambda_T * (transport of the extra term T), lambda_T unknown scalars, and the new components
eps (r-degree >= 3, dots) of the differential unknown; the linear system is solved on every component
touched.  The transport of a term T: e_V -> e_K of d' with mover j (the strand going from the right to the
left), c(j) = c(m), at I = V - j + m:  bijection sigma_T o (j m), element
    Z_j * (dots of T, by label; the mover's dots on label j [A] or on label m [B]) * LS_j * W_j * beta,
times (-r_c) * (parameter monomial of T).

SIGN (note added after the referee report R08_11, point 9; docstring only, the code is unchanged): this is
the PLAIN sign (-r_c) * (parameter monomial of T).  It contains neither the sign of T's coefficient nor the
sign delta = eps(I, tau o (j m)) * kappa_V(tau) * (-1)^{n_root} of 13 Def. 2.5' (tau the bijection of T,
kappa_V its Koszul sign, n_root the number of root children).  With delta and T's coefficient, the transport
of a TREE term is exactly its term of 11 Def. 4.5 (11, Remark after Lemma 4.5'); without delta the two differ
where delta = -1 (13: 221322123, 122132213).  The corrected version is 13's T (13_Tcheck.py, T_SIGN=delta).
Here the sign is harmless: every transported term enters with a free coefficient lambda_T, so ranks and
solvability do not depend on it, and for 12211221 delta = +1 on all 10 non-tree terms of N_T(1221122)
(R08_11 section C), so the signed lambda_T reported in 11 section 4.7(b) are unchanged.

    sage -python 11_transport_cyc.py WORDFILE PREFIXFILE
"""
import sys, os, json, time, importlib, itertools
from collections import defaultdict
import numpy as np, scipy.sparse as sp
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L6 = importlib.import_module("06_lib")
TR = importlib.import_module("11_transport")
LOC = importlib.import_module("11_local")
RP = importlib.import_module("11_repair")
from cupbrane import solve_integer, rank_mod_p  # noqa: E402


def extra_terms(S, Sp, prefix_path):
    """terms of the prefix file that are not tree terms of the prefix: list of (I', K', sigma, mono, coeff)."""
    data = json.load(open(prefix_path))
    tree = {}
    for I in L6.subsets(Sp.m):
        for J, sigma, mono, sign in Sp.stack.terms_from(I):
            tree[(I, J, tuple(sigma))] = (dict(mono), sign)
    out = []
    for src, tgt, sg, mono, c in data["terms"]:
        I, J = frozenset(src), frozenset(tgt)
        key = (I, J, tuple(sg))
        if key in tree and tree[key][0] == {k: v for k, v in mono.items() if not k.startswith("x_")} \
                and not any(k.startswith("x_") for k in mono) and tree[key][1] == c:
            continue
        out.append((I, J, tuple(sg), mono, c))
    return out


def transported(S, Ip, Kp, sigma, mono, variant):
    """the transport of one basis term of d' (prefix slots) to the cube of w; None if not applicable.
    Plain sign (-r_c) * (parameter monomial): NOT the sign of 11 Def. 4.5 where 13's delta = -1 (see the
    module docstring; 13 Def. 2.5', T_SIGN=delta, is the corrected version)."""
    m = S.m
    c = S.col(m)
    movers = [s for s in Ip if sigma[s - 1] not in Kp]
    assert len(movers) == 1, (Ip, Kp, sigma)
    j = movers[0]
    if S.col(j) != c:
        return None
    I = (Ip - {j}) | {m}
    sig = list(sigma) + [m]
    sig_h = list(sig)
    sig_h[m - 1] = sig[j - 1]        # m -> sigma_T(j)
    sig_h[j - 1] = m                 # j -> m
    J = frozenset(sig_h[x - 1] for x in I)
    lab = S.labels(I)
    # dots of T: klrw names x_c_k at std(V) (V = Ip in the prefix cube, the extra slot m on the left)
    labV = [s for s in range(m - 1, 0, -1) if s not in Ip] + ["W"] + sorted(Ip)
    poly = S.D.one()
    par = S.D.one()
    for nm, p in mono.items():
        if nm.startswith("x_"):
            cc, kk = int(nm.split("_")[1]), int(nm.split("_")[2])
            strands = [s for s in labV if s != "W" and S.col(s) == cc]
            lbl = strands[kk - 1]
            if lbl == j and variant == "B":
                lbl = m
            poly *= (S.dotvar(lab, list(lab).index(lbl) + 1)) ** p
        else:
            par *= S.D(nm) ** p
    same = [a for a in range(1, m) if S.col(a) == c]
    p0 = lab.index(j) + 1
    n = sum(1 for y in range(j + 1, m) if y not in I)
    LS, lab1 = S.word_el(lab, tuple(range(p0 - 1, p0 - 1 - n, -1)))
    Lam = [y for y in same if y not in I and j < y < m]
    Zj = S.eI(I)
    for s in same:
        if s != j and s not in Lam:
            Zj = Zj * (S.dot_of(lab, s) - S.dot_of(lab, m))
    Wj = S.e(lab1)
    for y in Lam:
        Wj = Wj * (S.dot_of(lab1, y) - S.dot_of(lab1, m))
    tgt = L6.relabelled_state(S, J, tuple(sig_h))
    beta, lab2 = S.word_el(lab1, L6.reduced_word(lab1, tgt))
    el = (S.D(-1) * S.r(c) * par * poly) * (Zj * LS * Wj * beta)
    return I, J, el


def main(path, prefix):
    t0 = time.time()
    data = json.load(open(path))
    ct, red, word = data["cartan_type"], data["red"], tuple(data["word"])
    rmin = int([a[5:] for a in sys.argv[3:] if a.startswith("rmin=")][0]) if any(a.startswith("rmin=") for a in sys.argv[3:]) else 3
    R = RP.Repair(ct, red, word, plus=True, rmin=rmin, prefix=prefix)
    S, m = R.S, R.m
    Sp = L6.Setup(ct, red, word[:-1])
    ex = extra_terms(S, Sp, prefix)
    print("prefix extra terms:", len(ex), flush=True)
    # base h = transport of the tree terms
    R._h = {}
    def h(I, _c={}):
        if I not in _c:
            _c[I] = TR.transport_row(S, I)
        return _c[I]
    R.h = h
    cols = []
    for (Ip, Kp, sg, mono, c) in ex:
        for variant in ("A", "B"):
            res = transported(S, Ip, Kp, sg, mono, variant)
            if res is None:
                continue
            I, J, el = res
            cols.append(("h", I, J, S.D(int(c)) * el, (L6.fmt_set(Ip), L6.fmt_set(Kp), L6.cycles_str(sg), variant)))
    # optional complete-ansatz columns on given components  ("extra=I>J;I>J")
    for item in [a[6:] for a in sys.argv[3:] if a.startswith("extra=")]:
        for pr in item.split(";"):
            a_, b_ = pr.split(">")
            I = frozenset(int(x) for x in a_.split(",") if x); J = frozenset(int(x) for x in b_.split(",") if x)
            for el in R.cands(I, J, {S.col(m): R.Nm}, rmin=1):
                cols.append(("h", I, J, el, ("ansatz", L6.fmt_set(I), L6.fmt_set(J))))
    nh = len(cols)
    print("transport candidates:", nh, flush=True)
    # touched rows
    touched = set()
    for kind, I, J, el, info in cols:
        for Ipp in R.sources_above(I):
            touched.add((Ipp, J))
        for K in R.d(J):
            touched.add((I, K))
    # also every component with a non-divisible E0 (to see whether the transport fixes them)
    datap = json.load(open(path))
    srcs = sorted({frozenset(t[0]) for t in datap["terms"] if m in t[0]}, key=sorted)
    for I in srcs:
        z = LOC.poly_of_diag(S, h(I)[I])
        for K in set(K for K in L6.subsets(m) if m not in K and len(K) == len(I) - 1):
            E = R.E0(I, K)
            if not E.is_zero() and LOC.divide_el(S, E, z) is None:
                touched.add((I, K))
    print("touched components:", len(touched), "[%.0fs]" % (time.time() - t0), flush=True)
    for I, K in sorted(touched, key=lambda p: (sorted(p[0]), sorted(p[1]))):
        for el in R.cands(I, K, {}, rmin=3):
            cols.append(("e", I, K, el, None))
    ridx = {}
    ent = defaultdict(int)
    def add(col, I, K, el, sgn):
        for cc, v in L6.coords(el).items():
            r = ridx.setdefault((I, K, cc), len(ridx))
            ent[r, col] += sgn * int(v)
    zc = {}
    for col, (kind, I, J, el, info) in enumerate(cols):
        if kind == "h":
            for Ipp in R.sources_above(I):
                add(col, Ipp, J, R.d(Ipp)[I] * el, +1)
            for K, b in R.d(J).items():
                add(col, I, K, el * b, -1)
        else:
            if I not in zc:
                zc[I] = h(I)[I]
            add(col, I, J, zc[I] * el, -1)
    rhs = defaultdict(int)
    for I, K in touched:
        for cc, v in L6.coords(R.E0(I, K)).items():
            r = ridx.setdefault((I, K, cc), len(ridx))
            rhs[r] -= int(v)
    keys = list(ent)
    A = sp.csr_matrix(([ent[k] for k in keys], ([k[0] for k in keys], [k[1] for k in keys])), shape=(len(ridx), len(cols)), dtype=np.int64)
    b = sp.csc_matrix(([rhs[r] for r in rhs], (list(rhs), [0] * len(rhs))), shape=(len(ridx), 1), dtype=np.int64)
    rk, rka = rank_mod_p(A), rank_mod_p(sp.hstack([A, b]).tocsr())
    print("system {} x {} ({} transport columns): rank {}, augmented {}: {}  [{:.0f}s]".format(
        A.shape[0], A.shape[1], nh, rk, rka, "SOLVABLE" if rk == rka else "not solvable", time.time() - t0), flush=True)
    if rk == rka:
        x = solve_integer(A, b, weights=[1.0] * nh + [0.01] * (len(cols) - nh))
        for k in range(nh):
            if x[k]:
                print("   lambda = {:+d}  for the transport of {}".format(int(x[k]), cols[k][4]))
        # verify on all sources
        dh = defaultdict(lambda: S.KLRW.zero())
        for k in range(nh):
            if x[k]:
                kind, I, J, el, info = cols[k]
                dh[(I, J)] += S.D(int(x[k])) * el
        R.dh = dict(dh)
        R.verify_piece(path)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
