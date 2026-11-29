"""
R14 -- referee check of 15 section 2: "N does not exist at D_5 omega_5 step 0" (piece of the sources with <= K up).

    sage -python R14_d5w5.py main [K]          # D_5 omega_5 step 0: closure, degree, Xin5 (exact), monotone (exact), rigid coords
    sage -python R14_d5w5.py extra [K]         # enlargement x r_5 and max_dots 8 (Xin5)
    sage -python R14_d5w5.py h0                # H_0 span at the empty vertex in the degree of G
    sage -python R14_d5w5.py control FILE [K]  # positive control: a stored N of 15 restricted to the piece

Independent of 15_lib: own enumeration (klrw degrees), own predicates, own assembly, exact elimination over ZZ.
"""
import os
import sys
import json
import time
import importlib
from collections import Counter
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R = importlib.import_module("R14_d5w5_lib")
L = R.L
log = R.log

LAMBDA_CLOSED = "r_2^2*r_3^4*r_4^2*r_5^2*u_4*t_3_4^2*t_4_3*t_2_3*t_3_2^2*t_5_3^3*t_2_1"     # 14_norm, D 5 5 step 0
MU_CLOSED = "-r_2^2*r_3^4*r_4^2*u_4*u_5*t_3_4^2*t_4_3*t_2_3*t_3_2^2*t_2_1"
LOG15_EXP = (0, 2, 4, 2, 2, 0, 0, 1, 1, 0, 2, 2, 0, 0, 1, 1, 3, 0)   # 15_logs/first_D5_w5_s0.log, (i) monomial of 12's generator


def d5w5():
    P = L.Poset.minuscule("D", 5, 5)
    ctx = L.Ctx(P)
    J, p = P.adjacent_steps()[0]
    step = L.StepData(ctx, J, p)
    assert step.chains == {"src": (["p1"], ["p10", "p9", "p8", "p7", "p6", "p5", "p4", "p3", "p2"]),
                           "tgt": ([], ["p10", "p9", "p8", "p7", "p6", "p5", "p4", "p3", "p2", "p1"])}, step.chains
    return P, ctx, step


def degree_check(P, ctx, step):
    D = ctx.D
    lam = D(LAMBDA_CLOSED)
    dg = R.Deg(ctx)
    exps = dict(zip(D.variable_names(), list(lam.exponents()[0])))
    vec = tuple(exps[n] for n in dg.pn)
    log("   closed-formula lambda exponents over %s: %s; 15's log (12's generator): %s -> %s" % (dg.pn, vec, LOG15_EXP, "EQUAL" if vec == LOG15_EXP else "DIFFER"))
    # 09 Prop. 2.2: lambda e_X = +- mu e_Y, e_X, e_Y from the poset (own computation)
    p = step.p
    c = P.colour[p]
    J, K = step.J, step.Kp
    adj = lambda a, b: frozenset((a, b)) in P.E
    eX = D("r_%d" % c) ** (2 * sum(1 for z in J if P.colour[z] == c))
    for z in J:
        if adj(P.colour[z], c):
            eX *= D("t_%d_%d" % (c, P.colour[z]))
    if c == P.kL:
        eX *= D("u_%d" % c)
    eY = D("r_%d" % c) ** (2 * sum(1 for z in K if P.colour[z] == c))
    for z in K:
        if adj(P.colour[z], c):
            eY *= D("t_%d_%d" % (c, P.colour[z]))
    if c == P.kR:
        eY *= D("u_%d" % c)
    mu = D(MU_CLOSED)
    log("   e_X = %s, e_Y = %s; lambda e_X = %s mu e_Y" % (eX, eY, "+" if lam * eX == mu * eY else ("-" if lam * eX == -mu * eY else "NEITHER")))
    b = L.braid(step.S, frozenset(), step.T, frozenset())
    off = dg.of(ctx.KLRW.term(b, lam))
    return off, lam


def piece(env, K):
    return sorted([U for U in env.vertices() if len(U) <= K], key=lambda U: (len(U), sorted(U)))


def closure(step, src):
    s = set(src)
    nterms = 0
    for U in src:
        for w in step.S.d(U):
            nterms += 1
            if w not in s:
                return False, nterms
    return True, nterms


def run_space(ctx, step, src, off, mono=True, xin5=True, max_dots=4, k0val=1, want_rigid=False, tag=""):
    sp = R.Space(ctx, step.S, step.T, src, off, mono=mono, xin5=xin5, max_dots=max_dots)
    k0s = sp.find(frozenset(), frozenset())
    assert len(k0s) == 1, k0s
    k0 = k0s[0]
    rowid, cols = R.assemble(sp)
    res = R.exact_solve(len(sp.coords), cols, {k0: k0val})
    out = dict(tag=tag, coords=len(sp.coords), rows=len(rowid), stats=dict(sp.stats), consistent=res["consistent"],
               vertex_degree_checks=sp.DS.checked + sp.DT.checked)
    if not res["consistent"]:
        comb, bv = res["cert"]
        ok, msg = R.verify_cert(cols, {k0: k0val}, comb)
        out["certificate_rows"] = len(comb)
        out["certificate_verified"] = ok
        log("   certificate re-verified on the original columns: %s (%s), %d rows" % (ok, msg, len(comb)))
        # which sources does the certificate involve
        inv = {v: k for k, v in rowid.items()}
        srcs = Counter(len(inv[r][0]) for r in comb)
        out["certificate_sources_by_size"] = dict(srcs)
        out["certificate_sources"] = sorted(set(L.fmt_st(step.S, inv[r][0]) for r in comb))[:20]
        log("   certificate rows by |source|: %s" % dict(srcs))
        for s in out["certificate_sources"]:
            log("      source %s" % s)
        return out, sp, res, cols, k0
    out["rank"], out["kernel_dim"] = res["rank"], res["kernel_dim"]
    if want_rigid:
        part, kern, free = R.particular_and_kernel(len(sp.coords), {k0: k0val}, res)
        # verify particular solution exactly on all columns
        tot = {}
        for k, col in enumerate(sp.coords):
            pass
        acc = Counter()
        for k in range(len(sp.coords)):
            xv = part.get(k, 0)
            if xv:
                for r, v in cols[k].items():
                    acc[r] += xv * v
        out["particular_verified"] = all(v == 0 for v in acc.values())
        for kv in kern[:3]:
            acc = Counter()
            for k, xv in kv.items():
                if xv:
                    for r, v in cols[k].items():
                        acc[r] += xv * v
            assert all(v == 0 for v in acc.values()), "kernel vector fails"
        viol = [k for k, c in enumerate(sp.coords) if not sp.nf.xin5_ok(c[0], c[1], dict(c[2]))]
        rigid = [k for k in viol if part.get(k, 0) and all(kv.get(k, 0) == 0 for kv in kern)]
        nonzero_somewhere = [k for k in viol if part.get(k, 0) or any(kv.get(k, 0) for kv in kern)]
        out["xin5_violating_coords"] = len(viol)
        out["xin5_violating_not_identically_zero"] = len(nonzero_somewhere)
        out["rigid"] = []
        for k in rigid:
            U, U2, sig, dots, e, b = sp.coords[k]
            out["rigid"].append(dict(moves=L.describe(step.S, U, step.T, U2, dict(sig)), source=L.fmt_st(step.S, U), dots=dots,
                                     value=str(part[k])))
        log("   monotone: Xin5-violating coordinates %d, not identically zero %d, RIGID %d:" % (len(viol), len(nonzero_somewhere), len(rigid)))
        for r in out["rigid"]:
            log("      %s | source %s | dots %s | value %s" % (r["moves"], r["source"], r["dots"], r["value"]))
        # a sanity check: can the Xin5 violations be removed by the kernel? (rigid => no)
    return out, sp, res, cols, k0


def main_mode(K):
    P, ctx, step = d5w5()
    log("== D_5 omega_5 step 0: p = %s, J = %s, chains %s" % (step.p, sorted(step.J), step.chains))
    off, lam = degree_check(P, ctx, step)
    src = piece(step.S, K)
    ok, nt = closure(step, src)
    log("   piece: %d sources with <= %d up; closed under d_S: %s (%d d-components checked)" % (len(src), K, ok, nt))
    log("-- (a) strand-monotone + Xin5, max 4 dots")
    a, *_ = run_space(ctx, step, src, off, tag="xin5")
    log("   RESULT xin5: %s" % a)
    log("-- (b) strand-monotone only, max 4 dots")
    b, *_ = run_space(ctx, step, src, off, xin5=False, want_rigid=True, tag="mono")
    log("   RESULT mono: %s" % {k: v for k, v in b.items() if k != "rigid"})


def extra_mode(K):
    P, ctx, step = d5w5()
    off, lam = degree_check(P, ctx, step)
    src = piece(step.S, K)
    log("-- (c1) Xin5, max 8 dots")
    a, *_ = run_space(ctx, step, src, off, max_dots=8, tag="xin5_8dots")
    log("   RESULT: %s" % a)
    dg = R.Deg(ctx)
    for m in ("r_5", "u_5", "r_3*r_5*t_5_3*t_3_5*u_5"):
        off2 = R.vadd(off, dg.of(ctx.KLRW.term(L.braid(step.S, frozenset(), step.T, frozenset()), ctx.D(m))))
        off2 = R.vsub(off2, dg.of(ctx.KLRW.term(L.braid(step.S, frozenset(), step.T, frozenset()), ctx.D(1))))
        log("-- (c2) Xin5, normalisation enlarged by %s" % m)
        a, *_ = run_space(ctx, step, src, off2, max_dots=6, tag="xin5_x_%s" % m)
        log("   RESULT: %s" % a)


def h0_mode():
    """span of h(empty -> w') d_T(w' -> empty), |w'| = 1, h homogeneous of degree DT(w') - DS(empty) + off; any
    bijection, any number of dots, polynomial parameters; is the (i) term (or G(empty->empty)) in it?"""
    P, ctx, step = d5w5()
    off, lam = degree_check(P, ctx, step)
    S, T = step.S, step.T
    tg = [frozenset([q]) for q in T.slots]
    sp = R.Space(ctx, S, T, [frozenset()], off, hshift=1, mono=False, xin5=False, max_dots=40, targets=tg)
    log("   homotopy coordinates h(empty -> w'), |w'| = 1, of the degree: %d %s" % (len(sp.coords), dict(sp.stats)))
    gens = []
    for k in range(len(sp.coords)):
        U2 = sp.coords[k][1]
        dx = T.d(U2).get(frozenset())
        if dx is not None:
            gens.append(R.expand(sp.element(k) * dx))
    b = L.braid(S, frozenset(), T, frozenset())
    target = R.expand(ctx.KLRW.term(b, lam))
    log("   span generators: %d (non-zero: %d); the (i) term at the empty vertex: %s" % (len(gens), sum(1 for g in gens if g), target))
    if not any(gens):
        log("   RESULT h0: the span is EMPTY -> G(empty -> empty) (in particular the (i) coefficient) is an invariant of the homotopy class")
        return
    from sage.all import matrix, vector, QQ
    keys = sorted(set(k for g in gens for k in g) | set(target), key=str)
    ix = {k: i for i, k in enumerate(keys)}
    A = matrix(QQ, len(keys), len(gens), {(ix[k], j): v for j, g in enumerate(gens) for k, v in g.items()}, sparse=True)
    bb = vector(QQ, [target.get(k, 0) for k in keys])
    try:
        A.solve_right(bb)
        log("   RESULT h0: the (i) term IS in the span (rank %d)" % A.rank())
    except ValueError:
        log("   RESULT h0: span of rank %d does NOT contain the (i) term" % A.rank())


def control_mode(path, K):
    LD = importlib.import_module("15_load")
    rec = LD.load_first(path)
    step, Gst, ctx = rec["step"], rec["G"], rec["ctx"]
    S, T = step.S, step.T
    U0 = frozenset()
    x = Gst[U0][U0]
    terms = list(x)
    assert len(terms) == 1
    bb, cf = terms[0]
    dg = R.Deg(ctx)
    off = dg.of(ctx.KLRW.term(bb, cf))
    ((e, c0),) = list(cf.iterator_exp_coeff())
    log("== control %s: p = %s, J = %s; (i) at empty: coefficient %s" % (path, step.p, sorted(step.J), c0))
    src = piece(S, K)
    ok, nt = closure(step, src)
    log("   piece: %d sources (<= %d up), closed: %s" % (len(src), K, ok))
    out, sp, res, cols, k0 = run_space(ctx, step, src, off, k0val=int(c0), tag="control")
    log("   RESULT control: %s" % out)
    if not res["consistent"]:
        return
    part, kern, free = R.particular_and_kernel(len(sp.coords), {k0: int(c0)}, res)
    mine = {}
    for k, v in part.items():
        if v:
            U, U2 = sp.coords[k][0], sp.coords[k][1]
            for key, c in R.expand(sp.element(k, 1)).items():
                mine[(U, U2) + key] = mine.get((U, U2) + key, 0) + Fraction(c) * v
    mine = {k: v for k, v in mine.items() if v}
    stored = {}
    for U in src:
        for U2, y in Gst.get(U, {}).items():
            for key, c in R.expand(y).items():
                stored[(U, U2) + key] = Fraction(c)
    same = sum(1 for k in mine if stored.get(k) == mine[k])
    log("   own solution vs stored N on the piece: own %d terms, stored %d, equal %d, kernel %d -> %s" % (
        len(mine), len(stored), same, res["kernel_dim"], "REPRODUCED" if mine == stored else "DIFFERENT"))


def detail_mode(K):
    """print the certificate: its rows (component, basis braid, monomial), the columns met, the weights"""
    P, ctx, step = d5w5()
    off, lam = degree_check(P, ctx, step)
    src = piece(step.S, K)
    out, sp, res, cols, k0 = run_space(ctx, step, src, off, tag="xin5")
    comb, bv = res["cert"]
    rowid, _ = None, None
    # rebuild row keys
    rowid, cols2 = R.assemble(sp)
    assert cols2 == cols
    inv = {v: k for k, v in rowid.items()}
    names = list(ctx.D.variable_names())
    for r, y in comb.items():
        Up, w, word, e = inv[r]
        mono = "*".join("%s^%d" % (n, x) if x > 1 else n for n, x in zip(names, e) if x)
        log("   ROW weight %s: component %s -> %s, basis braid %s, monomial %s" % (
            y, L.fmt_st(step.S, Up), L.fmt_st(step.T, w), word, mono))
        for k in range(len(sp.coords)):
            v = cols[k].get(r)
            if v:
                U, U2, sig, dots, ee, b = sp.coords[k]
                log("      column %s%s: coefficient %d | %s | source %s | dots %s | params %s" % (
                    k, " (FIXED (i)=1)" if k == k0 else "", v, L.describe(step.S, U, step.T, U2, dict(sig)) or "(i)",
                    L.fmt_st(step.S, U), dots, ee))
    # which monotone coordinates would enter these rows (the excluded Xin5 violators)
    spm = R.Space(ctx, step.S, step.T, src, off, xin5=False)
    rowm, colsm = R.assemble(spm)
    keys = set(inv[r] for r in comb)
    for k in range(len(spm.coords)):
        U, U2, sig, dots, ee, b = spm.coords[k]
        if spm.nf.xin5_ok(U, U2, dict(sig)):
            continue
        hits = [(rk, colsm[k][rowm[rk]]) for rk in keys if rk in rowm and colsm[k].get(rowm[rk])]
        if hits:
            log("   Xin5-excluded coordinate meeting the certificate rows: %s | source %s | dots %s | %s" % (
                L.describe(step.S, U, step.T, U2, dict(sig)), L.fmt_st(step.S, U), dots, [(str(h[0][2]), h[1]) for h in hits]))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "detail":
        detail_mode(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    if mode == "main":
        main_mode(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    elif mode == "extra":
        extra_mode(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    elif mode == "h0":
        h0_mode()
    elif mode == "control":
        control_mode(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2)
