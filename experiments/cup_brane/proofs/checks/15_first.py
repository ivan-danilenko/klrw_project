"""
15 -- the TRUE adjacent gluing component of one step in the normal form N (strand-monotone + Xin5),
computed by the degree-principle builder of 15_lib and verified exactly by direct composition; the
correction C = N - G_12 against 12's sigma-generator, annotated term by term; JSON output.

    python3 15_first.py A 4 2 --data 9 8            # data component S_9 -> S_8 of 10 (data chains)
    python3 15_first.py A 5 2 --step 0              # step index in Poset.adjacent_steps(), 12 chains
    options: --chains default|scale (12_scale.choose_chains, default) | --piece TOPS (sources = down-closure)
             --tag NAME (output name), --nosolve (count only), --negctrl

Output: checks/15_data/first_<tag>.json (see 15_gluing_data.md section 1 for the format).
"""
import os
import sys
import json
import time
import random
import importlib
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
F = importlib.import_module("15_lib")
L = F.L
SG = importlib.import_module("12_sigma")
SC = importlib.import_module("12_scale")
U12 = importlib.import_module("12_unique")
log = L.log
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "15_data")


def gen_offset(gr, step, G0):
    """degree offset of G0 (from its (i) term at the empty vertex) and that term's coefficient"""
    U0 = frozenset()
    x = G0(U0)[U0]
    ((b, cf),) = list(x)
    el = step.ctx.KLRW.term(b, cf)
    off = gr.vec(el.degree(check_if_homogeneous=True))   # deg_S(empty) = deg_T(empty) = 0
    ((e, c),) = list(cf.iterator_exp_coeff())
    return off, c, e


def setup_step(args, opts):
    t, rank, node = args[0], int(args[1]), int(args[2])
    if "--data" in opts:
        DA = importlib.import_module("12_data")
        k, j = int(opts[opts.index("--data") + 1]), int(opts[opts.index("--data") + 2])
        case = opts[opts.index("--case") + 1] if "--case" in opts else "%s%d_w%d" % (t, rank, node)
        for ci, ctx, k2, j2, p, step, M, n in DA.load_case(case):
            if (k2, j2) == (k, j):
                return ctx, step, dict(data=(case, k, j), stored=M), "data S_%d->S_%d" % (k, j)
        raise SystemExit("no such data component")
    P = L.Poset.minuscule(t, rank, node)
    ctx = L.Ctx(P)
    i = int(opts[opts.index("--step") + 1])
    J, p = P.adjacent_steps()[i]
    how = opts[opts.index("--chains") + 1] if "--chains" in opts else "scale"
    if how == "default":
        step = L.StepData(ctx, J, p)
        h = "default"
    else:
        step, h = SC.choose_chains(ctx, J, p, random.Random(0))
    return ctx, step, dict(step_index=i), h


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opts = sys.argv[1:]
    t0 = time.time()
    ctx, step, info, how = setup_step(args, opts)
    P, S, T, p = step.P, step.S, step.T, step.p
    tag = opts[opts.index("--tag") + 1] if "--tag" in opts else "%s%s_w%s_%s" % (args[0], args[1], args[2], how.split()[0].replace(">", "").replace(" ", ""))
    log("== %s %s: p = %s, J = %s; chains %s (%s)" % (tag, how, p, sorted(step.J, key=lambda q: int(q[1:])), step.chains, how))
    cfg = SC.config(step)
    log("   interlacings: L %s R %s" % (cfg["L"], cfg["R"]))
    gr = F.Grad(ctx)
    sg = SG.SigmaGen(step)
    G0 = sg.G
    off, c0, e0 = gen_offset(gr, step, G0)
    log("   generator: (i) at empty vertex coefficient %s, monomial %s" % (c0, e0))
    sources = None
    if "--piece" in opts:
        tops = []
        for spec in opts[opts.index("--piece") + 1].split(";"):
            tops.append(frozenset(spec.split(",")) if spec else frozenset())
        sources = sorted(F.down_closure(S, tops), key=lambda U: (len(U), sorted(U)))
        log("   piece: down-closure of %d tops = %d sources" % (len(tops), len(sources)))
    if "--maxup" in opts:
        K = int(opts[opts.index("--maxup") + 1])
        sources = sorted([U for U in S.vertices() if len(U) <= K], key=lambda U: (len(U), sorted(U)))
        log("   piece: all %d sources with at most %d elements up (closed under d)" % (len(sources), K))
    md = int(opts[opts.index("--maxdots") + 1]) if "--maxdots" in opts else 4
    if "--extra" in opts:                      # enlarge the normalisation by a monomial
        mm = ctx.D(opts[opts.index("--extra") + 1])
        off = F.vadd(off, gr.vec(ctx.D.element_degree(mm, gr.G)))
        info["extra_normalisation"] = str(mm)
    lk = tuple(opts[opts.index("--linker") + 1].split(",")) if "--linker" in opts else ("in", "src")
    info["linker"] = list(lk)
    pb = F.Problem(ctx, S, T, {p}, 0, off, sources, max_dots=md, xin5="--noxin" not in opts, linker=lk)
    info["max_dots"] = md
    info["excluded_too_many_dots"] = pb.stats.get("too_many_dots", 0)
    # sanity: degrees of a sample of coordinates against klrw
    rng = random.Random(1)
    for k in rng.sample(range(len(pb.coords)), min(30, len(pb.coords))):
        U, U2 = pb.coords[k][0], pb.coords[k][1]
        el = pb.element(k)
        assert gr.vec(el.degree(check_if_homogeneous=True)) == F.vadd(F.vsub(pb.degT(U2), pb.degS(U)), off), pb.coords[k]
    log("   degree sanity check on 30 coordinates: ok")
    k0 = pb.index_of(frozenset(), frozenset())
    assert k0 is not None, "the (i) coordinate at the empty vertex is not in M_N"
    # does M_N contain the generator?
    G0c = F.map_coords(G0, pb.sources)
    if "--nosolve" in opts:
        return
    if sources is not None:
        info["piece"] = "sources: %d (%s)" % (len(sources), "maxup %s" % opts[opts.index("--maxup") + 1] if "--maxup" in opts else "down-closure")
    pb.assemble()
    x, ker = F.solve_mod_p(len(pb.coords), pb.cols, fixed={k0: int(c0) % F.PRIME})
    res = dict(tag=tag, case=[args[0], int(args[1]), int(args[2])], how=how, p=p, J=sorted(step.J, key=lambda q: int(q[1:])), chains=step.chains,
               nsources=len(pb.sources), coords=len(pb.coords), rows=len(pb.rowid), kernel=ker)
    res.update(info if "stored" not in info else {"data": info["data"]})
    if x is None:
        log("   NO solution in M_N with (i) fixed")
        res["solution"] = None
        save(tag, res, None)
        return
    xq = [F.lift(v) for v in x]
    N = F.to_map(pb, xq)
    Gn = lambda U: N.get(U, {})
    n, fails = L.check_all(step, Gn, pb.sources)
    log("   EXACT check d G + G d = 0 over QQ: %d/%d sources pass" % (n - len(fails), n))
    res["exact_pass"] = "%d/%d" % (n - len(fails), n)
    nterms = sum(len(list(v)) for row in N.values() for v in row.values())
    res["terms"] = sum(1 for _ in F.map_coords(Gn, pb.sources))
    log("   N: %d terms, coefficients %s" % (res["terms"], dict(Counter(str(v) for v in F.map_coords(Gn, pb.sources).values()))))
    # save the N-representative at once (the analyses below can be slow at 1024 vertices)
    save(tag, dict(res, stage="N computed; analyses pending"), dict(N_terms=F.map_records(ctx, S, T, Gn, pb.sources, {p})))
    if pb.sources and len(pb.sources) == 2 ** len(S.slots) and ("--h0" in opts or len(pb.sources) <= 256):
        h0 = U12.h0_test(step, Gn)
        res["h0_nontrivial"] = h0
        log("   H_0 non-triviality test: %s" % h0)
    # negative control: perturb one coefficient
    if "--negctrl" in opts or True:
        ks = [k for k, v in enumerate(xq) if v and k != k0]
        kk = random.Random(2).choice(ks)
        xq2 = list(xq)
        xq2[kk] = 2 * xq2[kk]
        N2 = F.to_map(pb, xq2)
        U = pb.coords[kk][0]
        tops = [U] + [Up for (Up, a) in pb.dS_in.get(U, ())]
        _, f2 = L.check_all(step, lambda V: N2.get(V, {}), tops)
        res["negctrl_double_one_coeff"] = "detected" if f2 else "NOT detected"
        log("   negative control (double one coefficient): %s" % res["negctrl_double_one_coeff"])
    # comparison with the generator
    if "--nogen" in opts:
        res["seconds"] = round(time.time() - t0, 1)
        res["stage"] = "complete (no generator comparison)"
        save(tag, res, dict(N_terms=F.map_records(ctx, S, T, Gn, pb.sources, {p})))
        return
    A = F.map_coords(Gn, pb.sources)
    B = G0c
    common = set(A) & set(B)
    same = sum(1 for kq in common if A[kq] == B[kq])
    res["vs_generator"] = dict(N=len(A), gen=len(B), common=len(common), equal=same,
                               only_N=len(set(A) - set(B)), only_gen=len(set(B) - set(A)))
    log("   vs 12 generator: %s" % res["vs_generator"])
    n0, f0 = L.check_all(step, G0, pb.sources)
    res["generator_pass"] = "%d/%d" % (n0 - len(f0), n0)
    log("   12 generator passes at %s sources" % res["generator_pass"])
    # vs stored data
    if "stored" in info:
        M = info["stored"]
        CP = importlib.import_module("12_compare")
        r2, oA, oB = CP.compare(step, Gn, lambda U: M.get(U, {}), tree=False)
        res["vs_stored_N"] = {a: str(b) for a, b in r2.items()}
        log("   vs stored N of 10: %s" % r2)
    # correction terms
    corr = []
    for kq in sorted(set(A) | set(B), key=lambda z: (len(z[0]), sorted(z[0]), sorted(z[1]))):
        a, b = A.get(kq, 0), B.get(kq, 0)
        if a == b:
            continue
        U, U2, w, e = kq
        br = ctx.Braid._element_constructor_(T.state(U2), w)
        rec = F.term_record(ctx, S, T, U, U2, br, e, a - b, {p}, extra=dict(N_coeff=str(a), gen_coeff=str(b)))
        corr.append(rec)
    res["n_corrections"] = len(corr)
    pat = Counter(r["moves"] + (" [dots %s]" % ",".join(sorted(r["dots_on"])) if r["dots_on"] else "") for r in corr)
    log("   correction C = N - G_12: %d coordinates; move patterns (top 25):" % len(corr))
    for m, c in pat.most_common(25):
        log("      %3d  %s" % (c, m))
    terms = F.map_records(ctx, S, T, Gn, pb.sources, {p})
    res["seconds"] = round(time.time() - t0, 1)
    res["stage"] = "complete"
    save(tag, res, dict(N_terms=terms, corrections=corr))


def save(tag, res, extra):
    rec = dict(res)
    rec["format"] = "15_first v1 (see proofs/15_gluing_data.md section 1)"
    if extra:
        rec.update(extra)
    path = os.path.join(OUT, "first_%s.json" % tag)
    with open(path, "w") as f:
        json.dump(rec, f, default=lambda o: sorted(o) if isinstance(o, (set, frozenset)) else str(o))
    log("   saved %s" % path)


if __name__ == "__main__":
    main()
