"""
20 -- Task C(1), C(3) on the first-order records of 15 (15_data/first_*.json) and on steps without a record
(D_5 omega_5 step 0): G(empty -> empty) as a formula, Hom(Delta_J', Delta_J) in its degree, module-map test.

    sage -python 20_first.py 15_data/first_A4_w2_s0.json ...         # records
    sage -python 20_first.py --step D 5 5 0                           # a step from 15_first.setup_step (12's chains)
Options: --modes formal,one ; --enlarge N  (also the degrees deg(G(0->0)) - deg(v) for each parameter v and
deg(G(0->0)) * (parameter) up to N: Hom in neighbouring degrees)
JSON lines appended to 20_data/first_records.jsonl
"""
import os
import sys
import json
import time
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("20_lib")
LD = importlib.import_module("15_load")
L12 = importlib.import_module("12_lib")
F = importlib.import_module("15_lib")
MM = importlib.import_module("20_modmaps")
log = L.log


def describe_gen(step, x):
    S, T = step.S, step.T
    return [dict(word=list(b.word()), coeff=str(cf), moves=L12.describe(S, frozenset(), T, frozenset(),
                                                                          L12.term_sigma(S, frozenset(), T, frozenset(), b)))
            for b, cf in x]


def run(tag, ctx, step, G00, modes, out):
    """G00: the element G(0 -> 0) (or None: then the degree of 12's sigma-generator is used)"""
    for mode in modes:
        t0 = time.time()
        B = MM.BraneModules.from_envs(ctx, {1: step.S, 0: step.T}, mode)
        c = None
        for b, cf in G00:
            c = B.sp.vec(ctx.KLRW.term(b, cf).degree(check_if_homogeneous=True))
        r = B.hom(1, 0, c, G00)
        rec = dict(tag=tag, mode=mode, p=step.p, J=sorted(step.J), dimV0=r["dimV0"], dimI0=r["dimI0"],
                   dimHom=r["dimHom"], gen_is_map=r.get("gen_is_map"), gen_nonzero=r.get("gen_nonzero_mod_image"),
                   gen=describe_gen(step, G00), nterms_gen=len(list(G00)), seconds=round(time.time() - t0, 1))
        # Hom in the degree of the bare diagram (coefficient monomial removed), formal mode only
        if mode == "formal":
            (b, cf), = list(G00)
            bare = ctx.KLRW.term(b, ctx.D.one())
            cb = B.sp.vec(bare.degree(check_if_homogeneous=True))
            rb = B.hom(1, 0, cb, bare)
            rec["bare"] = dict(dimV0=rb["dimV0"], dimI0=rb["dimI0"], dimHom=rb["dimHom"],
                               is_map=rb.get("gen_is_map"), nonzero=rb.get("gen_nonzero_mod_image"))
            # minimality of the coefficient monomial: (lambda / v) rho for every variable v | lambda
            mins = {}
            for e, cc in cf.iterator_exp_coeff():
                for i, a in enumerate(e):
                    if a:
                        v = ctx.D.gens()[i]
                        y = ctx.KLRW.term(b, cf // v)
                        cy = B.sp.vec(y.degree(check_if_homogeneous=True))
                        ry = B.hom(1, 0, cy, y)
                        mins[str(v)] = dict(dimHom=ry["dimHom"], is_map=ry.get("gen_is_map"))
            rec["divided"] = mins
            rec["lambda_minimal"] = all(not m["is_map"] for m in mins.values())
        log("%s [%s]: p = %s; G(0->0) = %s; dim V0 %d, image %d, Hom %d; module map %s, non-zero mod image %s%s [%.0fs]" % (
            tag, mode, step.p, " + ".join("%s*psi%s (%s)" % (g["coeff"], tuple(g["word"]), g["moves"]) for g in rec["gen"]),
            r["dimV0"], r["dimI0"], r["dimHom"], r.get("gen_is_map"), r.get("gen_nonzero_mod_image"),
            "" if "bare" not in rec else "; bare diagram: Hom %d, module map %s; lambda/v a module map for no v: %s %s" % (
                rec["bare"]["dimHom"], rec["bare"]["is_map"], rec["lambda_minimal"], {v: m["dimHom"] for v, m in rec["divided"].items()}),
            time.time() - t0))
        out.write(json.dumps(rec) + "\n")
        out.flush()


if __name__ == "__main__":
    args = sys.argv[1:]
    modes = ["formal", "one"]
    if "--modes" in args:
        i = args.index("--modes")
        modes = args[i + 1].split(",")
        del args[i:i + 2]
    out = open(os.path.join(HERE, "20_data", "first_records.jsonl"), "a")
    if args and args[0] == "--step":
        FI = importlib.import_module("15_first")
        SG = importlib.import_module("12_sigma")
        t, rk, nd, st = args[1:5]
        ctx, step, info, how = FI.setup_step([t, rk, nd], ["--step", st])
        G0 = SG.SigmaGen(step).G
        x = G0(frozenset())[frozenset()]
        run("%s%s_w%s_s%s(%s)" % (t, rk, nd, st, how), ctx, step, x, modes, out)
    else:
        for path in args:
            raw = json.load(open(path))
            if "N_terms" not in raw:
                log("%s: no-solution record, skipped" % path)
                continue
            rec = LD.load_first(path)
            G = rec["G"]
            x = G.get(frozenset(), {}).get(frozenset())
            if x is None:
                log("%s: no (0 -> 0) component!" % path)
                continue
            run(os.path.basename(path), rec["ctx"], rec["step"], x, modes, out)
    log("DONE")
