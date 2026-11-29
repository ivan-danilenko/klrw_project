"""
20 -- Task B, two-stack envelopes S_k of a stored brane (12_lib tree-formula envelopes with the brane's chains), at
every class of states (or a random sample of classes), spec "one" / "formal" (see 20_lib):
exactness in positive degrees, d^2 = 0 (control), dim and graded dims of H_0 = e(s) Delta_k.

    sage -python 20_envelopes.py 15_data/brane_A3_w2.json [--envs 0,1] [--sample N] [--specs one,formal]
JSON summary: 20_data/envelopes_<tag>.json
"""
import os
import sys
import json
import time
import random
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("20_lib")
LD = importlib.import_module("15_load")
L12 = importlib.import_module("12_lib")
log = L.log

if __name__ == "__main__":
    path = sys.argv[1]
    args = sys.argv[2:]
    envs = None
    sample = None
    specs = ["one", "formal"]
    timeout = 900
    for i, a in enumerate(args):
        if a == "--envs":
            envs = [int(x) for x in args[i + 1].split(",")]
        if a == "--sample":
            sample = int(args[i + 1])
        if a == "--specs":
            specs = args[i + 1].split(",")
    raw = json.load(open(path))
    P = LD.poset_of(raw)
    ctx = L12.Ctx(P)
    tag = os.path.basename(path).replace(".json", "").replace("brane_", "")
    out = dict(case=tag, envelopes={})
    for k, (left, right) in sorted(raw["chains"].items(), key=lambda kv: int(kv[0])):
        k = int(k)
        if envs is not None and k not in envs:
            continue
        env = L12.Env(ctx, left, right)
        C = L.TwoStack(env)
        reps, nall = L.state_classes(C)
        if sample and sample < len(reps):
            reps = random.Random(k).sample(reps, sample)
        log("S_%d: left %s right %s; %d states, %d classes tested" % (k, left, right, nall, len(reps)))
        t0 = time.time()
        rows = []
        for s in reps:
            E = L.EComplex(C, s)
            row = dict(state=str(s), ranks=list(E.ranks().values()))
            for spec in specs:
                res = L.run_singular(L.singular_script(E, spec), timeout=timeout)
                ok = all(res["exact"].get(h, True) for h in range(1, E.top + 1))
                row[spec] = dict(exact_pos=ok, failing=[h for h, v in res["exact"].items() if not v],
                                 dsq=all(res.get("dsq", {}).values()), vdim=res["vdim"])
                if spec != "formal" and res["vdim"] is not None and res["vdim"] > 0:
                    row[spec]["h0_graded"] = {str(a): b for a, b in L.h0_graded(E, res).items()}
                if "singular_error" in res:
                    row[spec]["error"] = res["singular_error"][:300]
            rows.append(row)
            if any(not row[sp]["exact_pos"] or row[sp]["vdim"] for sp in specs):
                log("   %-48s ranks %s %s" % (row["state"], row["ranks"], {sp: row[sp] for sp in specs}))
        summ = {sp: dict(nonexact=sum(1 for r in rows if not r[sp]["exact_pos"]),
                         dsq_fail=sum(1 for r in rows if not r[sp]["dsq"]),
                         h0_classes=sum(1 for r in rows if r[sp]["vdim"]),
                         h0_total=sum(r[sp]["vdim"] for r in rows if r[sp]["vdim"] and r[sp]["vdim"] > 0))
                for sp in specs}
        log("  SUMMARY S_%d: %s [%.0fs]" % (k, summ, time.time() - t0))
        out["envelopes"][k] = dict(left=left, right=right, nstates=nall, tested=len(reps), summary=summ, rows=rows)
        json.dump(out, open(os.path.join(HERE, "20_data", "envelopes_%s.json" % tag), "w"), indent=1)
    log("DONE")
