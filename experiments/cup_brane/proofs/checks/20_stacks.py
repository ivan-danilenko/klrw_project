"""
20 -- Task B: homology of the one-stack cubes C(w) of all stack words of a stored brane, at every class of states,
over Q with the parameters = 1 ("one" = any non-zero values, 20 section 1.1), random non-zero values ("rand", control)
and formal parameters ("formal" = the polynomial ring Q[r, t, u]).

    sage -python 20_stacks.py 15_data/brane_A3_w2.json [--specs one,formal] [--rand-every 4] [--words 2132,213]
Log to stdout; JSON summary to 20_data/stacks_<tag>.json.
Negative controls: d^2 = 0 is checked in Singular (DSQ); for every word, at the first state class, the cube with its
top vertex removed must be non-exact at h = top - 1 (detected / not detected).
"""
import os
import sys
import json
import time
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("20_lib")
log = L.log


def stack_words(raw):
    col = {q: c for q, c in raw["elements"]}
    out = []
    for k, (left, right) in sorted(raw["chains"].items(), key=lambda kv: int(kv[0])):
        for red, w in ((raw["kL"], left), (raw["kR"], right)):
            if w:
                key = (red, tuple(col[q] for q in w))
                if key not in out:
                    out.append(key)
    return out


def run_word(ct, red, word, specs, rand_every, timeout):
    C = L.OneStack(ct, red, word)
    reps, nall = L.state_classes(C)
    log("word %s red %d: %d states, %d classes" % ("".join(map(str, word)), red, nall, len(reps)))
    rec = dict(word=list(word), red=red, nstates=nall, nclasses=len(reps), classes=[])
    t0 = time.time()
    for i, s in enumerate(reps):
        E = L.EComplex(C, s)
        row = dict(state=str(s), ranks=list(E.ranks().values()))
        sp = list(specs) + (["rand"] if rand_every and i % rand_every == 0 else [])
        for spec in sp:
            res = L.run_singular(L.singular_script(E, spec), timeout=timeout)
            ok = all(res["exact"].get(h, True) for h in range(1, E.top + 1))
            dsq = all(res.get("dsq", {}).values())
            row[spec] = dict(exact_pos=ok, failing=[h for h, v in res["exact"].items() if not v], dsq=dsq,
                             vdim=res["vdim"], time=round(res["time"], 2))
            if res["vdim"] is not None and res["vdim"] >= 0 and spec != "formal":
                row[spec]["h0_graded"] = {str(k): v for k, v in L.h0_graded(E, res).items()}
            if "singular_error" in res:
                row[spec]["error"] = res["singular_error"][:300]
        rec["classes"].append(row)
        msg = "  %-40s ranks %s" % (row["state"], row["ranks"])
        for spec in sp:
            r = row[spec]
            msg += " | %s: exact>0 %s%s d2 %s vdim %s%s" % (spec, r["exact_pos"], "" if r["exact_pos"] else " (fails at h=%s)" % r["failing"],
                                                       r["dsq"], r["vdim"], " H0 %s" % r["h0_graded"] if r.get("h0_graded") else "")
        log(msg)
    # negative control
    E = L.EComplex(C, reps[-1], drop_top=True)
    res = L.run_singular(L.singular_script(E, specs[0], want_h0=False), timeout=timeout)
    top = E.top
    detected = (res["exact"].get(top, True) is False)
    rec["negctrl_drop_top"] = detected
    log("  negative control (top vertex removed, h = %d): %s" % (top, "detected" if detected else "NOT detected"))
    nonex = {spec: sum(1 for r in rec["classes"] if spec in r and not r[spec]["exact_pos"]) for spec in specs + ["rand"]}
    h0 = [(r["state"], r["one"].get("h0_graded")) for r in rec["classes"] if "one" in r and r["one"]["vdim"]]
    rec["summary"] = dict(nonexact=nonex, h0_support=h0, seconds=round(time.time() - t0))
    log("  SUMMARY word %s red %d: non-exact classes %s; H0 (params = 1) non-zero at %d classes: %s [%.0fs]" % (
        "".join(map(str, word)), red, nonex, len(h0), h0, time.time() - t0))
    return rec


if __name__ == "__main__":
    path = sys.argv[1]
    args = sys.argv[2:]
    specs = ["one", "formal"]
    rand_every = 4
    only = None
    timeout = 900
    for i, a in enumerate(args):
        if a == "--specs":
            specs = args[i + 1].split(",")
        if a == "--rand-every":
            rand_every = int(args[i + 1])
        if a == "--words":
            only = args[i + 1].split(",")
        if a == "--timeout":
            timeout = int(args[i + 1])
    raw = json.load(open(path))
    tag = os.path.basename(path).replace(".json", "").replace("brane_", "")
    out = dict(case=tag, cartan=raw["cartan"], kL=raw["kL"], kR=raw["kR"], words=[])
    os.makedirs(os.path.join(HERE, "20_data"), exist_ok=True)
    words = stack_words(raw)
    words.sort(key=lambda kw: len(kw[1]))
    log("case", tag, raw["cartan"], "stack words:", ["%d:%s" % (r, "".join(map(str, w))) for r, w in words])
    for red, w in words:
        if only and "".join(map(str, w)) not in only:
            continue
        out["words"].append(run_word(raw["cartan"], red, w, specs, rand_every, timeout))
        json.dump(out, open(os.path.join(HERE, "20_data", "stacks_%s.json" % tag), "w"), indent=1)
    log("DONE")
