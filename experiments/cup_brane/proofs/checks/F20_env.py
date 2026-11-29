"""
F20 -- fixer of 20 (post-referee, R20 point R2).  Exactness in degrees >= 1 of the two-stack envelopes of a stored brane
at EVERY class of states, with parameters 1 (= the Laurent ring, 20 Lemma 1.1), by the referee's machinery
(R20_lib: e(s)C with the referee's own braid enumerator `--fast`, own Singular script, own state classes; R20_env's
Euler-characteristic control sum_h (-1)^h HS(C_h) = HS(H_0)).  The only change against `R20_env.py` (non-whole mode):
the JSON summary goes to F20_logs/ instead of R20_logs/, one envelope per process (memory), and an optional
--modes (default: one).

    sage -python F20_env.py 15_data/brane_D4_w3.json --envs 0 [--modes one,formal]
"""
import os
import sys
import json
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R20_lib as R  # noqa: E402
RE = importlib.import_module("R20_env")
LD = importlib.import_module("15_load")
from degree_model import edges as dynkin_edges  # noqa: E402

log = R.log


def main():
    path = sys.argv[1]
    args = sys.argv[2:]
    modes = ["one"]
    envs = None
    for i, a in enumerate(args):
        if a == "--modes":
            modes = args[i + 1].split(",")
        if a == "--envs":
            envs = [int(x) for x in args[i + 1].split(",")]
    br = LD.load_brane(path)
    env = br["env"]
    K = br["ctx"].KLRW
    gr = R.Grad(K)
    E_adj = dynkin_edges(list(br["raw"]["cartan"]))
    e0 = env[0].state(frozenset())
    blacks = [x for x in e0 if not x.is_framing()]
    reds = [x for x in e0 if x.is_framing()]
    states = R.all_states(K, blacks, reds)
    classes = R.isomorphic_classes(states, E_adj, None)
    reps = [min(c, key=str) for c in classes]
    log("%s: %d states, %d classes (all tested)" % (os.path.basename(path), len(states), len(classes)))
    m = len(blacks)
    tag = os.path.basename(path).replace(".json", "").replace("brane_", "")
    out = {}

    def vshift(k):
        cache = {frozenset(): 0}

        def f(U):
            if U in cache:
                return cache[U]
            for U2, x in env[k].d(U).items():
                if len(U2) == len(U) - 1:
                    cache[U] = f(U2) + RE.qdeg(gr, x.degree(check_if_homogeneous=True))
                    return cache[U]
            raise ValueError
        return f

    for k in sorted(env):
        if envs is not None and k not in envs:
            continue
        S = env[k]
        sh = vshift(k)
        summ = {md: dict(nonexact=[], h0=[], dsq_fail=[], errors=0) for md in modes}
        for s in reps:
            E = R.FreeCx(K, list(S.vertices()), len, S.state, S.d, s, fast=True)
            for md in modes:
                res = R.run_singular(R.exactness_script(E, md))
                if res.get("error"):
                    log("   singular error at %s: %s" % (s, res["error"][:300]))
                    summ[md]["errors"] += 1
                # guard: a verdict for every degree h >= 1 with C_h != 0 (an empty answer must not read as "exact")
                expected = {h for h in E.hs if h >= 1 and E.rank(h)}
                if set(res["H"]) != expected:
                    log("   INCOMPLETE Singular answer at %s: degrees %s, expected %s" % (s, sorted(res["H"]), sorted(expected)))
                    summ[md]["errors"] += 1
                if not all(res["dsq"].values()):
                    log("   d^2 != 0 at", s)
                    summ[md]["dsq_fail"].append(str(s))
                if not all(res["H"].values()):
                    summ[md]["nonexact"].append((str(s), sorted(h for h, v in res["H"].items() if not v)))
                if md == "one":
                    chi = RE.euler(E, K, gr, sh)
                    hs = RE.h0_series(E, K, gr, res) if res["vdim"] and res["vdim"] > 0 else RE.LQ(0)
                    if res["vdim"]:
                        summ[md]["h0"].append((str(s), res["vdim"], str(hs)))
                    if hs * (1 - RE.qq ** 2) ** m != chi:
                        log("   EULER MISMATCH at S_%d %s" % (k, s))
                        summ[md].setdefault("euler_mismatch", []).append(str(s))
        for md in modes:
            log("S_%d (left %s, right %s) [%s]: %d classes; non-exact in degrees >= 1 at %d %s; d^2 failures %d; "
                "singular errors %d; H_0 != 0 at %d classes %s; euler mismatches %d" % (
                    k, S.left, S.right, md, len(reps), len(summ[md]["nonexact"]),
                    sorted(set(h for _, hs in summ[md]["nonexact"] for h in hs)), len(summ[md]["dsq_fail"]),
                    summ[md]["errors"], len(summ[md]["h0"]), summ[md]["h0"] if md == "one" else "",
                    len(summ[md].get("euler_mismatch", []))))
        out[k] = summ
        json.dump(out, open(os.path.join(HERE, "F20_logs", "env_%s_S%s.json" % (tag, "_".join(map(str, envs or []))
                                                                                 or "all")), "w"), indent=1, default=str)
    log("DONE")


if __name__ == "__main__":
    main()
