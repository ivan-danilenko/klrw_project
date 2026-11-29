"""
13 -- batch: the recursion on whole cubes of the words of a list (lines "TYPE RANK RED WORD"), compared with
08's stored N_T^mon where it exists (08_data/<T><n>_W<red>_<word>_mon_dotted_R3.json).

    sage -python 13_batch.py LISTFILE [opt=...] [notree] [out=13_data/NAME.jsonl] [maxlen=N]

One line per word: non-divisible components per step, d^2, comparison (modulo 08's kernel).
"""
import sys, os, time, json, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R13 = importlib.import_module("13_lib")
RUN = importlib.import_module("13_run")
L6 = importlib.import_module("06_lib")


def one(ct, red, word, tree_steps=True, ref=None):
    t0 = time.time()
    R = R13.Rec(ct, red, word, tree_steps=tree_steps)
    m = R.m
    srcs = list(L6.subsets(m))
    for I in sorted(srcs, key=lambda I: (-len(I), sorted(I))):
        R.D(m, I)
    nd = {k: len(v) for k, v in R.nondiv.items()}
    bad = R.dsquare(m, srcs)
    out = {"type": ct, "red": red, "word": "".join(map(str, word)), "nondiv": nd, "dsq_bad": len(bad),
           "cyclic_steps": [k for k in range(1, m + 1) if R.is_cyclic(k)], "stats": dict(R.gen.stats)}
    nl, nn = R13.nt_family_check(R, srcs)
    out.update({"nt_low": nl, "nt_nonmon": nn})
    if ref and os.path.exists(ref):
        data, piece, kernel = R13.load_stored(R.S, ref)
        neq, ndf, ok, diff = R13.compare(R.S, lambda I: R.D(m, I), piece, kernel, [I for I in srcs if I in piece])
        out.update({"ref": os.path.basename(ref), "equal": neq, "different": ndf, "kernel_dim": len(kernel), "gauge_ok": ok})
        if ndf and not ok:
            out["diff_components"] = [[sorted(I), sorted(K)] for (I, K) in list(diff)[:20]]
    out["time"] = round(time.time() - t0, 1)
    return out


def main(argv):
    opts = dict(a.split("=", 1) for a in argv if "=" in a)
    RUN.set_opts(opts.get("opt"))
    tree_steps = "notree" not in argv
    outp = opts.get("out")
    maxlen = int(opts.get("maxlen", 99))
    lines = [l.split() for l in open(argv[0]) if l.strip() and not l.startswith("#")]
    print("opts", R13.OPT, "tree_steps", tree_steps, flush=True)
    for t, n, r, w in [l[:4] for l in lines]:
        if len(w) > maxlen:
            continue
        ct = [t, int(n)]
        ref = os.path.join(HERE, "08_data", "{}{}_W{}_{}_mon_dotted_R3.json".format(t, n, r, w))
        try:
            res = one(ct, int(r), tuple(int(c) for c in w), tree_steps, ref)
        except Exception as e:
            import traceback; traceback.print_exc()
            res = {"type": ct, "red": int(r), "word": w, "error": repr(e)}
        cmp_ = ("vs N_T^mon: eq {} diff {} kernel {} gauge_ok {}".format(res.get("equal"), res.get("different"),
                res.get("kernel_dim"), res.get("gauge_ok")) if "equal" in res else "no reference")
        print("{}{} red {} {:<12} cyclic steps {} nondiv {} d2bad {} NTfam(low,nonmon) {} | {} | {} [{}s]".format(
            t, n, r, w, res.get("cyclic_steps"), res.get("nondiv"), res.get("dsq_bad"), (res.get("nt_low"), res.get("nt_nonmon")), cmp_, res.get("stats"), res.get("time")), flush=True)
        if outp:
            with open(outp, "a") as f:
                f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
