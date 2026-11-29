"""
13 -- run the recursion (13_lib) on a whole cube or on a piece, step by step.

    sage -python 13_run.py cube TYPE RANK RED WORD [ref=08FILE] [opt=k:v,...] [steps=a-b] [notree]
    sage -python 13_run.py piece 08PIECEFILE [opt=...] [notree]          (sources of the piece file)
    sage -python 13_run.py tops TYPE RANK RED WORD "I0;I0;..." [ref=...]  (piece = closure of the tops)

At every division step k (prefix w_{<=k} cyclic; with `notree` every step) the residual is divided on
every component met; reported: components not divisible per step, d^2 on the vertices asked for, and the
comparison with the stored N_T^mon (modulo its kernel = the gauge freedom of 08 section 4).
opt: cyclic=0/1, dots_at=s1/src, inbetween=0/1, ruleH=0/1, flip=dot+inb+H, max_b1=N
"""
import sys, os, time, json, importlib, itertools
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R13 = importlib.import_module("13_lib")
L6 = importlib.import_module("06_lib")


def set_opts(spec):
    if not spec:
        return
    for item in spec.split(","):
        kk, v = item.split(":")
        if kk == "flip":
            R13.OPT["flip"] = set(x for x in v.split("+") if x)
        elif kk in ("cyclic", "inbetween", "ruleH"):
            R13.OPT[kk] = bool(int(v))
        elif kk in ("max_b1", "ruleHu_sign"):
            R13.OPT[kk] = int(v)
        else:
            R13.OPT[kk] = v


def report(R, srcs, ref=None, label="", dsq=True):
    t0 = time.time()
    S, m = R.S, R.m
    for I in srcs:
        R.D(m, I)
    nd = {k: len(v) for k, v in R.nondiv.items()}
    print("  {} non-divisible components by step: {}  [{:.0f}s]".format(label, nd if nd else "none", time.time() - t0), flush=True)
    for k, v in sorted(R.nondiv.items()):
        for I, K in v[:12]:
            print("     step {:2d}: {} -> {}".format(k, L6.fmt_set(I), L6.fmt_set(K)), flush=True)
    res = {"nondiv": nd}
    if dsq:
        bad = R.dsquare(m, srcs)
        print("  d^2 on the {} sources: {} vertices with d^2 != 0  [{:.0f}s]".format(len(srcs), len(bad), time.time() - t0), flush=True)
        res["dsq_bad"] = len(bad)
    nl, nn = R13.nt_family_check(R, srcs)
    print("  N_T^mon family: components with non-tree terms of r-degree <= 2: {}, with non-monotone terms: {}  [{:.0f}s]".format(nl, nn, time.time() - t0), flush=True)
    res.update({"nt_low": nl, "nt_nonmon": nn})
    if ref:
        data, piece, kernel = R13.load_stored(S, ref)
        neq, ndf, ok, diff = R13.compare(S, lambda I: R.D(m, I), piece, kernel, [I for I in srcs if I in piece])
        print("  vs stored {}: equal components {}, different {}, difference in span(kernel, dim {}): {}  [{:.0f}s]".format(
            os.path.basename(ref), neq, ndf, len(kernel), ok, time.time() - t0), flush=True)
        if ndf and not ok:
            for (I, K), el in list(diff.items())[:6]:
                for sigma, w, coeff in L6.terms_of(S, I, K, el):
                    print("      diff {} -> {} sigma {} : {}".format(L6.fmt_set(I), L6.fmt_set(K), L6.cycles_str(sigma), coeff.factor()), flush=True)
        res.update({"equal": neq, "different": ndf, "gauge_ok": ok})
    print("  generator stats:", dict(R.gen.stats), flush=True)
    return res


def main(argv):
    mode = argv[0]
    opts = dict(a.split("=", 1) for a in argv if "=" in a)
    pos = [a for a in argv[1:] if "=" not in a and a not in ("notree", "nodsq")]
    set_opts(opts.get("opt"))
    tree_steps = "notree" not in argv
    t0 = time.time()
    if mode == "cube":
        ct = [pos[0], int(pos[1])]; red = int(pos[2]); word = tuple(int(c) for c in pos[3])
        R = R13.Rec(ct, red, word, tree_steps=tree_steps)
        m = R.m
        srcs = sorted([I for I in L6.subsets(m)], key=lambda I: (-len(I), sorted(I)))
        print("{}{} red {} {}: cube, {} vertices; opts {}  [{:.0f}s]".format(ct[0], ct[1], red, pos[3], len(srcs), R13.OPT, time.time() - t0), flush=True)
        return report(R, srcs, opts.get("ref"), dsq="nodsq" not in argv)
    if mode == "piece":
        data = json.load(open(pos[0]))
        ct, red, word = data["cartan_type"], data["red"], tuple(data["word"])
        R = R13.Rec(ct, red, word, tree_steps=tree_steps)
        srcs = sorted({frozenset(t[0]) for t in data["terms"]}, key=lambda I: (-len(I), sorted(I)))
        print("{} red {} {}: piece {}, {} vertices; opts {}  [{:.0f}s]".format("".join(map(str, ct)), red, "".join(map(str, word)),
              os.path.basename(pos[0]), len(srcs), R13.OPT, time.time() - t0), flush=True)
        return report(R, srcs, pos[0], dsq="nodsq" not in argv)

    if mode == "autoplus":
        # tops: the minimal cyclic tops (h- and F-) of every step thr..m, each also with the last slot m added
        ct = [pos[0], int(pos[1])]; red = int(pos[2]); word = tuple(int(c) for c in pos[3])
        thr = int(pos[4])
        R = R13.Rec(ct, red, word, tree_steps=tree_steps)
        m = R.m
        tops = set()
        mp = int(opts.get("maxpairs", 3))
        for k in range(thr, m + 1):
            for T_ in R13.cyclic_tops(R.S, k, mp) + R13.cyclic_tops_deg1(R.S, k, mp):
                tops.add(T_)
                tops.add(T_ | {m})
        tops = sorted(tops, key=lambda I: (len(I), sorted(I)))
        maxv = int(opts.get("maxv", 400))
        print("{}{} red {} {}: autoplus from step {}: {} tops; closure cap {}  [{:.0f}s]".format(ct[0], ct[1], red, pos[3], thr, len(tops), maxv, time.time() - t0), flush=True)
        seen = set(tops); front = list(tops)
        while front and len(seen) < maxv:
            new = []
            for I in front:
                for K in R.D(m, I):
                    if K not in seen and len(seen) < maxv:
                        seen.add(K); new.append(K)
            front = new
        srcs = sorted(seen, key=lambda I: (-len(I), sorted(I)))
        print("  closure: {} vertices (complete: {})  [{:.0f}s]".format(len(srcs), not front, time.time() - t0), flush=True)
        return report(R, srcs, None, dsq="nodsq" not in argv)
    if mode in ("tops", "auto"):
        ct = [pos[0], int(pos[1])]; red = int(pos[2]); word = tuple(int(c) for c in pos[3])
        R = R13.Rec(ct, red, word, tree_steps=tree_steps)
        m = R.m
        if mode == "tops":
            tops = [frozenset(int(x) for x in t.split(",")) for t in pos[4].split(";")]
        else:
            steps = [int(x) for x in pos[4].split(",")] if len(pos) > 4 else [m]
            tops = []
            for k in steps:
                tops += R13.cyclic_tops(R.S, k, int(opts.get("maxpairs", 3)))
                if opts.get("deg1", "1") == "1":
                    tops += [I | frozenset(x for x in range(k + 1, m + 1) if False) for I in R13.cyclic_tops_deg1(R.S, k, int(opts.get("maxpairs", 3)))]
            tops = sorted(set(tops), key=lambda I: (len(I), sorted(I)))[: int(opts.get("maxtops", 10 ** 6))]
        maxv = int(opts.get("maxv", 400))
        print("{}{} red {} {}: {} tops {}; closure cap {}; opts {}  [{:.0f}s]".format(ct[0], ct[1], red, pos[3], len(tops),
              [L6.fmt_set(t) for t in tops[:12]], maxv, R13.OPT, time.time() - t0), flush=True)
        seen = set(tops); front = list(tops)
        while front and len(seen) < maxv:
            new = []
            for I in front:
                for K in R.D(m, I):
                    if K not in seen and len(seen) < maxv:
                        seen.add(K); new.append(K)
            front = new
        srcs = sorted(seen, key=lambda I: (-len(I), sorted(I)))
        print("  closure: {} vertices (complete: {})  [{:.0f}s]".format(len(srcs), not front, time.time() - t0), flush=True)
        return report(R, srcs, opts.get("ref"), dsq="nodsq" not in argv)

    if mode == "treecheck":
        # cycle-free word: every step by division (Conjecture T through this driver), compared with the tree formula
        ct = [pos[0], int(pos[1])]; red = int(pos[2]); word = tuple(int(c) for c in pos[3])
        R = R13.Rec(ct, red, word, tree_steps=False)
        m = R.m
        nd = 0
        for I in sorted(L6.subsets(m), key=lambda I: (-len(I), sorted(I))):
            A = R.D(m, I); B = R.tree_D(m, I)
            for K in set(A) | set(B):
                if not (A.get(K, R.S.KLRW.zero()) - B.get(K, R.S.KLRW.zero())).is_zero():
                    nd += 1
        print("{}{} red {} {}: all steps by division; non-divisible {}; components different from the tree formula {}  [{:.0f}s]".format(
            ct[0], ct[1], red, pos[3], {k: len(v) for k, v in R.nondiv.items()}, nd, time.time() - t0), flush=True)
        return nd


if __name__ == "__main__":
    main(sys.argv[1:])
