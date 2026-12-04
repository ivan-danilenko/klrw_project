"""
42 -- (H1) for every complement type of D_6 omega_6: the decomposition of the balanced projective of its source state x,
    m_x = sum_W c_W(q) b_W     (c_W in N[q, q^-1] palindromic),
over the certified family of 29 (29_data/types_D6_w6.json.gz; 32 948 classes), exactly, from the Gram series of
26 Lemma 26.1 (C kernel of 26_kern through 29_fam.Family; no KLRW product):
  * K(x) = -lowest(G_xx)/2 (the largest shift; 29 Lemma 29.1(0));
  * K = 0: c_W = [q^0] <b_W, m_x> (positivity: C' in I + qN[[q]]); exact check sum_W c_W^2 = [q^0] G_xx;
  * K > 0: the level algorithm of 29 §4.4 (29_shift.Shift.decompose, imported read-only), then the residual norm
    [q^{<=0}] <r, r> = 0 (29 Lemma 29.1(iii): r = 0 in K_0);
  * c_T = 1 for the type T itself (T is cut from x once, in degree 0).
Statistics: multiplicity-free in degree 0 / multiplicities >= 2 / shifted summands; whole vs complement summands;
recursion depth through complement summands.  Output 42_data/decomp_D6_w6.json.gz.

Imported read-only: 26_whole (Case), 29_fam (Family, load_canonfast), 29_shift (Shift).

    python3 42_decomp.py [--threads 3] [--limit N]
"""
import os
import sys
import time
import json
import gzip
import importlib
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole")
FM = importlib.import_module("29_fam")
SHM = importlib.import_module("29_shift")
log = FM.log


def main():
    a = sys.argv[1:]
    threads = int(a[a.index("--threads") + 1]) if "--threads" in a else 3
    case = W.Case("D6_w6")
    fpath = os.path.join(HERE, "29_data", "types_D6_w6.json.gz")
    fam, kind = FM.load_canonfast(case, fpath)
    raw = json.load(gzip.open(fpath, "rt"))
    nW = raw["nwhole"]
    srcs = [case.parse(e["source"]) for e in raw["new"]] + [case.parse(e["source"]) for e in raw["new_laurent"]]
    comps = list(range(nW, nW + len(srcs)))
    if "--limit" in a:
        comps = comps[:int(a[a.index("--limit") + 1])]
        srcs = srcs[:len(comps)]
    F = FM.Family(case, fam, threads=threads)
    log("D6_w6: family %d classes (%s), %d states; %d complement sources" % (len(fam), dict(Counter(kind)),
                                                                           len(F.states), len(srcs)))
    KN = F.KN
    enc = KN.encode(srcs)
    ar = np.arange(len(srcs))
    low, S = KN.series(srcs, enc, (ar, ar), 0, eoff=-40)
    Ks = [int(-l // 2) if l < 0 else 0 for l in low]
    log("K (largest shift) of the sources: %s" % dict(Counter(Ks)))
    # [q^0] G_xx (for the exact check sum c^2 = [q^0] G_xx): the window starts at eoff = -40
    g0 = [int(S[i, 40]) for i in range(len(srcs))]
    res = {}
    st = Counter()
    # K = 0: batch [q^0]
    i0 = [i for i in range(len(srcs)) if Ks[i] == 0]
    B = 2000
    for b0 in range(0, len(i0), B):
        part = i0[b0:b0 + B]
        mats, lw, npairs = F.series([srcs[i] for i in part], 0, 0)
        M0 = mats[0].tocsr()
        for r, i in enumerate(part):
            row = M0.getrow(r).tocoo()
            dec = {int(c): {0: int(v)} for c, v in zip(row.col, row.data) if v}
            res[comps[i]] = dec
        log("   K = 0 sources %d / %d" % (min(b0 + B, len(i0)), len(i0)))
    SH = SHM.Shift(F)
    for i in range(len(srcs)):
        if Ks[i] == 0:
            continue
        c, g = SH.decompose(srcs[i], Ks[i])
        r = SH.residual(srcs[i], c)
        st["K > 0: residual of the level algorithm is 0: %s" % (not r)] += 1
        res[comps[i]] = {int(T): {int(e): int(x) for e, x in p.items()} for T, p in c.items()}
    log("level algorithm done for %d shifted sources" % sum(1 for k in Ks if k))
    out = {}
    depth = {}
    for i, T in enumerate(comps):
        dec = res[T]
        selfc = dec.get(T)
        st["c_T = 1 (in degree 0): %s" % (selfc == {0: 1})] += 1
        others = {W_: p for W_, p in dec.items() if W_ != T}
        if Ks[i] == 0:
            ok = sum(v * v for p in dec.values() for v in p.values()) == g0[i]
            st["K = 0: sum c_W^2 = [q^0] G_xx (exact check): %s" % ok] += 1
        shifted = any(set(p) != {0} for p in others.values())
        mult = max([max(p.values()) for p in others.values()] + [0])
        if shifted:
            cls = "shifted summands"
        elif mult >= 2:
            cls = "degree 0, a multiplicity >= 2"
        else:
            cls = "degree 0, multiplicity-free"
        st["source: %s" % cls] += 1
        for W_, p in others.items():
            st["summands: %s, %s" % ("whole" if W_ < nW else "complement",
                                     "shifted %s" % sorted(p.items()) if set(p) != {0} else "multiplicity %d" % p[0])] += 1
        out[str(T)] = dict(K=Ks[i], cls=cls, dec={str(W_): {str(e): x for e, x in p.items()} for W_, p in others.items()})
    # recursion depth through complement summands
    def dep(T, seen=()):
        if T < nW:
            return 0
        if T in depth:
            return depth[T]
        if T in seen:
            return 99
        ds = [dep(int(W_), seen + (T,)) for W_ in out[str(T)]["dec"] if int(W_) >= nW] if str(T) in out else []
        depth[T] = 1 + max(ds) if ds else 1
        return depth[T]
    for T in comps:
        dep(T)
    st.update({"recursion depth %d" % d: 1 for d in []})
    dd = Counter(depth[T] for T in comps)
    log("recursion depth (1 = only whole summands): %s" % dict(sorted(dd.items())))
    log("RESULT D6_w6 decompositions of the complement sources:")
    for k, v in sorted(st.items()):
        log("   %7d  %s" % (v, k))
    p = os.path.join(HERE, "42_data", "decomp_D6_w6.json.gz")
    with gzip.open(p, "wt") as f:
        json.dump(dict(case="D6_w6", nwhole=nW, rows=out, depth={str(k): v for k, v in depth.items()}), f)
    log("wrote", p)


if __name__ == "__main__":
    main()
