#!/usr/bin/env python3
"""
29 -- scalable test of the leading-state rule (unit-triangularity, §2 of 29_missing_projectives.md) against a COMPLETE
family (count = Webster's), by the level algorithm of 29_shift.py (exact when the family is complete: no unknown part).

For each label in the order of 29_lib.Root.order_key (alphabet `--order`, default natural) the V2 leading state s is
decomposed: m_s = sum_T c_T(q) b_T.  Unit-triangular: exactly one class not used by an earlier label, with c = 1, and
every class with c != 0 used earlier or this one.  Also checked: the residual r = m_s - sum c_T b_T has [q^{<=0}]<r,r> = 0
(i.e. the decomposition is complete; Lemma 29.1(iii)) -- for a sample of labels (--normcheck N, every N-th label).

    python3 29_tri2.py CASE --family PATH [--order 1,2,...] [--normcheck 50] [--threads 4] [--out PATH]
"""
import os
import sys
import gzip
import json
import importlib
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole")
L = importlib.import_module("29_lib")
FM = importlib.import_module("29_fam")
SHm = importlib.import_module("29_shift")
log = FM.log


def main():
    a = sys.argv[1:]
    name = a[0]
    case = W.Case(name)
    R = L.Root(case)
    fpath = a[a.index("--family") + 1]
    order = tuple(int(x) for x in a[a.index("--order") + 1].split(",")) if "--order" in a else None
    every = int(a[a.index("--normcheck") + 1]) if "--normcheck" in a else 0
    threads = int(a[a.index("--threads") + 1]) if "--threads" in a else 4
    fam, kind = FM.load_canonfast(case, fpath)
    F = FM.Family(case, fam, threads=threads)
    SH = SHm.Shift(F)
    nF = len(fam)
    labs = sorted(R.labels(), key=lambda l: R.order_key(l, order))
    lead = [R.lead_state(l, "V2", order) for l in labs]
    assert len(labs) == nF == W.PREDICTED_TYPES[name], (len(labs), nF)
    KN = F.KN
    enc = KN.encode(lead)
    ar = np.arange(len(lead))
    low, S = KN.series(lead, enc, (ar, ar), 0, eoff=-40)
    Ks = [int(-l // 2) if l < 0 else 0 for l in low]
    log("%s: family %d (%s); %d labels; order %s; K by label %s" % (name, nF, dict(Counter(kind)), len(labs), order,
                                                                   dict(sorted(Counter(Ks).items()))))
    used = np.zeros(nF, dtype=bool)
    lab2T = {}
    stats = Counter()
    bad = []
    shifted = Counter()
    normbad = 0
    rows = []
    for j, s in enumerate(lead):
        K = max(Ks[j], 1)
        c, g = SH.decompose(s, K)
        new = [T for T in c if not used[T]]
        if len(new) == 1 and c[new[0]] == {0: 1}:
            lab2T[j] = new[0]
            used[new[0]] = True
            stats["ok"] += 1
        else:
            stats["fail"] += 1
            bad.append((j, [(T, kind[T], c[T]) for T in new], len(c)))
            for T in new:
                used[T] = True
        shifted[(kind[lab2T[j]] if j in lab2T else "fail",
                 "shifted" if any(e != 0 for p in c.values() for e in p) else "deg0")] += 1
        if every and j % every == 0:
            Gss = {e: int(S[j, e + 40]) for e in range(-40, 1) if S[j, e + 40]}
            nrm = SH.norm_le0(c, g, K, Gss)
            if nrm.any():
                normbad += 1
                log("   NORM CHECK FAILED at label %d: %s" % (j, nrm.tolist()))
        rows.append(dict(state=case.fmt(s), type=lab2T.get(j), K=Ks[j],
                         decomposition={str(T): {str(e): x for e, x in p.items()} for T, p in c.items()}))
        if j % 2000 == 0:
            log("   label %d of %d: %s; columns cached %d" % (j, len(lead), dict(stats), len(SH.cols)))
    log("UNIT-TRIANGULARITY %s V2 order %s: %s; classes reached %d of %d; residual-norm checks failed: %d (of %d)" % (
        name, order, dict(stats), int(used.sum()), nF, normbad, (len(lead) + every - 1) // every if every else 0))
    log("by kind of the label's class and shifts: %s" % dict(shifted))
    for (j, nw, nnz) in bad[:30]:
        l = labs[j]
        log("   FAIL label (g=%s, g'=%s, pi=%s) state %s: new %s (of %d)" % (
            R.fmt_g(l[0]), R.fmt_g(l[1]), [R.fmt_g(R.roots[r]) for r in l[3]], case.fmt(lead[j]), nw, nnz))
    if "--out" in a:
        with gzip.open(a[a.index("--out") + 1], "wt") as fh:
            json.dump(dict(case=name, order=order, stats=dict(stats), labels=[
                [R.fmt_g(l[0]), R.fmt_g(l[1]), [R.fmt_g(R.roots[r]) for r in l[3]]] for l in labs], rows=rows), fh)


if __name__ == "__main__":
    main()
