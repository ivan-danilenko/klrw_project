"""
42 -- the 14 complement types of D_6 omega_6 whose source has shifted summands (K > 0; 42 §2.3): search for ANOTHER
state x' at which the type can be cut by Theorem 42.2, i.e.
    K(x') = 0  (no shifted summand: [q^e] <b_V, m_x'> = 0 for all V and e < 0 -- positivity, 30 Thm 30.1)  and
    c_T(x') = [q^0] <b_T, m_x'> = 1,
plus the hypothesis (Y-i) for the code's choice of Y (42_idem: the states of the summands W != T of P'_x'; complement W:
its own state in the pipeline -- the source, or its new state x'_W if W is one of the 14): P_T is not a degree-0
summand of P'_y for any such y.  Exact, from the Gram series (26 Lemma 26.1 via 29_fam.Family; no KLRW product).
Candidates: the states of the combinations b_T of the 14 types.
Output: 42_data/recut_D6_w6.json  {T: {state (text), n0 = 1 + sum c_W^2, dec {W: {0: c}}, candidates tried}}.

    python3 42_recut.py [--threads 1]
"""
import os
import sys
import json
import gzip
import importlib
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole")
FM = importlib.import_module("29_fam")
L = importlib.import_module("42_lib")
log = L.log


def main():
    a = sys.argv[1:]
    threads = int(a[a.index("--threads") + 1]) if "--threads" in a else 1
    case = W.Case("D6_w6")
    fpath = os.path.join(HERE, "29_data", "types_D6_w6.json.gz")
    fam, kind = FM.load_canonfast(case, fpath)
    raw = json.load(gzip.open(fpath, "rt"))
    nW = raw["nwhole"]
    n = len(fam)
    dec = L.jload(os.path.join(L.DATA, "decomp_D6_w6.json.gz"))["rows"]
    targets = sorted(int(T) for T, r in dec.items() if int(r["K"]) > 0)
    # texts of all states of the family (to store the new state as text)
    text = {}
    for s in raw["whole"]:
        text[case.parse(s)] = s
    for e in raw["new"] + raw.get("new_laurent", []):
        text[case.parse(e["source"])] = e["source"]
        for s, _ in e["combination"]:
            text[case.parse(s)] = s
    F = FM.Family(case, fam, threads=threads)
    if "--all" in a:
        cand = list(F.states)       # every state of the family (whole states and sources: the states of all combinations)
        what = "all states of the family's combinations"
    else:
        cand = sorted(set(s for T in targets for s in fam[T]))
        what = "the states of their combinations"
    log("D6_w6: %d targets (K > 0) %s; %d candidate states (%s)" % (len(targets), targets, len(cand), what))
    mats, low, npairs = F.series(cand, -8, 0)
    neg = np.zeros(len(cand), dtype=bool)
    for e in range(-8, 0):
        neg |= np.asarray(abs(mats[e + 8]).sum(axis=1)).ravel() > 0
    M0 = mats[8].tocsr()
    log("series done: %d pairs; candidates with K = 0: %d of %d" % (npairs, int((~neg).sum()), len(cand)))
    st = Counter()
    out = {}
    for T in targets:
        good = []
        cols = [np.asarray(mats[e + 8][:, T].toarray()).ravel() for e in range(-8, 1)]
        for i in np.nonzero(cols[8] == 1)[0].tolist():
            if neg[i]:
                continue
            row = M0.getrow(i).tocoo()
            c = {int(V): int(v) for V, v in zip(row.col, row.data) if v}
            if c.get(T) != 1:
                continue
            # (Y-i): T is not a degree-0 summand of the state of any complement summand W != T
            yi = True
            for V in c:
                if V != T and V >= nW:
                    dv = dec[str(V)]["dec"]
                    if str(T) in dv and dv[str(T)].get("0", 0) > 0:
                        yi = False
            n0 = 1 + sum(v * v for V, v in c.items() if V != T)
            mult = max([v for V, v in c.items() if V != T] + [0])
            good.append((not yi, n0, i, c, mult, yi))
        good.sort(key=lambda g: (g[0], g[1]))
        # diagnostics: [q^e] <b_T, m_y> over the candidates (K = 0 ones: e = 0; all: lowest e with a non-zero entry)
        colT = Counter(int(cols[8][i]) for i in range(len(cand)) if not neg[i])
        lowT = Counter()
        for i in np.nonzero(np.any([c != 0 for c in cols], axis=0))[0].tolist():
            le = next(e for e in range(-8, 1) if cols[e + 8][i] != 0)
            lowT[(le, int(cols[le + 8][i]), "K = 0" if not neg[i] else "K > 0")] += 1
        lowT["no entry at e <= 0"] = len(cand) - sum(lowT.values())
        log("  T = %d: [q^0]<b_T, m_y> over the K = 0 candidates: %s; (lowest e, coefficient) over all: %s" % (
            T, dict(colT), dict(lowT)))
        st["targets with a candidate x' (K = 0, c_T = 1): %s" % bool(good)] += 1
        st["targets with a candidate x' satisfying (Y-i): %s" % any(g[5] for g in good)] += 1
        if good:
            _, n0, i, c, mult, yi = good[0]
            y = cand[i]
            out[str(T)] = dict(state=text[y], n0=n0, mult=mult, yi=yi, n_good=len(good),
                               dec={str(V): {"0": v} for V, v in c.items() if V != T},
                               source=raw["new_laurent"][T - nW - len(raw["new"])]["source"])
            log("  T = %d: %d good candidates; chosen n0 = %d, max multiplicity %d, (Y-i) %s, %d summands (%d complement)"
                % (T, len(good), n0, mult, yi, len(c) - 1, sum(1 for V in c if V != T and V >= nW)))
        else:
            log("  T = %d: NO candidate" % T)
    log("RESULT D6_w6 recut of the K > 0 types:")
    for k, v in sorted(st.items()):
        log("   %5d  %s" % (v, k))
    p = os.path.join(L.DATA, "recut_D6_w6.json")
    json.dump(dict(case="D6_w6", targets=targets, rows=out, stat=dict(st)), open(p, "w"), indent=1)
    log("wrote", p)


if __name__ == "__main__":
    main()
