"""
42 -- rows of the graded Cartan matrix C' of the types of D_6 omega_6, [q^e]C'_{TV} for e = 0..EMAX, for a LIST of
first types T and ALL types V, exactly, from the states (26 Lemma 26.1 through 29_fam.Family / the C kernel of 26_kern;
no KLRW product; imported read-only):
    C'_{VT}(q) = <b_V, b_T>,   b_T = sum_s M_T(s)(q) m_s   (whole T: its state; complement T: 29's combination, Laurent
                                                             coefficients for the 18 'new_laurent' classes),
computed as  sum_s sum_k M_T(s)_k [q^{e - k}] <b_V, m_s>  (Family.series gives [q^e]<b_V, m_s> for all V at once).
The sign convention of the Laurent shift is fixed by the checks below (both are tried for the Laurent types).
Checks per row: no negative power, [q^0]C'_{TV} = delta_{TV}, [q^1]C'_{TV} = 1 exactly at the arrows of
29_data/arrows_D6_w6.json.gz (0 elsewhere), symmetry C'_{TV} = C'_{VT} where both are rows.
Output: 42_data/cartan_D6_w6_<tag>.json.gz  {c2: {"T,V": int}, c3: {...}, rows: [...], checks}.

    python3 42_cartan.py --list FILE [--emax 3] [--threads 3] [--tag NAME] [--out PATH]
Memory: the dense rows of the list are kept for the symmetry check (6 x 32 948 int64 = 1.6 MB per first type), so lists
of <= 500 first types (production: 42_prod.py).
"""
import os
import sys
import json
import gzip
import time
import importlib
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole")
FM = importlib.import_module("29_fam")
L = importlib.import_module("42_lib")
log = L.log


def main():
    a = sys.argv[1:]
    emax = int(a[a.index("--emax") + 1]) if "--emax" in a else 3
    threads = int(a[a.index("--threads") + 1]) if "--threads" in a else 3
    tag = a[a.index("--tag") + 1] if "--tag" in a else "run"
    types = [int(x) for x in open(a[a.index("--list") + 1]).read().split()]
    case = W.Case("D6_w6")
    fpath = os.path.join(HERE, "29_data", "types_D6_w6.json.gz")
    fam, kind = FM.load_canonfast(case, fpath)
    F = FM.Family(case, fam, threads=threads)
    n = len(fam)
    ar = L.jload(os.path.join(HERE, "29_data", "arrows_D6_w6.json.gz"))
    arrows = set()
    for T, U, c in ar["arrows"]:
        arrows.add((T, U))
        arrows.add((U, T))
    log("D6_w6: %d types; %d first types; emax %d" % (n, len(types), emax))
    # the states of the combinations of the first types
    combos = {T: FM.as_laurent(fam[T]) for T in types}
    kmax = max(abs(k) for T in types for p in combos[T].values() for k in p)
    states = sorted(set(s for T in types for s in combos[T]))
    log("%d states in the combinations of the first types; largest Laurent shift %d" % (len(states), kmax))
    t0 = time.time()
    mats, low, npairs = F.series(states, -kmax - 2, emax + kmax)
    log("series of %d states done (%.1f s; %d pairs; lowest exponent %s)" % (len(states), time.time() - t0, npairs, low))
    e0 = -kmax - 2
    sidx = {s: i for i, s in enumerate(states)}

    def row(T, sign):
        """{e: dense vector over V} of C'_{V T}, e = 0..emax, plus the negative part"""
        out = {}
        for e in range(-2, emax + 1):
            acc = np.zeros(n, dtype=np.int64)
            for s, p in combos[T].items():
                for k, x in p.items():
                    ee = e - sign * k
                    if e0 <= ee <= emax + kmax:
                        acc += x * mats[ee - e0].getrow(sidx[s]).toarray().ravel().astype(np.int64)
            out[e] = acc
        return out
    st = Counter()
    c2, c3 = {}, {}
    rows = {}
    for T in types:
        best = None
        for sign in ((1, -1) if any(set(p) != {0} for p in combos[T].values()) else (1,)):
            R = row(T, sign)
            neg = any(R[e].any() for e in (-2, -1))
            d0 = np.zeros(n, dtype=np.int64)
            d0[T] = 1
            ok0 = (R[0] == d0).all()
            a1 = np.zeros(n, dtype=np.int64)
            for V in range(n):
                pass
            nb = [V for V in np.nonzero(R[1])[0].tolist()]
            ok1 = all(R[1][V] == 1 for V in nb) and set(nb) == set(V for (x, V) in arrows if x == T)
            good = (not neg) and ok0 and ok1
            if best is None or good:
                best = (sign, R, neg, ok0, ok1)
            if good:
                break
        sign, R, neg, ok0, ok1 = best
        if any(set(p) != {0} for p in combos[T].values()):
            st["Laurent first type: sign convention %+d" % sign] += 1
        st["no negative power: %s" % (not neg)] += 1
        st["[q^0]C'_T. = delta: %s" % ok0] += 1
        st["[q^1]C'_T. = the arrows of 29 (values 1): %s" % ok1] += 1
        rows[T] = R
        for V in np.nonzero(R[2])[0].tolist():
            c2["%d,%d" % (T, V)] = int(R[2][V])
        if emax >= 3:
            for V in np.nonzero(R[3])[0].tolist():
                c3["%d,%d" % (T, V)] = int(R[3][V])
        st["max [q^2]C' in the row: %d" % int(R[2].max())] += 1
    # symmetry where both are rows
    tset = set(types)
    for T in types:
        for V in types:
            if V > T:
                for e in range(0, emax + 1):
                    st["symmetry C'_TV = C'_VT at [q^%d]: %s" % (e, rows[T][e][V] == rows[V][e][T])] += 1
    log("RESULT D6_w6 Cartan rows:")
    for k, v in sorted(st.items()):
        log("   %7d  %s" % (v, k))
    p = a[a.index("--out") + 1] if "--out" in a else os.path.join(L.DATA, "cartan_D6_w6_%s.json.gz" % tag)
    L.jdump(dict(case="D6_w6", types=types, emax=emax, c2=c2, c3=c3, checks=dict(st)), p)
    log("wrote", p, "(%d nonzero c2, %d nonzero c3)" % (len(c2), len(c3)))


if __name__ == "__main__":
    main()
