"""
39 -- stage (a), independent recomputation of the terms (26.6): E_U(t) = [C'(-t)^{-1}]_{U, cover}, from the Gram series of
26 Lemma 26.1 for ALL state pairs up to q^{2N} (own code: the series of 39_cartan.py, i.e. 26_terms.Pairing copied and
vectorised), with C' = M^T G M (M = 26's combinations) and the recursion
    E_0 = e_c,   E_h = - M^T sum_{j=1..h} (-1)^j G_j M E_{h-j}       (C'_0 = I, checked)
(the formula of 26_thresh.py, written independently; no pruning: every pair at every degree).  The degree slices G_j are
kept in a memory-mapped file in the scratchpad (deleted at the end).  Compared with 26's stored Ext polynomials
(26_data/terms_CASE.json, completed by palindromicity) and with the Koszul spaces of 39_data/kosz_CASE.json.gz.

    python3 39_terms.py CASE [--pred FILE]
"""
import os
import sys
import json
import gzip
import time
import hashlib
import importlib
from collections import defaultdict, Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CT = importlib.import_module("39_cartan")
SCRATCH = "/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad"
T0 = time.time()


def log(*a):
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print("[%7.1fs]" % (time.time() - T0), *a, "{%.2f GB}" % (r / 2 ** 30), flush=True)


def series_rows(PR, A, B, emax, chunk=100):
    """arr[i, j, e] = [q^e] G_{A_i B_j}, 0 <= e <= emax (state pairs have no negative powers; asserted)"""
    out, lowest = PR.series(A, B, 0, emax, chunk=chunk, dtype=np.int64)
    assert lowest >= 0, "negative q-power in a state-pair series"
    assert out.min() >= 0 and out.max() < 2 ** 31
    return out.astype(np.int32)


def main():
    name = sys.argv[1]
    if "--pred" in sys.argv:
        pf = sys.argv[sys.argv.index("--pred") + 1]
        data = open(pf, "rb").read()
        print("# PREDICTION FILE %s SHA-256 %s" % (pf, hashlib.sha256(data).hexdigest()))
        for line in data.decode().splitlines():
            print("   | " + line)
    case = CT.Case(name)
    tl = json.load(open(os.path.join(HERE, "26_data", "terms_%s.json" % name)))
    types = tl["types"]
    nT = len(types)
    cover = tl["cover_type"]
    combos = [[(CT.parse(s), int(c)) for s, c in t["combination"]] for t in types]
    states = sorted(set(s for cb in combos for s, _ in cb))
    sidx = {s: i for i, s in enumerate(states)}
    nS = len(states)
    N = case.nblack
    H = 2 * N
    log("%s: %d types, %d states, N = %d, degrees 0..%d" % (name, nT, nS, N, H))
    import scipy.sparse as sp
    rows_, cols_, vals_ = [], [], []
    for T, cb in enumerate(combos):
        for s, c in cb:
            rows_.append(sidx[s])
            cols_.append(T)
            vals_.append(c)
    M = sp.csr_matrix((np.array(vals_, dtype=np.int64), (rows_, cols_)), shape=(nS, nT))
    MT = M.T.tocsr()
    PR = CT.Pairing(case)
    # degree slices G_e (state x state, int32, row-major) written to one file per degree in the scratchpad (read back
    # with plain reads, not memory-mapped, so that they do not stay resident)
    od = os.path.join(SCRATCH, "39_parts", "terms_G_%s" % name)
    os.makedirs(od, exist_ok=True)
    paths = [os.path.join(od, "G_%02d.int32" % e) for e in range(H + 1)]
    fhs = [open(p_, "wb") for p_ in paths]
    CH = 200
    for a0 in range(0, nS, CH):
        blk = series_rows(PR, states[a0:a0 + CH], states, H)
        assert blk.dtype == np.int32 and blk.min() >= 0
        for e in range(H + 1):
            fhs[e].write(np.ascontiguousarray(blk[:, :, e]).tobytes())
        if (a0 // CH) % 5 == 0:
            log("   series rows %d / %d (max coefficient so far %d)" % (min(a0 + CH, nS), nS, int(blk.max())))
        del blk
    for f_ in fhs:
        f_.close()

    def Gs(e):
        return np.fromfile(paths[e], dtype=np.int32).reshape(nS, nS)
    G0M = (MT @ Gs(0).astype(np.int64).T).T          # G_0 M (dense nS x nT)
    C0 = MT @ G0M
    assert (np.asarray(C0) == np.eye(nT, dtype=np.int64)).all(), "C'_0 != I"
    del G0M, C0
    sym = all((Gs(e) == Gs(e).T).all() for e in (1, 2))
    log("C'_0 = I: True; G_1, G_2 symmetric: %s" % sym)
    E = [np.zeros(nT, dtype=np.int64) for _ in range(H + 1)]
    E[0][cover] = 1
    F = [M @ E[0]]
    for h in range(1, H + 1):
        z = np.zeros(nS, dtype=np.int64)
        for j in range(1, h + 1):
            z += (-1) ** j * (Gs(j).astype(np.int64) @ F[h - j])
        E[h] = -(MT @ z)
        F.append(M @ E[h])
        log("   h = %d: sum %d, negative entries %d" % (h, int(E[h].sum()), int((E[h] < 0).sum())))
    for p_ in paths:
        os.remove(p_)
    os.rmdir(od)
    byh = [int(E[h].sum()) for h in range(H + 1)]
    log("terms by h (own computation of (26.6)): %s; total %d" % (byh, sum(byh)))
    # comparison with 26's stored Ext polynomials (completed by palindromicity)
    hmc = len(types[0]["ext"]) - 1
    st = {}
    for T in range(nT):
        for hh, m in enumerate(types[T]["ext"]):
            if m:
                st[(T, hh)] = m
                if H - hh > hmc:
                    st[(T, H - hh)] = m
    mine = {(T, h): int(E[h][T]) for h in range(H + 1) for T in range(nT) if E[h][T]}
    diff = sorted(set(mine) ^ set(st) | set(k for k in mine if k in st and mine[k] != st[k]))
    log("= 26's stored terms at every (T, h): %s (differences at %d: %s)" % (mine == st, len(diff), diff[:5]))
    # palindromicity of the own computation (not assumed here)
    pal = all(int(E[h][T]) == int(E[H - h][T]) for h in range(H + 1) for T in range(nT))
    log("own terms palindromic m_T(h) = m_T(2N - h) at every (T, h): %s" % pal)
    kp = os.path.join(HERE, "39_data", "kosz_%s.json.gz" % name)
    if os.path.exists(kp):
        kz = json.load(gzip.open(kp, "rt"))
        cnt = Counter((T, h) for (T, h, r) in kz["summands"])
        log("= the Koszul spaces of %s at every (T, h): %s" % (os.path.basename(kp), dict(cnt) == mine))
    log("cover row: %s" % [int(E[h][cover]) for h in range(H + 1)])
    log("RESULT %s terms recomputed: total %d" % (name, sum(byh)))


if __name__ == "__main__":
    main()
