"""
17 -- discovery: the sparsest homotopy k in  nu Psi = zeta' R + d_L k - k d_R  (complete homogeneous ansatz),
by mod-p search (17_sparse: batch zeroing of the k-unknowns, most complex first) and an exact rational re-solve on
the final support; R and k are then re-checked exactly by direct composition (division exact, R anti-chain) and
printed by move pattern; stored in 17_data/ksparse_<word>_<nu>.json.

    python3 17_ksparse.py TYPE RANK RED WORD nu=<monomial> [--store]
"""
import os
import sys
import json
import time
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("17_lib")
SP = importlib.import_module("17_sparse")
T = importlib.import_module("16_lib")
L6 = importlib.import_module("06_lib")
log = L.log


def complexity(S, I, K, b):
    (br, f), = list(b)
    lab = list(S.labels(I))
    for letter in br.word():
        lab[letter - 1], lab[letter] = lab[letter], lab[letter - 1]
    tl = S.labels(K)
    sig = {x: t for x, t in zip(lab, tl) if x != "W"}
    moved = sum(1 for s in range(1, S.m + 1) if sig[s] != s)
    states = sum(1 for s in range(1, S.m + 1) if (s in I) != (sig[s] in K))
    dots = sum(e for v, e in zip(f.parent().gens(), f.exponents()[0]) if str(v).startswith("x_"))
    return (moved, dots, states, len(br.word()))


def run(ct, red, word, nu, store=False, verbose=True):
    t0 = time.time()
    st = L.Stack(ct, red, word)
    S = st.S
    res = st.division(nu, solve=False)
    sysm = res["sys"]
    n, cols, rhs = SP.system_columns(sysm)
    Ru, ku = res["Ru"], res["ku"]
    oR, ok = sysm.offsets["R"], sysm.offsets["k"]
    kvars = list(range(ok, ok + ku.n))
    cx = {}
    for j, (IK, i) in enumerate(ku.index):
        I, K = IK
        cx[ok + j] = complexity(S, I, K, ku.basis[IK][i])
    for j, (IK, i) in enumerate(Ru.index):
        I, K = IK
        cx[oR + j] = complexity(S, I, K, Ru.basis[IK][i])
    order = sorted(kvars, key=lambda c: cx[c], reverse=True)
    # prefer simple unknowns as pivots (so that complex ones tend to be free = 0)
    prio = lambda c: tuple(cx[c])
    keep, sol = SP.sparsify(n, cols, rhs, order, log=log, priority=prio)
    if keep is None:
        log("  %s red %d nu=%s: inconsistent mod p (no solution) [%.1fs]" % (L.wstr(word), red, nu, time.time() - t0))
        return st, None, None
    # also sparsify R given the kept k (R is determined up to the kernel)
    Rvars = list(range(oR, oR + Ru.n))
    orderR = sorted(Rvars, key=lambda c: cx[c], reverse=True)
    zero_k = [c for c in kvars if c not in keep]
    cols2 = [dict() if c in zero_k else cols[c] for c in range(n)]
    keepR, sol2 = SP.sparsify(n, cols2, rhs, orderR, log=log, priority=prio)
    support = sorted(set(keep) | set(keepR))
    x = SP.exact_on_support(None, cols, rhs, support)
    if x is None:
        log("  exact re-solve on the support failed")
        return st, None, None
    Rmap, kmap = defaultdict(dict), defaultdict(dict)
    for c, v in x.items():
        if c >= ok:
            IK, i = ku.index[c - ok]
            tgt = kmap
            el = ku.basis[IK][i]
        else:
            IK, i = Ru.index[c - oR]
            tgt = Rmap
            el = Ru.basis[IK][i]
        I, K = IK
        tgt[I][K] = tgt[I][K] + v * el if K in tgt[I] else v * el
    Rmap, kmap = dict(Rmap), dict(kmap)
    # exact re-check by direct composition
    RD = importlib.import_module("17_rdiv")
    kf = lambda I: kmap.get(I, {})
    Dv = RD.Division(st, kf, nu)
    nd, an = Dv.check()
    same = sum(1 for I in st.CL() if T.addrows(Dv.R(I)[0], Rmap.get(I, {}), coeffs=[1, -1]))
    nk = sum(len(list(e)) for r in kmap.values() for e in r.values())
    nR = sum(len(list(e)) for r in Rmap.values() for e in r.values())
    log("  %s red %d nu=%s: sparse k %d terms, R %d terms; exact re-check: division non-divisible at %d, R anti-chain defects %d, "
        "quotient = solved R at all but %d sources [%.1fs]" % (L.wstr(word), red, nu, nk, nR, len(nd), len(an), same, time.time() - t0))
    if verbose:
        log(" k:")
        L.print_map(S, kmap, "k")
        log(" R:")
        L.print_map(S, Rmap, "R")
    if store:
        path = os.path.join(HERE, "17_data", "ksparse_%s_%s_red%d_nu%s.json" % (
            "".join(map(str, ct)), L.wstr(word), red, nu.replace("*", "").replace("^", "")))
        json.dump(dict(ct=ct, red=red, word=L.wstr(word), nu=nu, R=T.map_to_json(Rmap), k=T.map_to_json(kmap)), open(path, "w"))
        log("  stored %s" % path)
    return st, Rmap, kmap


if __name__ == "__main__":
    ct = [sys.argv[1], int(sys.argv[2])]
    red = int(sys.argv[3])
    word = [int(ch) for ch in sys.argv[4]]
    kw = dict(a.split("=", 1) for a in sys.argv[5:] if "=" in a)
    run(ct, red, word, kw.get("nu", "1"), store="--store" in sys.argv)
