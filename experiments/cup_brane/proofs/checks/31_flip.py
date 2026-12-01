"""
31 -- Stage 3: do the Cartan numbers see the signs of R?  Single sign flips against dim A_3 = [q^3]C'.

R is rebuilt from the products (parameters 1, exact) in the explicit form of Observation 31.1: for every off-diagonal
block of shape (P) the binomials p_i - sigma_i p_1, of shape (C) the single relation sum c_i p_i, of shape (Z) the zero
paths; diagonal blocks: the exact kernel.  A SIGN BIT is one sigma_i (i >= 2) of a (P) block or one c_i (i >= 2) of a (C)
block.  For every sign bit: flip it (everything else true) and recompute dim A_3(T, W) = #3-paths - rank(RV + VR) at the
pairs (T, W) whose degree-3 relations involve the block; "detected" if some dim A_3(T, W) then differs from [q^3]C'_{TW}
(it equals [q^3]C' everywhere for the true R: 31_cubic.py).  Gauge: a bit is GAUGE-TRIVIAL if flipping it equals the
effect of changing the signs of some arrows on the off-diagonal sign bits (GF(2) linear algebra on the bit vector; the
effect of such a gauge on the diagonal relations is ignored, so "gauge-trivial" is a necessary condition for a flip to
give an isomorphic algebra).

    sage -python 31_flip.py CASE [--max N]
"""
import os
import sys
import json
import time
import random
import importlib
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sage.all import QQ, matrix  # noqa: E402

REL = importlib.import_module("31_rel")
CUB = importlib.import_module("31_cubic")
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def main():
    a = sys.argv[1:]
    case = a[0]
    nmax = int(a[a.index("--max") + 1]) if "--max" in a else None
    Cq, nT = CUB.cartan3(case)
    P0, prods = REL.load_parts(case)
    arrows = sorted(tuple(x) for x in P0["arrows"])
    out, inn = defaultdict(list), defaultdict(list)
    for (x, y) in arrows:
        out[x].append(y)
        inn[y].append(x)
    V1 = {k: REL.at1(REL.lvec(t)) for k, t in prods.items()}
    del prods
    mids = defaultdict(list)
    for (x, y, z) in V1:
        mids[(x, z)].append(y)
    Rel = {}
    bits = []          # (pair, index in Rel[pair] list, middle vertex whose sign is flipped)
    for (x, z), ms in mids.items():
        vecs = [V1[(x, y, z)] for y in ms]
        if x == z:
            keys = sorted(set(k for v in vecs for k in v))
            if keys:
                ki = {k: i for i, k in enumerate(keys)}
                M = matrix(QQ, len(vecs), len(keys), {(r, ki[k]): c for r, v in enumerate(vecs) for k, c in v.items()},
                           sparse=True)
                ker = M.left_kernel().basis()
                Rel[(x, z)] = [{ms[i]: c for i, c in enumerate(kv) if c} for kv in ker]
            else:
                Rel[(x, z)] = [{y: QQ(1)} for y in ms]
            continue
        nz = [(y, v) for y, v in zip(ms, vecs) if v]
        b = REL.rank_of([v for _, v in nz]) if nz else 0
        k = len(ms)
        if b == 0:
            Rel[(x, z)] = [{y: QQ(1)} for y in ms]
        elif b == 1:
            y1, v1 = nz[0]
            k0 = next(iter(v1))
            rl = []
            for y, v in nz[1:]:
                sg = v[k0] / v1[k0]
                rl.append({y: QQ(1), y1: -sg})
                bits.append(((x, z), len(rl) - 1, y))
            Rel[(x, z)] = rl
        elif b == k - 1:
            keys = sorted(set(kk for _, v in nz for kk in v))
            ki = {kk: i for i, kk in enumerate(keys)}
            M = matrix(QQ, len(nz), len(keys), {(r, ki[kk]): c for r, (_, v) in enumerate(nz) for kk, c in v.items()})
            ker = M.left_kernel().basis()
            assert len(ker) == 1
            Rel[(x, z)] = [{nz[i][0]: c for i, c in enumerate(ker[0]) if c}]
            for y, _ in nz[1:]:
                bits.append(((x, z), 0, y))
        elif b == k:
            Rel[(x, z)] = []
        else:
            raise AssertionError("shape outside Observation 31.1 at %s" % ((x, z),))
    del V1
    log("%s: %d sign bits (P: %d, C: %d)" % (case, len(bits), sum(1 for bt in bits if len(Rel[bt[0]]) > 1 or
                                                                    len(Rel[bt[0]][bt[1]]) == 2),
                                              sum(1 for bt in bits if len(Rel[bt[0]][bt[1]]) > 2)))

    def dimA3(T, Wt, Rel_):
        ps = set()
        for U in out[T]:
            for V in out[U]:
                if Wt in out[V]:
                    ps.add((U, V))
        ps = sorted(ps)
        idx = {p: i for i, p in enumerate(ps)}
        rows = []
        for V in set(v for (u, v) in ps):
            for r in Rel_.get((T, V), []):
                row = {idx[(U, V)]: c for U, c in r.items() if (U, V) in idx}
                if row:
                    rows.append(row)
        for U in set(u for (u, v) in ps):
            for r in Rel_.get((U, Wt), []):
                row = {idx[(U, V)]: c for V, c in r.items() if (U, V) in idx}
                if row:
                    rows.append(row)
        rk = matrix(QQ, len(rows), len(ps), {(i, j): c for i, rw in enumerate(rows) for j, c in rw.items()},
                    sparse=True).rank() if rows else 0
        return len(ps) - rk

    # gauge: GF(2) cycle space of the bit equations  (bit = sum of the arrow variables of its two paths)
    aidx = {x: i for i, x in enumerate(arrows)}
    nb = len(bits)
    piv = {}
    cyc_support = 0
    for j, ((x, z), ri, y) in enumerate(bits):
        r = Rel[(x, z)][ri]
        y1 = [u for u in r if u != y][0] if len(r) == 2 else [u for u in Rel[(x, z)][0]][0]
        row = 0
        for e in (aidx[(x, y)], aidx[(y, z)], aidx[(x, y1)], aidx[(y1, z)]):
            row ^= (1 << e)
        row |= (1 << (len(arrows) + j))
        while True:
            m = row & ((1 << len(arrows)) - 1)
            if not m:
                cyc_support |= (row >> len(arrows))
                break
            hb = m.bit_length() - 1
            if hb in piv:
                row ^= piv[hb]
            else:
                piv[hb] = row
                break
    # bits in the support of some cycle are NOT gauge-trivial; the cycles found here generate the cycle space
    gauge_trivial = [not ((cyc_support >> j) & 1) for j in range(nb)]
    log("gauge-trivial bits (no cycle through them): %d of %d" % (sum(gauge_trivial), nb))
    order = list(range(nb))
    random.Random(1).shuffle(order)
    if nmax:
        order = order[:nmax]
    res = Counter()
    undetected = []
    for cnt, j in enumerate(order):
        (x, z), ri, y = bits[j]
        old = Rel[(x, z)][ri]
        new = dict(old)
        new[y] = -new[y]
        Rel2 = dict(Rel)
        Rel2[(x, z)] = list(Rel[(x, z)])
        Rel2[(x, z)][ri] = new
        aff = set((x, Wt) for Wt in out[z]) | set((T, z) for T in inn[x])
        det = False
        for (T, Wt) in aff:
            if dimA3(T, Wt, Rel2) != int(Cq[T, Wt, 3]):
                det = True
                break
        res[("gauge-trivial" if gauge_trivial[j] else "not gauge-trivial", "detected" if det else "undetected")] += 1
        if not det and not gauge_trivial[j]:
            undetected.append(bits[j])
        if (cnt + 1) % 500 == 0:
            log("   %d flips: %s" % (cnt + 1, dict(res)))
    log("single flips: %s" % dict(res))
    json.dump(dict(case=case, nbits=nb, tested=len(order), result={"%s/%s" % k: v for k, v in res.items()},
                   undetected=[[list(b[0]), b[1], b[2]] for b in undetected[:200]]),
              open(os.path.join(HERE, "31_data", "flip_%s.json" % case), "w"))


if __name__ == "__main__":
    main()
