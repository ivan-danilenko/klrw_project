"""
23, round 5 -- CANONICAL normalisation of the geometric arrow maps of 23_ihmod.py for the divisor pairs.

23_ihmod.py takes for every arrow (K -> K', raising h by one) a generator of the one-dimensional Hom^1_Z(IH_T(K), IH_T(K'))
with an arbitrary scalar (echelon normalisation of a kernel vector).  Here the modules and generators are rebuilt with the
functions of 23_ihmod.py (imported, unchanged) and, for the divisor pairs, the scalar is fixed geometrically and
basis-independently, by localisation at the T-fixed points (GKM vectors of the generators are known):
  * restriction (K' a divisor in K, polynomial degree delta = 0):  phi(1_K) = 1_{K'}  (unit = all-ones GKM vector);
  * Gysin (K a divisor in K', delta = 1):  phi(1_K) = [K], the equivariant class of the divisor: at a fixed point y of the
    resolution Y~' over a fixed point x of K at which Y~' -> K' and Y~ -> K are local isomorphisms (one point over x in
    each) and K is smooth, [K]_y = the normal weight = the tangent weight of Y~' at y that is not a tangent weight of
    Y~ at its point over x (complex orientation).  Checked: phi(1_K)_y is a multiple of that weight at every such x, with
    the same factor, and phi(1_K) vanishes at the points over fixed points outside K.
  * the mu-pairs (codimension jump 3 or 5) keep the 23_ihmod normalisation (marked 'mu', not canonical).
Output 23_data/ihcanon_CASE.json in the format of 23_data/ihmod_CASE.json ('maps' = reduced maps of the normalised
generators, keys 'src->tgt@h'), plus 'kind' and the factor per arrow.

    sage -python 23_canon.py A 4|D 4|A 5     (sl_4 omega_2, D_4 omega_1, sl_5 omega_2)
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
IH = importlib.import_module("23_ihmod")
from sage.all import matrix  # noqa: E402

log = IH.log
CASE = {("A", 4): "A3_w2", ("D", 4): "D4_w1", ("A", 5): "A4_w2"}


def main():
    typ, n = sys.argv[1], int(sys.argv[2])
    case = CASE[(typ, n)]
    p = IH.P_DEFAULT
    rnd = random.Random(7)
    if typ == "A":
        ctx, tw, zf, zdeg = IH.setup_A(n, p)
        comps = IH.components_A(n)
    else:
        ctx, chi, zf, zdeg = IH.setup_D(n, p)
        comps = IH.components_D(n)
    zf, zdeg = zf[:1], zdeg[:1]
    cn = {c["name"]: c for c in comps}

    def tw_true(Y, y, w, y2):
        """oriented tangent weight at y towards y2: for an edge whose image is a T-curve of X, the weight of that curve at
        proj(y) (type D: chi(proj y2) - chi(proj y); the base edges of the |B| = 2 rulings in 23_ihmod carry the same
        weight at both ends, which is irrelevant for the GKM congruences but not for orientations); fibre edges as given"""
        if typ == "D" and Y.proj[y2] != Y.proj[y]:
            return chi(Y.proj[y2]) - chi(Y.proj[y])
        return w
    mods, Ys = {}, {}
    t1 = time.time()
    for c in comps:
        Y = IH.resolution_A(ctx, tw, c["blocks"], c["name"]) if typ == "A" else \
            IH.resolution_D(ctx, chi, c["F"], c["H"], c["blocks"], c["name"])
        Mo = IH.module_from_gkm(Y, zf, zdeg)
        Mo._z = zf
        if not c["small"]:
            e = IH.ih_summand(Mo, zdeg, rnd)
            Mo = IH.image_module(Mo, e, zdeg, c["name"])
        assert Mo.betti() == c["ip"]
        mods[c["name"]] = Mo
        Ys[c["name"]] = Y
    log("%s: %d modules built [%.0fs]" % (case, len(mods), time.time() - t1))
    G = json.load(open(os.path.join(HERE, "23_data", "ihmod_%s.json" % case)))
    pairs = sorted(set(tuple(k.split("@")[0].split("->")) for k in G["maps"]))
    log("arrows (from 23_data/ihmod_%s.json): %d" % (case, len(pairs)))
    F = ctx.F
    out_maps, kind, factor = {}, {}, {}
    stats = Counter()
    bad = []
    for i, (s, tg) in enumerate(pairs):
        dc = cn[tg]["codim"] - cn[s]["codim"]
        delta = (cn[s]["codim"] - cn[tg]["codim"] + 1) // 2
        B = IH.hom(mods[s], mods[tg], delta, zdeg)
        assert len(B) == 1, (s, tg, len(B))
        Fm = B[0]
        M, N = mods[s], mods[tg]
        # phi(1_M) as a GKM vector of N: unit generator = index 0 (degree 0, all-ones vector)
        assert M.deg[0] == 0 and all(f == 1 for f in M.vec[0]), (s, "unit")
        u = [sum(Fm.get((l, 0), ctx.R(0)) * N.vec[l][q] for l in range(len(N.deg))) for q in range(len(N.pts))]
        fac = None
        if dc == 1 and delta == 0:
            kind[(s, tg)] = "restriction"
            vals = set(u)
            if len(vals) == 1 and list(vals)[0] != 0:
                fac = list(vals)[0]
            else:
                bad.append((s, tg, "restriction not a multiple of 1", list(vals)[:3]))
        elif dc == -1 and delta == 1:
            kind[(s, tg)] = "gysin"
            YM, YN = Ys[s], Ys[tg]
            over_M, over_N = defaultdict(list), defaultdict(list)
            for y in YM.pts:
                over_M[YM.proj[y]].append(y)
            for y in YN.pts:
                over_N[YN.proj[y]].append(y)
            fs = set()
            nz_out = 0
            for q, y in enumerate(YN.pts):
                x = YN.proj[y]
                if x not in over_M:
                    nz_out += 1 if u[q] != 0 else 0
                    continue
                if len(over_N[x]) != 1 or len(over_M[x]) != 1:
                    continue
                WN = [tw_true(YN, y, w, y2) for (w, y2) in YN.edges[y]]
                WM = [tw_true(YM, over_M[x][0], w, y2) for (w, y2) in YM.edges[over_M[x][0]]]
                rest = list(WN)
                okk = True
                for w in WM:
                    if w in rest:
                        rest.remove(w)
                    else:
                        okk = False
                if not okk or len(rest) != 1:
                    continue
                w = rest[0]
                # u[q] = f * w ?
                if u[q] == 0:
                    fs.add(0)
                    continue
                qq, rr = u[q].quo_rem(w)
                if rr != 0 or qq.degree() > 0:
                    fs.add("not proportional")
                else:
                    fs.add(qq.constant_coefficient())
            if nz_out:
                bad.append((s, tg, "Gysin image non-zero outside K", nz_out))
            fs.discard(0)
            if len(fs) == 1 and not isinstance(list(fs)[0], str):
                fac = list(fs)[0]
            else:
                bad.append((s, tg, "Gysin factor", list(fs)[:3]))
        else:
            kind[(s, tg)] = "mu"
            fac = F(1)
        stats[(kind[(s, tg)], fac is not None)] += 1
        if fac is None:
            fac = F(1)
            kind[(s, tg)] += "?"
        factor[(s, tg)] = fac
        for d, Mm in IH.reduce0(M, N, {k: v / fac for k, v in Fm.items()}, delta).items():
            out_maps["%s->%s@%d" % (s, tg, cn[s]["codim"] + 2 * d)] = [[int(x) for x in row] for row in Mm.rows()]
        if (i + 1) % 200 == 0:
            log("   %d / %d arrows [%.0fs]" % (i + 1, len(pairs), time.time() - t1))
    log("normalised: %s; problems %d %s" % (dict(stats), len(bad), bad[:6]))
    json.dump(dict(case=case, p=p, maps=out_maps, kind={"%s->%s" % k: v for k, v in kind.items()},
                   factor={"%s->%s" % k: int(v) for k, v in factor.items()}),
              open(os.path.join(HERE, "23_data", "ihcanon_%s.json" % case), "w"))
    log("written 23_data/ihcanon_%s.json [%.0fs]" % (case, time.time() - t1))


if __name__ == "__main__":
    main()
