"""
R23d (referee of 23, round 4, sections 16.3 / 16.5) -- what does the relation test "R^perp(B^!) = geometric Yoneda
relations" add to the module isomorphism B^! e_L ~ (+) IH(K_T) (up to arrow scalars)?

    sage -python R23d_relcheck.py A 4|D 4|A 5 DUMP [--p P]

For every pair (T1, T3) joined by paths of length 2 (path coordinates xi_p), four subspaces of the path space:
  Rperp  : the quadratic relations of B^! (orthogonal complement of the KLRW relations R of B; from the dump),
  annK   : the paths combinations acting by zero on the cover's column N = K e_c (peeling two letters, all h; from the
           dump; KLRW only),
  kerRep : combinations whose NON-equivariant geometric composite IH(K_T3) -> IH(K_T1) vanishes (no lambda),
  kerGeo : combinations whose EQUIVARIANT composite in Hom_Z vanishes modulo S_1 id (diagonal) -- 23's test (no lambda).
Always Rperp <= annK and kerGeo <= kerRep.  The module isomorphism (claim 2) gives annK = lambda.kerRep.  So if
Rperp = annK (faithfulness of the cover column in degree 2, a KLRW-internal statement) and kerGeo = kerRep (a geometric
statement) on every pair, then 23's relation test (Rperp = lambda.kerGeo) is a CONSEQUENCE of the module isomorphism.
Modules and Hom generators from 23_ihmod (imported); only the arrows are computed.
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
from sage.all import matrix  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def main():
    a = sys.argv[1:]
    typ, n, dump = a[0], int(a[1]), a[2]
    p = int(a[a.index("--p") + 1]) if "--p" in a else 8388287
    IM = importlib.import_module("23_ihmod")
    D = json.load(open(dump))
    assert int(D["p"]) == p
    rnd = random.Random(7)
    if typ == "A":
        ctx, tw, zf, zdeg = IM.setup_A(n, p)
        comps = IM.components_A(n)
    else:
        ctx, chi, zf, zdeg = IM.setup_D(n, p)
        comps = IM.components_D(n)
    zf, zdeg = zf[:1], zdeg[:1]
    F = ctx.F
    byk = defaultdict(list)
    for c in comps:
        byk[(tuple(c["fixed"]), c["codim"], tuple(c["ip"]))].append(c["name"])
    tmap = {}
    for T, info in D["types"].items():
        cand = byk[(tuple(sorted(info["fixed"])), info["ext"][0], tuple(info["ext"][1]))]
        assert len(cand) == 1
        tmap[int(T)] = cand[0]
    cn = {c["name"]: c for c in comps}
    mods = {}
    for c in comps:
        Y = IM.resolution_A(ctx, tw, c["blocks"], c["name"]) if typ == "A" else IM.resolution_D(ctx, chi, c["F"], c["H"], c["blocks"], c["name"])
        Mo = IM.module_from_gkm(Y, zf, zdeg)
        Mo._z = zf
        if not c["small"]:
            e = IM.ih_summand(Mo, zdeg, rnd)
            Mo = IM.image_module(Mo, e, zdeg, c["name"])
        mods[c["name"]] = Mo
    log("%s %d: %d modules (23_ihmod) [%.0fs]" % (typ, n, len(mods), time.time() - T0))
    kpairs = set((tmap[T2], tmap[T1]) for (T1, T2, i) in D["letters"])
    homgen = {}
    for (s, t) in sorted(kpairs):
        delta = (cn[s]["codim"] - cn[t]["codim"] + 1) // 2
        B = IM.hom(mods[s], mods[t], delta, zdeg)
        assert len(B) == 1, (s, t, len(B))
        homgen[(s, t)] = B[0]
    log("Hom^1_Z generators for the %d arrows [%.0fs]" % (len(kpairs), time.time() - T0))
    # Koszul module N at the cover: K[h][T] = list of vectors {(letter, j): c}
    Kd = {}
    for h, byT in D["K"].items():
        for T, sols in byT.items():
            Kd[(int(T), int(h))] = [{((int(x[0]), int(x[1]), int(x[2])), int(x[3])): int(x[4]) for x in v} for v in sols]
    tot = Counter()
    examples = defaultdict(list)
    for key, paths in D["paths"].items():
        T1, T3 = [int(x) for x in key.split(",")]
        P = [tuple(int(y) for y in x) for x in paths]
        pid = {pp: i for i, pp in enumerate(P)}
        Rrows = []
        for r in D["R"].get(key, []):
            v = [F(0)] * len(P)
            for term in r:
                v[pid[tuple(term[:6])]] += F(term[6])
            Rrows.append(v)
        Rperp = (matrix(F, Rrows) if Rrows else matrix(F, 0, len(P))).right_kernel()
        # annK: peel two letters, all h
        cols = defaultdict(dict)     # coordinate -> {path index: value}
        for (T, h), sols in Kd.items():
            if T != T1 or h < 2:
                continue
            for r, v in enumerate(sols):
                for ((l1, j), c) in v.items():
                    T2 = l1[1]
                    prev = Kd.get((T2, h - 1), [])
                    if not prev:
                        continue
                    for ((l2, j2), c2) in prev[j].items():
                        if l2[1] != T3:
                            continue
                        pp = tuple(l1) + tuple(l2)
                        if pp not in pid:
                            continue
                        k = (h, r, j2)
                        cols[k][pid[pp]] = cols[k].get(pid[pp], F(0)) + F(c) * F(c2)
        if cols:
            Mk = matrix(F, len(P), len(cols))
            for ci, (k, dct) in enumerate(cols.items()):
                for i, x in dct.items():
                    Mk[i, ci] += x
            annK = Mk.left_kernel()
        else:
            annK = matrix(F, 0, len(P)).right_kernel()
        # geometric composites (no lambda)
        s1, s3 = tmap[T1], tmap[T3]
        n1, n3 = len(mods[s1].deg), len(mods[s3].deg)
        geo, rep = [], []
        for pp in P:
            s2 = tmap[pp[1]]
            n2 = len(mods[s2].deg)
            A_ = IM.tomat(ctx, homgen[(s2, s1)], n1, n2)
            B_ = IM.tomat(ctx, homgen[(s3, s2)], n2, n3)
            Cm = A_ * B_
            geo.append(IM.flat_comp(ctx, Cm))
            rep.append({(l, k): Cm[l, k].constant_coefficient() for l in range(n1) for k in range(n3)
                        if Cm[l, k] != 0 and Cm[l, k].constant_coefficient() != 0})
        extra = [IM.flat_comp(ctx, ti * matrix.identity(ctx.R, n1)) for ti in ctx.t] if T1 == T3 else []

        def kernel_paths(vecs, extra_):
            keys = sorted(set(k for c in vecs + extra_ for k in c), key=str)
            if not keys:
                return matrix(F, len(P), 0).left_kernel() if False else matrix(F, 0, len(P)).right_kernel()
            kid = {k: i for i, k in enumerate(keys)}
            Mt = matrix(F, len(keys), len(vecs) + len(extra_), sparse=True)
            for j, c in enumerate(vecs + extra_):
                for k, x in c.items():
                    Mt[kid[k], j] = x
            ker = Mt.right_kernel().basis()
            return (matrix(F, [list(v[:len(P)]) for v in ker]) if ker else matrix(F, 0, len(P))).row_space()
        kerGeo = kernel_paths(geo, extra)
        kerRep = kernel_paths(rep, [])
        tot["pairs"] += 1
        tot["Rperp<=annK"] += 1 if Rperp.is_subspace(annK) else 0
        tot["Rperp=annK"] += 1 if Rperp == annK else 0
        tot["kerGeo<=kerRep"] += 1 if kerGeo.is_subspace(kerRep) else 0
        tot["kerGeo=kerRep"] += 1 if kerGeo == kerRep else 0
        tot["dim Rperp"] += Rperp.dimension()
        tot["dim annK"] += annK.dimension()
        tot["dim kerGeo"] += kerGeo.dimension()
        tot["dim kerRep"] += kerRep.dimension()
        tot["dimRperp=dimkerGeo"] += 1 if Rperp.dimension() == kerGeo.dimension() else 0
        if "--ext2" in a:
            # surjectivity in degree 2 inside the model: Ext^2_model = Hom_Z^{h=2} / (S_1 Hom_Z^{h=0} + S_2 Hom_Z^{h=-2})
            # against dim B^!_2(T1, T3) = #paths - dim Rperp; and Hom_Z^{h=0}, Hom_Z^{h=-2} (expected: Q id resp. 0)
            c3, c1 = cn[s3]["codim"], cn[s1]["codim"]
            dims = {}
            for k in (-2, 0, 2):
                if (c3 - c1 + k) % 2:
                    dims[k] = 0
                    continue
                dl = (c3 - c1 + k) // 2
                dims[k] = len(IM.hom(mods[s3], mods[s1], dl, zdeg)) if dl >= 0 else 0
            exp0 = 1 if s1 == s3 else 0
            if dims[0] == exp0 and dims[-2] == 0:
                ext2 = dims[2] - (len(ctx.t) if s1 == s3 else 0)
                tot["ext2 ok form"] += 1
                b2 = len(P) - Rperp.dimension()
                tot["ext2 = B!_2"] += 1 if ext2 == b2 else 0
                if ext2 != b2:
                    examples["ext2"].append((s1, s3, ext2, b2))
            else:
                examples["hom0"].append((s1, s3, dims[0], dims[-2]))
        if Rperp != annK:
            examples["annK"].append((s1, s3, len(P), Rperp.dimension(), annK.dimension()))
        if kerGeo != kerRep:
            examples["rep"].append((s1, s3, len(P), kerGeo.dimension(), kerRep.dimension()))
    log("pairs (T1, T3): %d" % tot["pairs"])
    log("KLRW-internal: Rperp <= annK on %d, Rperp = annK on %d; total dims Rperp %d, annK %d" % (
        tot["Rperp<=annK"], tot["Rperp=annK"], tot["dim Rperp"], tot["dim annK"]))
    log("geometric-internal: kerGeo <= kerRep on %d, kerGeo = kerRep on %d; total dims kerGeo %d, kerRep %d" % (
        tot["kerGeo<=kerRep"], tot["kerGeo=kerRep"], tot["dim kerGeo"], tot["dim kerRep"]))
    log("dim Rperp = dim kerGeo on %d pairs" % tot["dimRperp=dimkerGeo"])
    log("pairs where the cover column is not faithful in degree 2 (T1, T3, #paths, dim Rperp, dim annK): %d %s" % (
        len(examples["annK"]), examples["annK"][:8]))
    log("pairs where the equivariant composites have fewer relations (T1, T3, #paths, dim kerGeo, dim kerRep): %d %s" % (
        len(examples["rep"]), examples["rep"][:8]))
    if "--ext2" in a:
        log("Ext^2 in the model (Hom_Z^{h=2} mod S_1 Hom^{h=0} + S_2 Hom^{h=-2}): pairs with Hom^{h=0} = (Q id or 0) and "
            "Hom^{h=-2} = 0: %d of %d (exceptions %s); dim Ext^2_model = dim B^!_2 = #paths - dim Rperp on %d (exceptions %s)" % (
                tot["ext2 ok form"], tot["pairs"], examples["hom0"][:6], tot["ext2 = B!_2"], examples["ext2"][:6]))
    if "--ext2-all" in a:
        # pairs WITHOUT a path of length 2: Ext^2_model should vanish (B^!_2 = 0 there); also Hom^{h=0} = Q id / 0
        withp = set()
        for key in D["paths"]:
            T1, T3 = [int(x) for x in key.split(",")]
            withp.add((tmap[T1], tmap[T3]))
        bad2, bad0, npairs = [], [], 0
        for c1 in comps:
            for c3 in comps:
                s1, s3 = c1["name"], c3["name"]
                if (s1, s3) in withp or (c3["codim"] - c1["codim"]) % 2:
                    continue
                npairs += 1
                dims = {}
                for k in (-2, 0, 2):
                    dl = (c3["codim"] - c1["codim"] + k) // 2
                    dims[k] = len(IM.hom(mods[s3], mods[s1], dl, zdeg)) if dl >= 0 else 0
                if dims[0] != (1 if s1 == s3 else 0) or dims[-2]:
                    bad0.append((s1, s3, dims[0], dims[-2]))
                ext2 = dims[2] - (len(ctx.t) if s1 == s3 else 0)
                if ext2:
                    bad2.append((s1, s3, ext2))
        log("pairs WITHOUT length-2 paths (same codim parity): %d; Hom^{h=0} != (Q id / 0) or Hom^{h=-2} != 0: %d %s; "
            "Ext^2_model != 0: %d %s" % (npairs, len(bad0), bad0[:6], len(bad2), bad2[:6]))
    verdict = tot["Rperp=annK"] == tot["pairs"] and tot["kerGeo=kerRep"] == tot["pairs"]
    log("=> the relation test is implied by the module isomorphism on every pair: %s" % verdict)
    log("done [%.0fs]" % (time.time() - T0))


if __name__ == "__main__":
    main()
