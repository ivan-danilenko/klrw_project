"""
R23c (referee of 23 round 3, section 14.3) -- independent test of "B^! e_L = (+)_T IH(K_T) as quiver representations,
up to one scalar per arrow" for sl_4 omega_2.

Geometry: R23c_gkm.py (own plain-python model, one-parameter-subgroup localisation; either small resolution of the
Schubert divisors).  KLRW: the stored dump of 23_koszulrep.py (read by own code).  Comparison, all over GF(p):
  (1) dimension vectors, zero pattern and ranks of the 376 (arrow, degree) blocks;
  (2) cyclicity, checked at EVERY non-zero space (sum of the images of all incoming maps = the space);
  (3) candidate arrow scalars lambda from a path basis chosen in a random order (seed given), the integer exponent
      matrix E and its Smith form (sage) -> an explicit lambda in GF(p)^* if the elementary divisors are 1;
  (4) DIRECT certificate: with that lambda, solve the linear system  g_{t,h+1} R^K_a = lambda_a R^G_a g_{s,h}  for all
      blocks, g_{cover,0} = 1, for the vertex matrices g; report the dimension of the solution space and whether every
      g_{T,h} is invertible; re-verify every block equation with the solution;
  (5) the kernel lattice of E vs the trivial rescalings (vertex scalings and the degree scaling), index of the sublattice;
  (6) controls: geometry with resolution l vs W; KLRW of another seed; negative: wrong mu-maps (integration over a
      T-curve that is not the exceptional fibre), one block times 3.

    sage -python R23c_quivcheck.py DUMP.json [--res l|W] [--other DUMP2.json] [--seed S] [--neg]
"""
import sys
import os
import json
import random
from collections import defaultdict
from fractions import Fraction as Fr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R23c_gkm as GK  # noqa: E402
from sage.all import GF, ZZ, matrix, vector  # noqa: E402


def klrw_rep(D, F):
    """returns comps-matched (name) spaces dims and maps (src, tgt, h) -> matrix over F (rows target, cols source)"""
    N = {}
    for h, byT in D["K"].items():
        for T0, sols in byT.items():
            N[(int(T0), int(h))] = sols
    cover = int(D["cover"])
    N[(cover, 0)] = [None]
    dims = {k: len(v) for k, v in N.items()}
    maps = {}
    for (T0, h), sols in N.items():
        if h == 0:
            continue
        for r, v in enumerate(sols):
            for (a0, T1, li, i, c) in v:
                assert a0 == T0
                key = (T1, T0, h - 1)          # dual arrow T1 -> T0 on B^! e_c, raises h
                if key not in maps:
                    maps[key] = [[F(0)] * dims[(T1, h - 1)] for _ in range(dims[(T0, h)])]
                maps[key][r][i] += F(c)
    return cover, dims, {k: matrix(F, M) for k, M in maps.items()}


def to_F(M, F, nr, nc):
    return matrix(F, nr, nc, [F(x.numerator) / F(x.denominator) for r in M for x in r]) if nr and nc else matrix(F, nr, nc)


def geom_rep(res, F):
    comps, arrows, spaces, maps = GK.representation(res)
    mp = {}
    for (s, t, h), M in maps.items():
        mp[(s, t, h)] = to_F(M, F, spaces[(t, h + 1)], spaces[(s, h)])
    return comps, spaces, mp


def nonzero(maps):
    return {k for k, M in maps.items() if M != 0}


def cyclic(dims, maps, start, F):
    """every non-zero space other than the start is the sum of the images of the incoming maps"""
    bad = []
    inc = defaultdict(list)
    for (s, t, h), M in maps.items():
        inc[(t, h + 1)].append(M)
    for k, n in dims.items():
        if k == start or n == 0:
            continue
        Ms = [M for M in inc[k] if M.ncols()]
        if not Ms:
            bad.append(k)
            continue
        A = Ms[0]
        for M in Ms[1:]:
            A = A.augment(M)
        if A.rank() < n:
            bad.append(k)
    return bad


def structure(dims, mK, mG, F, start, rnd):
    """path basis in R^K, chosen in a random order; returns (basis, equations or None)"""
    adj = defaultdict(list)
    for (s, t, h) in mK:
        adj[(s, h)].append(t)
    bK = {start: [((), vector(F, [1]))]}
    bG = {start: [((), vector(F, [1]))]}
    hmax = max(h for (_, h) in dims)
    for h in range(hmax):
        layer = [k for k in list(bK) if k[1] == h]
        targets = sorted(set((t, h + 1) for k in layer for t in adj[k]), key=str)
        for tgt in targets:
            n = dims.get(tgt, 0)
            cand = []
            for k in layer:
                key = (k[0], tgt[0], h)
                if key in mK:
                    for (p, vK) in bK[k]:
                        cand.append((p + ((k[0], tgt[0]),), mK[key] * vK,
                                     (mG[key] * dict(bG[k])[p]) if key in mG else vector(F, n)))
            rnd.shuffle(cand)
            chosen, rows = [], []
            for (p, uK, uG) in cand:
                if matrix(F, rows + [uK]).rank() > len(rows):
                    rows.append(uK)
                    chosen.append((p, uK, uG))
                if len(rows) == n:
                    break
            assert len(rows) == n, ("not generated", tgt)
            bK[tgt] = [(p, u) for (p, u, _) in chosen]
            bG[tgt] = [(p, u) for (p, _, u) in chosen]
            if matrix(F, [u for (_, _, u) in chosen]).rank() < n:
                return bK, bG, None, "path basis dependent in R^G at %s" % (tgt,)
    eqs = []
    mism = 0
    for (s, t, h), MK in mK.items():
        if (s, h) not in bK or (t, h + 1) not in bK:
            continue
        BK = matrix(F, [u for (_, u) in bK[(t, h + 1)]]).transpose()
        BG = matrix(F, [u for (_, u) in bG[(t, h + 1)]]).transpose()
        MG = mG.get((s, t, h))
        for (p, vK) in bK[(s, h)]:
            vG = dict(bG[(s, h)])[p]
            cK = BK.solve_right(MK * vK)
            cG = BG.solve_right(MG * vG) if MG is not None else vector(F, BK.ncols())
            for j, (q, _) in enumerate(bK[(t, h + 1)]):
                if (cK[j] == 0) != (cG[j] == 0):
                    mism += 1
                elif cK[j] != 0:
                    eqs.append((p, (s, t), q, cK[j] / cG[j]))
    if mism:
        return bK, bG, None, "zero pattern of structure constants differs at %d places" % mism
    return bK, bG, eqs, "ok"


def solve_lambda(eqs, alist, F):
    """explicit lambda with prod_b lambda_b^{E_eb} = r_e, via the Smith form of E; None if impossible over GF(p)"""
    aidx = {a: i for i, a in enumerate(alist)}
    rows, rhs = [], []
    zero_bad = 0
    for (p, a, q, r) in eqs:
        v = [0] * len(alist)
        for b in p:
            v[aidx[b]] += 1
        v[aidx[a]] += 1
        for b in q:
            v[aidx[b]] -= 1
        if any(v):
            rows.append(v)
            rhs.append(r)
        elif r != 1:
            zero_bad += 1
    E = matrix(ZZ, rows)
    Dm, U, V = E.smith_form()          # Dm = U * E * V
    rk = E.rank()
    divs = [Dm[i, i] for i in range(rk)]
    pm1 = F.order() - 1

    def mpow(x, e):
        e = int(e) % pm1
        return x ** e
    # r' = r^U
    rp = []
    for i in range(U.nrows()):
        val = F(1)
        for e in range(U.ncols()):
            if U[i, e]:
                val *= mpow(rhs[e], U[i, e])
        rp.append(val)
    incons = sum(1 for i in range(rk, len(rp)) if rp[i] != 1)
    info = dict(n_eq=len(eqs), n_nontriv=len(rows), zero_exponent_failing=zero_bad, rank=rk,
                kernel_rank=len(rows) - rk, inconsistent=incons,
                elementary_divisors_gt1=[int(d) for d in divs if d != 1])
    if incons or zero_bad or any(d != 1 for d in divs):
        return None, info, E
    mu = [rp[i] for i in range(rk)] + [F(1)] * (len(alist) - rk)
    lam = {}
    for j, a in enumerate(alist):
        val = F(1)
        for i in range(len(alist)):
            if V[j, i]:
                val *= mpow(mu[i], V[j, i])
        lam[a] = val
    # verify the multiplicative system
    for v, r in zip(rows, rhs):
        val = F(1)
        for j, e in enumerate(v):
            if e:
                val *= mpow(lam[alist[j]], e)
        assert val == r
    return lam, info, E


def direct_certificate(dims, mK, mG, lam, F, start):
    """solve g_{t,h+1} R^K = lam R^G g_{s,h}, g_start = 1, linearly; return (dim of solution space, all invertible)"""
    keys = sorted([k for k, n in dims.items() if n], key=str)
    off = {}
    tot = 0
    for k in keys:
        off[k] = tot
        tot += dims[k] ** 2

    def var(k, i, j):
        return off[k] + i * dims[k] + j
    rows, rhs = [], []
    for (s, t, h), MK in mK.items():
        MG = mG.get((s, t, h), matrix(F, dims[(t, h + 1)], dims[(s, h)]))
        ks, kt = (s, h), (t, h + 1)
        ns, nt = dims[ks], dims[kt]
        la = lam[(s, t)]
        for i in range(nt):
            for j in range(ns):
                row = defaultdict(lambda: F(0))
                # (g_t MK)_{ij} = sum_k g_t[i,k] MK[k,j]
                for k in range(nt):
                    if MK[k, j]:
                        row[var(kt, i, k)] += MK[k, j]
                # - lam (MG g_s)_{ij} = - lam sum_k MG[i,k] g_s[k,j]
                for k in range(ns):
                    if MG[i, k]:
                        row[var(ks, k, j)] -= la * MG[i, k]
                rows.append(dict(row))
                rhs.append(F(0))
    # normalisation
    rows.append({var(start, 0, 0): F(1)})
    rhs.append(F(1))
    A = matrix(F, len(rows), tot, {(r, c): v for r, row in enumerate(rows) for c, v in row.items() if v}, sparse=True)
    b = vector(F, rhs)
    x = A.solve_right(b)
    kerdim = A.right_kernel().dimension()
    inv = True
    g = {}
    for k in keys:
        n = dims[k]
        Mg = matrix(F, n, n, [x[var(k, i, j)] for i in range(n) for j in range(n)])
        g[k] = Mg
        if not Mg.is_invertible():
            inv = False
    # re-verify every block
    bad = 0
    for (s, t, h), MK in mK.items():
        MG = mG.get((s, t, h), matrix(F, dims[(t, h + 1)], dims[(s, h)]))
        if g[(t, h + 1)] * MK != lam[(s, t)] * MG * g[(s, h)]:
            bad += 1
    for (s, t, h), MG in mG.items():
        if (s, t, h) not in mK and MG != 0:
            bad += 1
    return kerdim, inv, bad


def trivial_rescalings(alist, E, comps_names):
    """vertex scalings mu_t/mu_s and the degree scaling c: rank of their span and index in ker(E) (saturation)"""
    vecs = []
    for n in comps_names:
        v = [0] * len(alist)
        for j, (s, t) in enumerate(alist):
            if t == n:
                v[j] += 1
            if s == n:
                v[j] -= 1
        vecs.append(v)
    vecs.append([1] * len(alist))
    Tm = matrix(ZZ, vecs)
    in_kernel = (E * Tm.transpose()).is_zero()
    K = E.right_kernel_matrix()
    rT = Tm.rank()
    # index of span(T) in ker E (both rank rT if equal): compare elementary divisors of T expressed in a kernel basis
    sol = K.transpose().solve_right(Tm.transpose())     # coordinates of T's rows in the kernel basis
    el = [d for d in sol.transpose().elementary_divisors() if d != 0]
    index = 1
    for d in el:
        index *= d
    return dict(trivial_in_kernel=bool(in_kernel), rank_trivial=int(rT), rank_kernel=int(K.nrows()),
                index=int(index))


def compare(tag, cover, dims, mK, mG, F, rnd, comps_names, out):
    alist = sorted(set((s, t) for (s, t, h) in list(mK) + list(mG)), key=str)
    nzK, nzG = nonzero(mK), nonzero(mG)
    rank_eq = sum(1 for k in nzK | nzG if (mK[k].rank() if k in mK else 0) == (mG[k].rank() if k in mG else 0))
    cycK = cyclic(dims, mK, (cover, 0), F)
    cycG = cyclic(dims, mG, (cover, 0), F)
    bK, bG, eqs, msg = structure(dims, mK, mG, F, (cover, 0), rnd)
    res = dict(tag=tag, blocks_K=len(nzK), blocks_G=len(nzG), common=len(nzK & nzG), equal_rank=rank_eq,
               not_cyclic_K=cycK[:5], not_cyclic_G=cycG[:5], arrows=len(alist), path_basis=msg)
    if eqs is not None:
        lam, info, E = solve_lambda(eqs, alist, F)
        res.update(info)
        if lam is not None:
            kd, inv, bad = direct_certificate(dims, mK, mG, lam, F, (cover, 0))
            res.update(direct_kernel_dim=int(kd), direct_all_invertible=inv, direct_failing_blocks=bad,
                       ISOMORPHIC=(kd == 0 and inv and bad == 0 and not cycK and not cycG))
            res.update(trivial_rescalings(alist, E, comps_names))
            nontriv = sum(1 for a in alist if lam[a] != 1)
            res.update(lambda_not_one=nontriv)
        else:
            res.update(ISOMORPHIC=False)
    else:
        res.update(ISOMORPHIC=False)
    out.append(res)
    print(json.dumps(res, default=str))
    sys.stdout.flush()
    return res


def main():
    a = sys.argv[1:]
    dump = a[0]
    res = a[a.index("--res") + 1] if "--res" in a else "l"
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 1
    rnd = random.Random(seed)
    D = json.load(open(dump))
    p = int(D["p"])
    F = GF(p)
    print("dump %s: p = %d, seed %s; geometry resolution %s; path-basis order seed %d" % (dump, p, D["seed"], res, seed))
    comps, spaces, mG = geom_rep(res, F)
    # match types
    tmap = {}
    for T, info in D["types"].items():
        fs = set(info["fixed"])
        c = [n for n, cc in comps.items() if cc["fixed"] == fs]
        assert len(c) == 1, (T, fs, c)
        tmap[int(T)] = c[0]
    assert len(set(tmap.values())) == 34
    cover, dimsT, mKT = klrw_rep(D, F)
    dims = {(tmap[T], h): n for (T, h), n in dimsT.items()}
    mK = {(tmap[s], tmap[t], h): M for (s, t, h), M in mKT.items()}
    print("dimension vectors equal: %s (KLRW %d spaces, total %d; geometry %d, total %d); cover = %s" % (
        dims == spaces, len(dims), sum(dims.values()), len(spaces), sum(spaces.values()), tmap[cover]))
    assert dims == spaces
    out = []
    names = sorted(comps)
    compare("geometry(%s) vs KLRW" % res, tmap[cover], dims, mK, mG, F, rnd, names, out)
    if "--other-res" in a:
        other = "W" if res == "l" else "l"
        _, _, mG2 = geom_rep(other, F)
        compare("geometry(%s) vs KLRW" % other, tmap[cover], dims, mK, mG2, F, rnd, names, out)
        compare("geometry(%s) vs geometry(%s)" % (other, res), tmap[cover], dims, mG2, mG, F, rnd, names, out)
    if "--neg" in a:
        # negative control 1: wrong mu-maps -- integrate over / push forward a T-curve of Dt_ab that is not the fibre
        comps_l, arrows_l, spaces_l, maps_l = GK.representation("l")
        mGw = dict(mG) if res == "l" else None
        if res == "l":
            for nD in ["D12"]:
                Dt = comps_l[nD]["var"]
                aa, bb = int(nD[1]), int(nD[2])
                z = [x for x in range(1, 5) if x not in (aa, bb)][0]
                # the curve {(e_a, V) : e_a in V subset C^{abz}}: points (a, ab), (a, az), weight t_z - t_b at (a, ab)
                Epts = [(aa, GK.lab({aa, bb})), (aa, GK.lab({aa, z}))]
                Etw = {Epts[0]: [GK.wt(bb, z)], Epts[1]: [GK.wt(z, bb)]}
                E2 = GK.Var("E2", Epts, Etw, [(1, {q: Fr(i) for i, q in enumerate(Epts)})])
                GK.check_sub(E2, Dt, {q: q for q in Epts})
                Pt = comps_l["p" + GK.lab({aa, bb})]["var"]
                nP = "p" + GK.lab({aa, bb})
                c2 = {q: GK.lab({aa, bb}) for q in Epts}
                resm = [Pt.coords(0, GK.push(c2, E2, Pt, GK.pull({q: q for q in Epts}, E2, Dt, rep))) for rep in Dt.reps[1]]
                gys = Dt.coords(2, GK.push({q: q for q in Epts}, E2, Dt, GK.pull(c2, E2, Pt, [Fr(1)])))
                mGw[(nD, nP, 3)] = to_F([[resm[j][0] for j in range(len(resm))]], F, 1, 2)
                mGw[(nP, nD, 4)] = to_F([[x] for x in gys], F, 2, 1)
            compare("NEGATIVE: geometry(l) with wrong mu-maps at D12 (curve {e_1 in V in C^123} instead of the fibre)",
                    tmap[cover], dims, mK, mGw, F, rnd, names, out)
        # negative control 2: one 2x2 block times 3 in one degree
        k2 = sorted([k for k in mG if mG[k].nrows() == 2 and mG[k].ncols() == 2 and mG[k] != 0], key=str)[0]
        mG3 = dict(mG)
        mG3[k2] = F(3) * mG[k2]
        compare("NEGATIVE: geometry(%s) with block %s times 3" % (res, k2), tmap[cover], dims, mK, mG3, F, rnd,
                names, out)
        # negative control 3: one 2x2 block replaced by its transpose-like row swap (same rank, same zero pattern?)
        mG4 = dict(mG)
        M = mG[k2]
        mG4[k2] = matrix(F, [M.row(1), M.row(0)]) if M.row(0) != M.row(1) else M + matrix(F, [[0, 1], [0, 0]])
        compare("NEGATIVE: geometry(%s) with the rows of block %s swapped" % (res, k2), tmap[cover], dims, mK, mG4, F,
                rnd, names, out)
    if "--other" in a:
        D2 = json.load(open(a[a.index("--other") + 1]))
        F2 = GF(int(D2["p"]))
        _, _, mGo = geom_rep(res, F2)
        tm2 = {}
        for T, info in D2["types"].items():
            fs = set(info["fixed"])
            tm2[int(T)] = [n for n, cc in comps.items() if cc["fixed"] == fs][0]
        cov2, d2, mk2 = klrw_rep(D2, F2)
        dd2 = {(tm2[T], h): n for (T, h), n in d2.items()}
        mm2 = {(tm2[s], tm2[t], h): M for (s, t, h), M in mk2.items()}
        assert dd2 == spaces
        compare("geometry(%s) vs KLRW of the other dump (p = %s, seed %s)" % (res, D2["p"], D2["seed"]), tm2[cov2], dd2,
                mm2, mGo, F2, rnd, names, out)


if __name__ == "__main__":
    main()
