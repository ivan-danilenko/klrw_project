"""
21 -- round 2, task (3): the minimal linear resolution of the cup as an explicit complex, exact over Q at parameters 1
(front 20 Lemma 1.1: equivalent to generic / Laurent parameters), every term saved with the Laurent monomial forced by its
multidegree, so the Laurent-ring version is read off.

    sage -python 21_minres.py 15_data/brane_A3_w2.json [--out 21_data/minres_A3_w2.json]

Uses 21_top.run(p = 0): exact idempotents of every state, types, isomorphisms c, c' (vectors in klrw bases).
Then: the brane in summand form (components g_i d g'_j); Gaussian elimination of every component that is an isomorphism
between summands of one type (pivot = coefficient of g_T in c_Y d c'_X); comparison maps G : min -> brane, F : brane -> min.
Checks (exact): d_min^2 = 0; G and F chain maps; G F = id; negative control (one component doubled).
"""
import os
import sys
import json
import importlib
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TOP = importlib.import_module("21_top")
log = TOP.log
from sage.all import QQ, matrix, vector  # noqa: E402


def main(path, out=None):
    R = TOP.run(path, p=0)
    Lx, types, summ, type_of, idem = R["Lx"], R["types"], R["summ"], R["type_of"], R["idem"]
    st_of, dq, h, comps, verts = R["st_of"], R["dq"], R["h"], R["comps"], R["verts"]
    F_ = Lx.F
    zero = lambda s, t, m: [F_(0)] * len(Lx.basis(s, t, m)[0])

    def mul(x, y, s, t, u, m1, m2):
        return Lx.mul(x, y, s, t, u, m1, m2)

    def add(x, y, c=1):
        return [a + c * b for a, b in zip(x, y)]
    # summands
    S = []
    for v in verts:
        for (i, T, a) in summ[v]:
            S.append(dict(v=v, i=i, T=T, s=st_of[v], q=dq[v], h=h[v]))
    sid = {(S[k]["v"], S[k]["i"]): k for k in range(len(S))}
    g = {k: idem[S[k]["s"]][S[k]["i"]] for k in range(len(S))}

    def deg(a, b):
        return S[a]["q"] - S[b]["q"]
    # brane in summand form
    D0 = defaultdict(dict)
    for (va, wb, x) in comps:
        s, t = st_of[va], st_of[wb]
        m = dq[va] - dq[wb]
        xv = Lx.vec(x, s, t, m)
        for (i, T, a) in summ[va]:
            y = mul(g[sid[(va, i)]], xv, s, s, t, 0, m)
            if not any(y):
                continue
            for (j, T2, a2) in summ[wb]:
                z = mul(y, g[sid[(wb, j)]], s, t, t, m, 0)
                if any(z):
                    D0[sid[(va, i)]][sid[(wb, j)]] = z
    log("brane in summand form: %d summands, %d non-zero components" % (len(S), sum(len(r) for r in D0.values())))
    D = {a: dict(r) for a, r in D0.items()}
    for a in range(len(S)):
        D.setdefault(a, {})

    def gcoef(T, z):
        sT, gT = types[T]
        for x, y in zip(z, gT):
            if y:
                lam = x / y
                break
        return lam if [lam * y for y in gT] == list(z) else None

    def pivot(Y, X):
        if S[Y]["T"] != S[X]["T"] or S[Y]["h"] != S[X]["h"] + 1 or X not in D[Y]:
            return None
        T = S[Y]["T"]
        sT = types[T][0]
        _, rY, cY, _ = type_of[(S[Y]["s"], S[Y]["i"])]
        _, rX, _, cpX = type_of[(S[X]["s"], S[X]["i"])]
        m = deg(Y, X)
        if rY + m - rX != 0:
            return None
        z = mul(mul(cY, D[Y][X], sT, S[Y]["s"], S[X]["s"], rY, m), cpX, sT, S[X]["s"], sT, rY + m, -rX)
        if not any(z):
            return None
        lam = gcoef(T, z)
        if not lam:
            return None
        u = mul(cpX, cY, S[X]["s"], sT, S[Y]["s"], -rX, rY)
        return [c / lam for c in u]                 # in (e_X A e_Y)_{-m}
    alive = set(range(len(S)))
    G = {a: {a: list(g[a])} for a in alive}        # rows: min summand -> brane summand
    Fm = {o: {o: list(g[o])} for o in alive}       # rows: brane summand -> current summand
    nelim, newiso, touched = 0, 0, 0
    pivots = []
    while True:
        piv = None
        for Y in sorted(alive):
            for X in sorted(D[Y]):
                if X in alive:
                    u = pivot(Y, X)
                    if u is not None:
                        piv = (Y, X, u)
                        break
            if piv:
                break
        if not piv:
            break
        Y, X, u = piv
        sY, sX = S[Y]["s"], S[X]["s"]
        chk = mul(D[Y][X], u, sY, sX, sY, deg(Y, X), -deg(Y, X))
        assert chk == list(g[Y]), "pivot inverse"
        ins = [a for a in alive if X in D[a] and a != Y]
        outs = [b for b in D[Y] if b in alive and b != X]
        for a in ins:
            sa = S[a]["s"]
            left = mul(D[a][X], u, sa, sX, sY, deg(a, X), -deg(Y, X))
            for b in outs:
                sb = S[b]["s"]
                corr = mul(left, D[Y][b], sa, sY, sb, deg(a, Y), deg(Y, b))
                if any(corr):
                    touched += 1
                    newv = add(D[a].get(b, zero(sa, sb, deg(a, b))), corr, -1)
                    if any(newv):
                        D[a][b] = newv
                    else:
                        D[a].pop(b, None)
            for o, el in G[Y].items():
                so = S[o]["s"]
                corr = mul(left, el, sa, sY, so, deg(a, Y), deg(Y, o))
                newv = add(G[a].get(o, zero(sa, so, deg(a, o))), corr, -1)
                if any(newv):
                    G[a][o] = newv
                else:
                    G[a].pop(o, None)
        for o in list(Fm):
            if X in Fm[o]:
                fx = Fm[o].pop(X)
                so = S[o]["s"]
                fu = mul(fx, u, so, sX, sY, deg(o, X), -deg(Y, X))
                for b in outs:
                    sb = S[b]["s"]
                    corr = mul(fu, D[Y][b], so, sY, sb, deg(o, Y), deg(Y, b))
                    newv = add(Fm[o].get(b, zero(so, sb, deg(o, b))), corr, -1)
                    if any(newv):
                        Fm[o][b] = newv
                    else:
                        Fm[o].pop(b, None)
            Fm[o].pop(Y, None)
        alive -= {Y, X}
        for a in alive:
            D[a].pop(Y, None)
            D[a].pop(X, None)
        G.pop(Y, None)
        G.pop(X, None)
        pivots.append((Y, X))
        nelim += 1
    Dm = {a: {b: x for b, x in D[a].items() if b in alive} for a in alive}
    ncomp = sum(len(r) for r in Dm.values())
    nnz = sum(sum(1 for c in x if c) for r in Dm.values() for x in r.values())
    log("eliminated %d pairs; correction products that were non-zero: %d" % (nelim, touched))
    log("minimal complex: %d summands, %d components (%d basis terms); brane: %d vertices, %d summands, %d components" % (
        len(alive), ncomp, nnz, len(verts), len(S), len(comps)))
    # zig-zag structure: did any elimination change a component that was later used as a pivot?
    piv_orig = sum(1 for (Y, X) in pivots if X in D0.get(Y, {}))
    cross = sum(1 for (Yi, Xi) in pivots for (Yj, Xj) in pivots if Yi != Yj and Xj in D0.get(Yi, {}))
    log("cross components Y_i -> X_j (i != j) between pivot pairs in the original brane: %d" % cross)
    from collections import Counter as _C
    log("pivot pairs by origin: %s" % dict(_C((S[Y]["v"][0] == S[X]["v"][0], len(S[Y]["v"][1]) - len(S[X]["v"][1])) for (Y, X) in pivots)))
    log("pivots that are original brane components (restricted to summands): %d of %d" % (piv_orig, nelim))

    def compose(M, N):
        out = defaultdict(dict)
        for a, row in M.items():
            for b, x in row.items():
                for c, y in N.get(b, {}).items():
                    z = mul(x, y, S[a]["s"], S[b]["s"], S[c]["s"], deg(a, b), deg(b, c))
                    out[a][c] = add(out[a][c], z) if c in out[a] else z
        return {a: {c: z for c, z in r.items() if any(z)} for a, r in out.items()}

    def eq(M, N):
        for a in set(M) | set(N):
            r1, r2 = M.get(a, {}), N.get(a, {})
            for c in set(r1) | set(r2):
                x, y = r1.get(c), r2.get(c)
                if (x is None and any(y)) or (y is None and any(x)) or (x is not None and y is not None and x != y):
                    return False
        return True
    sq = compose(Dm, Dm)
    log("CHECK d_min^2 = 0: %s" % (not any(any(any(z) for z in r.values()) for r in sq.values())))
    D0full = {a: r for a, r in D0.items()}
    log("CHECK d_brane^2 = 0 in summand form: %s" % (not any(any(any(z) for z in r.values()) for r in compose(D0full, D0full).values())))
    log("CHECK G chain map (d_min G = G d_brane): %s" % eq(compose(Dm, G), compose(G, D0full)))
    Fc = {o: {b: x for b, x in r.items() if b in alive} for o, r in Fm.items()}
    log("CHECK F chain map (d_brane F = F d_min): %s" % eq(compose(D0full, Fc), compose(Fc, Dm)))
    ident = {a: {a: list(g[a])} for a in alive}
    log("CHECK F after G = id (G F = id_min): %s" % eq(compose(G, Fc), ident))
    a0 = next(a for a in sorted(alive) if Dm[a])
    b0 = next(iter(sorted(Dm[a0])))
    Dp = {a: dict(r) for a, r in Dm.items()}
    Dp[a0][b0] = [2 * c for c in Dp[a0][b0]]
    sqp = compose(Dp, Dp)
    log("negative control (one component doubled): d^2 = 0: %s; G chain map: %s" % (
        not any(any(any(z) for z in r.values()) for r in sqp.values()), eq(compose(Dp, G), compose(G, D0full))))
    # counts by h and type
    byh = Counter(S[a]["h"] for a in alive)
    log("minimal summands by h: %s" % dict(sorted(byh.items())))
    if out:
        Kp = Lx.K
        names = [str(v) for v in Lx.D.gens()]
        pidx = [i for i, nm in enumerate(names) if not nm.startswith("x_")]
        # parameter degree matrix
        b0 = Kp.idempotent(S[0]["s"])
        ib = list(b0)[0][0]
        dvec = lambda gd: {str(k): QQ(v) for k, v in gd.monomial_coefficients().items()}
        cols = [dvec(Kp.term(ib, Lx.D.gens()[i]).degree()) for i in pidx]
        keys = sorted(set(k for c in cols for k in c))
        PM = matrix(QQ, [[c.get(k, 0) for c in cols] for k in keys])

        def mono_for(gd):
            dv = dvec(gd)
            rhs = vector(QQ, [dv.get(k, 0) for k in keys])
            sol = PM.solve_right(rhs)
            assert PM * sol == rhs and all(x.denominator() == 1 for x in sol), "multidegree not in the parameter lattice"
            return {names[i]: int(e) for i, e in zip(pidx, sol) if e}
        vdeg = R.get("deg") or {}

        def ser(vec, s, t, m, target):
            els = Lx.basis(s, t, m)[0]
            outl = []
            for c, el in zip(vec, els):
                if not c:
                    continue
                (b, cc), = list(el)
                dots = {names[i]: int(e) for i, e in enumerate(list(cc.dict())[0]) if e}
                outl.append(dict(right_state=" ".join(repr(z) for z in b.right_state()), word=list(b.word()), dots=dots,
                                 coeff=str(c), laurent=mono_for(target - el.degree())))
            return outl
        fulldeg = R["fulldeg"]
        zero_deg = Kp.idempotent(S[0]["s"]).degree() * 0
        data = dict(source=os.path.basename(path),
                    conventions="klrw: products first-then, dots at the source (left), element = coeff * laurent * dots * braid; "
                                "a component a -> b is right multiplication P_a -> P_b",
                    summands=[dict(id=a, envelope=S[a]["v"][0], vertex=sorted(S[a]["v"][1]), h=S[a]["h"], type=S[a]["T"],
                                   state=" ".join(repr(z) for z in S[a]["s"]),
                                   idempotent=ser(g[a], S[a]["s"], S[a]["s"], 0, zero_deg)) for a in sorted(alive)],
                    differential=[dict(src=a, tgt=b, element=ser(x, S[a]["s"], S[b]["s"], deg(a, b),
                                                                  fulldeg[S[a]["v"]] - fulldeg[S[b]["v"]]))
                                  for a in sorted(alive) for b, x in sorted(Dm[a].items())])
        json.dump(data, open(out, "w"), indent=0)
        log("saved %s (%d summands, %d components)" % (out, len(data["summands"]), len(data["differential"])))


if __name__ == "__main__":
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    main(sys.argv[1], out)
