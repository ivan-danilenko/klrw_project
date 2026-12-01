"""
31 -- Stage 3: are the signs of R determined, up to gauge, by the degree-3 numbers dim A_3(T, W) = [q^3]C'_{TW}?

Setting: R rebuilt as in 31_flip.py (true relations; the diagonal relations kept as computed).  A sign assignment is a
vector x in GF(2)^{bits} (x_b = 1: bit b flipped relative to the true R).  For every pair (T, W) joined by 3-paths whose
degree-3 relations involve at most --maxbits sign bits: all 2^|bits| assignments of those bits are tried, and
S_TW = {x : dim A_3(T, W) = [q^3]C'_{TW}} is recorded.  If every S_TW is a linear subspace (checked), the global solution
set of the degree-3 constraints is the linear space  X = {x : x|_{bits(T,W)} in S_TW for all (T, W)}, computed by GF(2)
elimination.  The gauge that keeps the 2-cycles (flip alpha_{TU} and alpha_{UT} together) maps into X; its image G is
computed.  If dim X = dim G, the degree-3 numbers (= the Cartan matrix up to q^3) determine all off-diagonal signs of R
up to gauge, GIVEN the diagonal relations.

    sage -python 31_signsolve.py CASE [--maxbits 12]
"""
import os
import sys
import json
import time
import importlib
from itertools import product
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sage.all import QQ, matrix, GF  # noqa: E402

REL = importlib.import_module("31_rel")
CUB = importlib.import_module("31_cubic")
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def build(case):
    """true relations in the explicit form of Observation 31.1, and the sign bits"""
    P0, prods = REL.load_parts(case)
    arrows = sorted(tuple(x) for x in P0["arrows"])
    V1 = {k: REL.at1(REL.lvec(t)) for k, t in prods.items()}
    del prods
    mids = defaultdict(list)
    for (x, y, z) in V1:
        mids[(x, z)].append(y)
    Rel, bits = {}, []
    for (x, z), ms in mids.items():
        vecs = [V1[(x, y, z)] for y in ms]
        if x == z:
            keys = sorted(set(k for v in vecs for k in v))
            ki = {k: i for i, k in enumerate(keys)}
            M = matrix(QQ, len(vecs), len(keys), {(r, ki[k]): c for r, v in enumerate(vecs) for k, c in v.items()},
                       sparse=True)
            Rel[(x, z)] = [{ms[i]: c for i, c in enumerate(kv) if c} for kv in M.left_kernel().basis()]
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
                rl.append({y: QQ(1), y1: -(v[k0] / v1[k0])})
                bits.append(((x, z), len(rl) - 1, y, y1))
            Rel[(x, z)] = rl
        elif b == k - 1:
            keys = sorted(set(kk for _, v in nz for kk in v))
            ki = {kk: i for i, kk in enumerate(keys)}
            M = matrix(QQ, len(nz), len(keys), {(r, ki[kk]): c for r, (_, v) in enumerate(nz) for kk, c in v.items()})
            ker = M.left_kernel().basis()
            Rel[(x, z)] = [{nz[i][0]: c for i, c in enumerate(ker[0]) if c}]
            for y, _ in nz[1:]:
                bits.append(((x, z), 0, y, nz[0][0]))
        elif b == k:
            Rel[(x, z)] = []
        else:
            raise AssertionError("shape outside Observation 31.1")
    return arrows, Rel, bits


def main():
    a = sys.argv[1:]
    case = a[0]
    maxbits = int(a[a.index("--maxbits") + 1]) if "--maxbits" in a else 12
    Cq, nT = CUB.cartan3(case)
    arrows, Rel, bits = build(case)
    out = defaultdict(list)
    for (x, y) in arrows:
        out[x].append(y)
    nb = len(bits)
    bits_of_pair = defaultdict(list)
    for j, bt in enumerate(bits):
        bits_of_pair[bt[0]].append(j)
    log("%s: %d sign bits" % (case, nb))

    def dimA3(T, Wt, Rel_, ps):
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
    pairs = defaultdict(set)
    for T in range(nT):
        for U in out[T]:
            for V in out[U]:
                for Wt in out[V]:
                    pairs[(T, Wt)].add((U, V))
    eqs = []                       # GF(2) equations: list of bit indices (sum = 0)
    stat = Counter()
    F = GF(2)

    import numpy as np
    _setup = {}

    def setup(T, Wt, ps, inv):
        """base matrix of (R(x)V + V(x)R)(T, W) (floats) and, for every involved bit, the entries it negates"""
        key = (T, Wt)
        if key in _setup:
            return _setup[key]
        idx = {p: i for i, p in enumerate(ps)}
        rows, owner = [], []          # owner: (pair, relation index, 'L' with V fixed | 'R' with U fixed, fixed vertex)
        for V in sorted(set(v for (u, v) in ps)):
            for ri, r in enumerate(Rel.get((T, V), [])):
                row = {idx[(U, V)]: float(c) for U, c in r.items() if (U, V) in idx}
                if row:
                    rows.append(row)
                    owner.append(((T, V), ri, "L", V))
        for U in sorted(set(u for (u, v) in ps)):
            for ri, r in enumerate(Rel.get((U, Wt), [])):
                row = {idx[(U, V)]: float(c) for V, c in r.items() if (U, V) in idx}
                if row:
                    rows.append(row)
                    owner.append(((U, Wt), ri, "R", U))
        base = np.zeros((len(rows), len(ps)))
        for i, rw in enumerate(rows):
            for j, c in rw.items():
                base[i, j] = c
        ents = []
        for j in inv:
            (pr, ri, y, y1) = bits[j]
            e = []
            for i, (opr, ori, side, fx) in enumerate(owner):
                if opr == pr and ori == ri:
                    col = idx.get((y, fx)) if side == "L" else idx.get((fx, y))
                    if col is not None:
                        e.append((i, col))
            ents.append(e)
        _setup[key] = (base, ents)
        if len(_setup) > 2000:
            _setup.clear()
        return base, ents

    def member(T, Wt, ps, inv, xs):
        base, ents = setup(T, Wt, ps, inv)
        if base.shape[0] == 0:
            return len(ps) == int(Cq[T, Wt, 3])
        M_ = base.copy()
        for xj, e in zip(xs, ents):
            if xj:
                for (i, j) in e:
                    M_[i, j] = -M_[i, j]
        return len(ps) - int(np.linalg.matrix_rank(M_)) == int(Cq[T, Wt, 3])

    def is_subspace(S):
        """S (a set of 0/1 tuples containing 0) is a linear subspace iff |S| = 2^(dim span S)"""
        piv = {}
        for v in S:
            x = int("".join(map(str, v)), 2) if v else 0
            while x:
                hb = x.bit_length() - 1
                if hb in piv:
                    x ^= piv[hb]
                else:
                    piv[hb] = x
                    break
        return len(S) == 2 ** len(piv)

    def equations_from(S, inv):
        Ms = matrix(F, [list(s) for s in S])
        return [[inv[i] for i in range(len(inv)) if e[i]] for e in Ms.right_kernel().basis()]
    skipped = []
    plist = list(pairs.items())
    sample = int(a[a.index("--sample") + 1]) if "--sample" in a else None
    if sample:
        # P31.4(a) only: linearity of the admissible sets on a random sample of pairs with <= maxbits bits
        import random
        random.Random(7).shuffle(plist)
    for (T, Wt), ps in plist:
        if sample and sum(v for k_, v in stat.items() if k_.startswith("linear") or k_.startswith("solution")) >= sample:
            break
        ps = sorted(ps)
        inv = sorted(set(j for V in set(v for _, v in ps) for j in bits_of_pair.get((T, V), [])) |
                     set(j for U in set(u for u, _ in ps) for j in bits_of_pair.get((U, Wt), [])))
        if not inv:
            stat["no bits"] += 1
            continue
        if len(inv) > maxbits:
            skipped.append((T, Wt, ps, inv))
            continue
        S = set(xs for xs in product((0, 1), repeat=len(inv)) if member(T, Wt, ps, inv, xs))
        assert tuple([0] * len(inv)) in S
        lin = is_subspace(S)
        if not lin:
            stat["solution set not linear"] += 1
            continue
        stat["linear, %d of %d assignments" % (len(S), 2 ** len(inv))] += 1
        if len(S) < 2 ** len(inv):
            eqs.extend(equations_from(S, inv))
    log("first pass: %s; skipped (> %d bits): %d" % (dict(stat), maxbits, len(skipped)))
    if sample:
        log("sample mode: %d pairs with bits enumerated; not linear: %d" % (
            sum(v for k_, v in stat.items() if k_.startswith("linear") or k_.startswith("solution")),
            stat["solution set not linear"]))
        json.dump(dict(case=case, sample=sample, stat=dict(stat)), open(os.path.join(HERE, "31_data", "signsample_%s.json" % case), "w"))
        return
    # refinement: for a skipped pair, only the projection of the current solution space X onto its bits is enumerated
    def diag_gauge():
        # the gauge that preserves every diagonal relation space R(T,T): arrow flips E such that, at every T, the set of
        # 2-cycles changing sign (U with E_TU + E_UT = 1) is a union of connected components of the matroid of the 2-cycle
        # vectors at T (a sign change D preserves a subspace iff the subspace splits along the flipped set)
        aidx = {x: i for i, x in enumerate(arrows)}
        rows = []
        for (x, z), rl in Rel.items():
            if x != z:
                continue
            parent = {}

            def find(u):
                while parent.get(u, u) != u:
                    u = parent[u]
                return u
            for r in rl:
                us = list(r)
                for u in us[1:]:
                    a_, b_ = find(us[0]), find(u)
                    if a_ != b_:
                        parent[a_] = b_
            comp = defaultdict(list)
            for r in rl:
                for u in r:
                    comp[find(u)].append(u)
            for c_ in comp.values():
                c_ = sorted(set(c_))
                for u in c_[1:]:
                    rows.append([aidx[(x, c_[0])], aidx[(c_[0], x)], aidx[(x, u)], aidx[(u, x)]])
        Dm = matrix(F, len(rows), len(arrows), sparse=False)
        for i, rw in enumerate(rows):
            for j in rw:
                Dm[i, j] += 1
        Ek = Dm.right_kernel().basis_matrix()          # admissible arrow flips
        Ga = matrix(F, nb, len(arrows), sparse=False)
        for j, ((x, z), ri, y, y1) in enumerate(bits):
            for e in ((x, y), (y, z), (x, y1), (y1, z)):
                Ga[j, aidx[e]] += 1
        G = Ga * Ek.transpose()
        return G, Ek

    Gq = None
    if "--gaugequot" in a:
        Gq, _ = diag_gauge()
        log("gauge image computed in advance: rank %d" % Gq.rank())
    cap = int(a[a.index("--cap") + 1]) if "--cap" in a else 12
    for rnd in range(int(a[a.index("--rounds") + 1]) if "--rounds" in a else 12):
        M = matrix(F, len(eqs), nb, {(i, j): 1 for i, e in enumerate(eqs) for j in e}, sparse=False)
        Kb = M.right_kernel().basis_matrix()
        log("round %d: dim X = %d" % (rnd, Kb.nrows()))
        new_eqs, still, rstat = [], [], Counter()
        if "--capsched" in a:
            sched = [int(x) for x in a[a.index("--capsched") + 1].split(",")]
            cap = sched[min(rnd, len(sched) - 1)]
        log("   cap 2^%d" % cap)
        for (T, Wt, ps, inv) in skipped:
            P = Kb.matrix_from_columns(inv).echelon_form()
            P = P.matrix_from_rows([i for i in range(P.nrows()) if not P.row(i).is_zero()])
            dp = P.nrows()
            if Gq is not None and rnd >= int(a[a.index("--gaugequot") + 1]):
                # enumerate only a complement of the gauge projection: the admissible set is a linear subspace containing
                # the projection of the gauge image (gauge flips are automorphisms); checked on the gauge generators
                Gp = Gq.matrix_from_rows(inv).transpose().echelon_form()
                Gp = Gp.matrix_from_rows([i for i in range(Gp.nrows()) if not Gp.row(i).is_zero()])
                nl = len(inv)
                gok = all(member(T, Wt, ps, inv, tuple(int(c) for c in Gp.row(i))) for i in range(Gp.nrows()))
                if not gok:
                    rstat["gauge generator not admissible (!)"] += 1
                    continue
                comp_rows, cur = [], Gp
                for i in range(dp):
                    st = cur.stack(P.row(i)) if cur.nrows() else matrix(F, [P.row(i)])
                    if st.rank() > (cur.rank() if cur.nrows() else 0):
                        comp_rows.append(P.row(i))
                        cur = st
                e = len(comp_rows)
                if e > cap:
                    still.append((T, Wt, ps, inv))
                    rstat["quotient too big"] += 1
                    continue
                crow = [int("".join(str(int(y)) for y in r), 2) for r in comp_rows]
                Sq = set()
                for m in range(2 ** e):
                    x = 0
                    i = 0
                    mm = m
                    while mm:
                        if mm & 1:
                            x ^= crow[i]
                        mm >>= 1
                        i += 1
                    v = tuple(int(c) for c in format(x, "0%db" % nl))
                    if member(T, Wt, ps, inv, v):
                        Sq.add(v)
                if not is_subspace(Sq):
                    rstat["quotient set not linear"] += 1
                    continue
                rstat["gauge-quotient: %d of %d" % (len(Sq), 2 ** e)] += 1
                if len(Sq) < 2 ** e:
                    A_ = [tuple(int(c) for c in Gp.row(i)) for i in range(Gp.nrows())] + list(Sq)
                    new_eqs.extend(equations_from(set(A_) | {tuple([0] * nl)}, inv))
                continue
            if dp > cap and "--sampling" in a and rnd >= int(a[a.index("--sampling") + 1]):
                # randomised: the admissible set is a linear subspace of the projection (checked exhaustively wherever
                # enumerated); collect admissible random vectors until 64 consecutive ones add nothing to their span
                import random
                rng = random.Random(1000 * rnd + T * 7919 + Wt)
                prow = [int("".join(str(int(y)) for y in P.row(i)), 2) for i in range(dp)]
                nl = len(inv)
                span, mem, quiet, evals, lin_ok = {}, [], 0, 0, True
                while quiet < 64 and evals < 60000:
                    m = rng.getrandbits(dp)
                    x = 0
                    i = 0
                    while m:
                        if m & 1:
                            x ^= prow[i]
                        m >>= 1
                        i += 1
                    v = tuple(int(c) for c in format(x, "0%db" % nl))
                    evals += 1
                    if not member(T, Wt, ps, inv, v):
                        continue
                    if len(mem) >= 2 and rng.random() < 0.2:
                        u = mem[rng.randrange(len(mem))]
                        w = tuple((p_ + q_) % 2 for p_, q_ in zip(u, v))
                        if not member(T, Wt, ps, inv, w):
                            lin_ok = False
                    mem.append(v)
                    y = x
                    while y:
                        hb = y.bit_length() - 1
                        if hb in span:
                            y ^= span[hb]
                        else:
                            span[hb] = y
                            break
                    quiet = quiet + 1 if not y else 0
                if not lin_ok:
                    rstat["sampled: not linear"] += 1
                    continue
                if quiet < 64:
                    still.append((T, Wt, ps, inv))
                    rstat["sampled: undecided"] += 1
                    continue
                rstat["sampled: subspace of dim %d in %d" % (len(span), dp)] += 1
                basis = [tuple(int(c) for c in format(y, "0%db" % nl)) for y in span.values()]
                if len(span) < dp:
                    Ms = matrix(F, basis) if basis else matrix(F, 1, nl)
                    for e in Ms.right_kernel().basis():
                        new_eqs.append([inv[i] for i in range(nl) if e[i]])
                continue
            if dp > cap:
                still.append((T, Wt, ps, inv))
                rstat["projection too big"] += 1
                continue
            prow = [int("".join(str(int(y)) for y in P.row(i)), 2) for i in range(dp)]
            vecs = []
            nl = len(inv)
            for m in range(2 ** dp):
                x = 0
                i = 0
                mm = m
                while mm:
                    if mm & 1:
                        x ^= prow[i]
                    mm >>= 1
                    i += 1
                vecs.append(tuple(int(c) for c in format(x, "0%db" % nl)))
            S = set(v for v in vecs if member(T, Wt, ps, inv, v))
            lin = is_subspace(S)
            if not lin:
                rstat["not linear on the projection"] += 1
                continue
            rstat["linear, %d of %d" % (len(S), len(vecs))] += 1
            if len(S) < len(vecs):
                # equations valid on the projection: vectors h with h.S = 0, restricted to span(P) (add h for every
                # h in (span S)^perp; those vanishing on span P are redundant)
                new_eqs.extend(equations_from(S, inv))
        log("   %s" % dict(rstat))
        skipped = still
        last_cap = ("--capsched" not in a) or rnd >= len(sched) - 1
        if not new_eqs and (last_cap or not skipped):
            break
        eqs.extend(new_eqs)
    M = matrix(F, len(eqs), nb, {(i, j): 1 for i, e in enumerate(eqs) for j in e}, sparse=False)
    rkX = M.rank()
    dimX = nb - rkX
    log("pairs never decided (projection above the cap): %d" % len(skipped))
    # gauge: flip alpha_{TU} and alpha_{UT} together (keeps every 2-cycle); effect on the bits
    edges = sorted(set(tuple(sorted(e)) for e in arrows))
    eidx = {e: i for i, e in enumerate(edges)}
    G = matrix(F, nb, len(edges), sparse=False)
    for j, ((x, z), ri, y, y1) in enumerate(bits):
        for e in ((x, y), (y, z), (x, y1), (y1, z)):
            G[j, eidx[tuple(sorted(e))]] += 1
    rkG0 = G.rank()
    G, Ek = diag_gauge()
    rkG = G.rank()
    inX = (M * G).is_zero()
    log("gauge: pair flips give %d dimensions on the bits; all diagonal-preserving arrow flips (%d-dim.) give %d" % (
        rkG0, Ek.nrows(), rkG))
    log("bits %d; degree-3 equations %d of rank %d: solution space X of dimension %d; pair-flip gauge image of dimension %d "
        "(contained in X: %s)" % (nb, len(eqs), rkX, dimX, rkG, inX))
    # middle-vertex flips: change the sign of every off-diagonal 2-path through a given middle vertex (= the effect on the
    # off-diagonal bits of flipping all arrows OUT of that vertex; the same flip also changes the 2-cycles at its neighbours,
    # which the test keeps fixed)
    Hm = matrix(F, nb, nT, sparse=False)
    for j, ((x, z), ri, y, y1) in enumerate(bits):
        Hm[j, y] += 1
        Hm[j, y1] += 1
    GH = G.augment(Hm)
    rkGH = GH.rank()
    inXH = (M * Hm).is_zero()
    log("with the middle-vertex flips: image of dimension %d (middle flips contained in X: %s)" % (rkGH, inXH))
    log("=> the degree-3 numbers determine the off-diagonal signs up to gauge: %s (excess dimension %d)" % (
        dimX == rkG, dimX - rkG))
    json.dump(dict(case=case, nbits=nb, stat=dict(stat), neqs=len(eqs), rank_eqs=int(rkX), dimX=int(dimX), eqs=eqs,
                   undecided=len(skipped),
                   dim_gauge=int(rkG), gauge_in_X=bool(inX)), open(os.path.join(HERE, "31_data", "signsolve_%s.json" % case), "w"))


if __name__ == "__main__":
    main()
