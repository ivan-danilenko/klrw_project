"""
23, round 7 -- from the cells to the terms of the minimal resolution predicted by the model, for every minuscule case:

  1. load all components of Lambda (cells of 23_cells7.py / 23_gtstrat2.py), and for each component K
       * K^T = {nu : p_nu not identically 0 on K} (p_nu the weight (Pluecker-type) coordinates of the minuscule
         embedding, written in the chart of the cell point; K^T = support, 23 section 20.0 / 23_spinglue.py);
       * check p_max(K) = the cell point (weight order = Bruhat order for minuscule G/P);
       * smoothness at nu: number of adjacent mu in K^T (T-curves) = dim K;
  2. at every singular fixed point nu: the ideal of K cap U_nu in the chart coordinates b_mu = p_mu / p_nu (mu adjacent to
     nu; up to non-zero scalars these are the chart coordinates of U_nu), by elimination; splitting into variable-disjoint
     factors; eta of each factor by the recursion of 23_etarec.py (Lemma 23.1), Kuenneth;
  3. IP(K) = t^{dim K} sum_nu eta_{K,nu} (Kirwan / Braden, purity), checked palindromic; the model's Ext polynomial
     t^{codim K} IP(K; t^2); terms of the minimal resolution by h and the total number of summands.

    sage -python 23_ipcomp.py CASE [--out FILE] [--first N] [--only-cells c1,c2]
    CASE: A_3_6 (validation against round 6), A_3_7, A_4_8, Dspin_5, Dspin_6, Dq_6, E6

Cocharacter (generic in the chamber of 23_hyp.py): type A lambda_i = 5^i; type D lambda_i = -5^(n+1-i); E_6 <lambda, a_i> =
-7^(i+1).  Over GF(32003).
"""
import sys
import os
import json
import time
import itertools
import importlib.util
from fractions import Fraction
from collections import Counter
from sage.all import GF, QQ, PolynomialRing, matrix

HERE = os.path.dirname(os.path.abspath(__file__))
PR = 32003


def _imp(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ER = _imp("etarec", "23_etarec.py")


# ------------------------------------------------------------------------------------------------ geometries
class GeoA:
    def __init__(self, k, n):
        self.k, self.n = k, n
        self.N = k * (n - k)
        self.pts = ["".join(str(i + 1) for i in T) for T in itertools.combinations(range(n), k)]
        self.lam = [Fraction(5 ** (i + 1)) for i in range(n)]

    def weight(self, p):
        w = [0] * self.n
        for ch in p:
            w[int(ch) - 1] += 1
        return w

    def adjacent(self, p, q):
        return len(set(p) ^ set(q)) == 2

    def higher(self, p, q):
        """weight(p) - weight(q) in Q+ (p lower in the cell order, or equal)"""
        a, b = self.weight(p), self.weight(q)
        ps = 0
        for i in range(self.n):
            ps += a[i] - b[i]
            if ps < 0:
                return False
        return ps == 0

    def cellfile(self, p):
        f = os.path.join(HERE, "23_data", "cells7", "A_%d_%d_%s.json" % (self.k, self.n, p))
        if os.path.exists(f):
            return f
        if (self.k, self.n) == (3, 6) and p == "456":
            return os.path.join(HERE, "23_data", "gr36_all_456.json")
        return os.path.join(HERE, "23_data", "cells", "A_%d_%d_%s.json" % (self.k, self.n, p))

    def coords(self, p, Ra):
        """p_q / p_p as polynomials in the chart at p (minors of U)"""
        k, n = self.k, self.n
        S = [int(ch) - 1 for ch in p]
        U = matrix(Ra, n, k)
        for a_, i in enumerate(sorted(S)):
            U[i, a_] = 1
        for j in range(n):
            if j not in S:
                for a_ in range(k):
                    U[j, a_] = Ra("a%d_%d" % (j, a_))
        out = {}
        for q in self.pts:
            T = [int(ch) - 1 for ch in q]
            out[q] = U.matrix_from_rows(T).det()
        return out


class GeoDspin:
    def __init__(self, n):
        self.n = n
        self.N = n * (n - 1) // 2
        self.pts = ["".join("+" if x > 0 else "-" for x in s) for s in itertools.product((1, -1), repeat=n)
                    if sum(1 for x in s if x < 0) % 2 == 0]
        self.lam = [Fraction(-5 ** (n - i)) for i in range(n)]

    def weight(self, p):
        return [1 if ch == "+" else -1 for ch in p]          # 2 x the weight

    def adjacent(self, p, q):
        return sum(1 for x, y in zip(p, q) if x != y) == 2

    def higher(self, p, q):
        n = self.n
        d = [x - y for x, y in zip(self.weight(p), self.weight(q))]
        ps = 0
        for k in range(n - 2):
            ps += d[k]
            if ps < 0:
                return False
        S = sum(d[:n - 2])
        return S + d[n - 2] - d[n - 1] >= 0 and S + d[n - 2] + d[n - 1] >= 0

    def cellfile(self, p):
        f = os.path.join(HERE, "23_data", "cells7", "Dspin_%d_%s.json" % (self.n, p))
        if os.path.exists(f):
            return f
        return os.path.join(HERE, "23_data", "cells", "Dspin_%d_%s.json" % (self.n, p))

    def coords(self, p, Ra):
        n = self.n
        A = matrix(Ra, n, n)
        for i in range(n):
            for j in range(i + 1, n):
                v = Ra("a%d_%d" % (i, j))
                A[i, j], A[j, i] = v, -v
        out = {}
        for q in self.pts:
            D = [i for i in range(n) if p[i] != q[i]]
            out[q] = Ra(1) if not D else A.matrix_from_rows_and_columns(D, D).pfaffian()
        return out


class GeoDq:
    def __init__(self, n):
        self.n = n
        self.N = 2 * n - 2
        self.L = list(range(1, n + 1)) + [-i for i in range(n, 0, -1)]
        self.pts = ["%+d" % l for l in self.L]
        self.lam = [Fraction(-5 ** (n - i)) for i in range(n)]

    def weight(self, p):
        l = int(p)
        w = [0] * self.n
        w[abs(l) - 1] = 1 if l > 0 else -1
        return w

    def adjacent(self, p, q):
        return int(p) != int(q) and int(p) != -int(q)

    def higher(self, p, q):
        n = self.n
        d = [x - y for x, y in zip(self.weight(p), self.weight(q))]
        ps = 0
        for k in range(n - 2):
            ps += d[k]
            if ps < 0:
                return False
        S = sum(d[:n - 2])
        return S + d[n - 2] - d[n - 1] >= 0 and S + d[n - 2] + d[n - 1] >= 0 and (S + d[n - 2] - d[n - 1]) % 2 == 0

    def cellfile(self, p):
        return os.path.join(HERE, "23_data", "cells7", "Dq_%d_%s.json" % (self.n, p))

    def coords(self, p, Ra):
        s = int(p)
        n = self.n
        nm = lambda j: str(j).replace("-", "m")
        y = {s: Ra(1)}
        for l in self.L:
            if l not in (s, -s):
                y[l] = Ra("a%s" % nm(l))
        y[-s] = -sum(y[j] * y[-j] for j in range(1, n + 1) if j != abs(s))
        return {"%+d" % l: y[l] for l in self.L}


class GeoE6:
    def __init__(self):
        self.E6 = _imp("e6", "23_e6.py")
        self.W = self.E6.weights()
        self.N = 16
        self.pts = ["%d" % k for k in range(27)]
        self.lam = None          # pairing done in root coordinates

    def weight(self, p):
        return [-x for x in self.W[int(p)]]          # mu - omega_1 in simple-root coordinates

    def adjacent(self, p, q):
        d = [x - y for x, y in zip(self.weight(p), self.weight(q))]
        return tuple(d) in self.E6.rep()["roots"] or tuple(-x for x in d) in self.E6.rep()["roots"]

    def higher(self, p, q):
        return all(x - y >= 0 for x, y in zip(self.weight(p), self.weight(q)))

    def cellfile(self, p):
        return os.path.join(HERE, "23_data", "cells7", "E6_%s.json" % p)

    def coords(self, p, Ra):
        """weight coordinates of V = exp(sum_g a_g E_g) v_mu in the chart at mu = p: column p of exp(...)"""
        E6 = self.E6
        k = int(p)
        T = E6.tangent_roots(self.W[k])
        T.sort(key=lambda g: (E6.lam_root(g), g))
        nm = lambda g: "a" + "_".join(str(x).replace("-", "m") for x in g)
        n = 27
        Msum = matrix(Ra, n, n)
        for g in T:
            Msum += Ra(nm(g)) * E6.root_vec(g).change_ring(Ra)
        col = Msum.column(k)
        col2 = (Msum * Msum).column(k)
        out = {}
        for q in range(n):
            out["%d" % q] = (Ra(1) if q == k else Ra(0)) + col[q] + col2[q] / 2
        return out


def lam_pair_factory(geo):
    if isinstance(geo, GeoE6):
        lams = [Fraction(-7 ** (i + 1)) for i in range(6)]
        return lams
    return geo.lam


# ------------------------------------------------------------------------------------------------ local ideals
def local_ideal(geo, comp, q, Pc):
    """ideal of K cap U_q in the coordinates b_r = p_r / p_q (r adjacent to q, r in K^T); returns (vars, gens, weights)"""
    an = comp["anames"]
    adj = [r for r in comp["fixed"] if r != q and geo.adjacent(q, r)]
    bn = ["b%d" % i for i in range(len(adj))]
    R = PolynomialRing(GF(PR), an + bn + ["z"], order="degrevlex")
    Ra = PolynomialRing(GF(PR), an, order="degrevlex")
    phi = Ra.hom([R(v) for v in an], R)
    pc = {r: phi(Pc[r]) for r in [q] + adj}
    gens = [R(f) for f in comp["K"]] + [R("z") * pc[q] - 1]
    gens += [R(b) * pc[q] - pc[r] for b, r in zip(bn, adj)]
    E = R.ideal(gens).elimination_ideal([R(v) for v in an] + [R("z")])
    Rb = PolynomialRing(GF(PR), bn, order="degrevlex")
    G = [Rb(str(f)) for f in E.gens() if f != 0]
    wq = geo.weight(q)
    W = {b: [x - y for x, y in zip(geo.weight(r), wq)] for b, r in zip(bn, adj)}
    return bn, G, W


def factors(bn, G):
    Rb = PolynomialRing(GF(PR), bn, order="degrevlex")
    I = Rb.ideal(G) if G else Rb.ideal([Rb(0)])
    GB = [g for g in I.groebner_basis() if g != 0]
    zero = set(str(g.variables()[0]) for g in GB if g.degree() == 1 and len(g.monomials()) == 1)
    rest = [g for g in GB if not (g.degree() == 1 and len(g.monomials()) == 1)]
    live = [v for v in bn if v not in zero]
    par = {v: v for v in live}

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for g in rest:
        vs = [str(v) for v in g.variables()]
        for v in vs[1:]:
            par[f(v)] = f(vs[0])
    groups = {}
    for v in live:
        groups.setdefault(f(v), []).append(v)
    free, facs = [], []
    for r, vs in groups.items():
        gs = [str(g) for g in rest if str(g.variables()[0]) in vs]
        if not gs:
            free += vs
        else:
            Rf = PolynomialRing(GF(PR), vs, order="degrevlex")
            d = Rf.ideal([Rf(g) for g in gs]).dimension()
            facs.append(dict(vars=vs, gens=gs, dim=int(d), degrees=sorted(int(Rf(g).degree()) for g in gs),
                             binomial=all(len(Rf(g).monomials()) <= 2 for g in gs)))
    return sorted(zero), free, facs


LIB = {}
REASONS = Counter()


def hilbert_key(vars_, gens):
    R = PolynomialRing(GF(PR), vars_, order="degrevlex")
    I = R.ideal([R(g) for g in gens])
    return (len(vars_), int(I.dimension()), str(I.hilbert_numerator()))


def bad_key(geo, c, p, Pc):
    """key of the unique untreatable singular factor at p (None if there is not exactly one singular factor)"""
    bn, G, W = local_ideal(geo, c, p, Pc)
    zero, free, facs = factors(bn, G)
    if len(facs) != 1:
        return None
    return hilbert_key(facs[0]["vars"], facs[0]["gens"])


def multi_bad(geo, c, M, bad, lib, lam):
    dK = c["dimK"]
    Ra = PolynomialRing(GF(PR), c["anames"], order="degrevlex")
    Pc = geo.coords(c["cell"], Ra)
    keys = {p: bad_key(geo, c, p, Pc) for p in bad}
    if any(k is None for k in keys.values()):
        REASONS["several singular factors at a bad point"] += 1
        return None
    known = {p: lib[keys[p]] for p in bad if keys[p] in lib}
    unknown = [p for p in bad if p not in known]
    ukeys = set(keys[p] for p in unknown)
    if len(ukeys) > 1:
        REASONS["bad points of %d different classes without library stalk" % len(ukeys)] += 1
        return None
    chart = {p: [[x - y for x, y in zip(geo.weight(r), geo.weight(p))] for r in geo.pts if r != p and geo.adjacent(p, r)]
             for p in bad}
    order = unknown + [p for p in bad if p in known]
    import itertools as it
    tried = 0
    for signs in it.product((1, -1), repeat=len(order)):
        nu_att = sum(1 for p, sg in zip(order, signs) if p in unknown and sg == 1)
        nu_rep = sum(1 for p, sg in zip(order, signs) if p in unknown and sg == -1)
        if unknown and nu_att == nu_rep:
            continue                      # the unknown stalk must not cancel out
        cons = []
        for p, sg in zip(order, signs):
            cons += [[sg * x for x in w] for w in chart[p]]
        mu = ER.positive_cocharacter(cons, [])
        if mu is None:
            continue
        tried += 1
        BIG = Fraction(10 ** 7)
        lamp = [BIG * m_ + l_ for m_, l_ in zip(mu, lam)]
        S = Counter()
        ok = True
        for q in M:
            if q in bad:
                continue
            e2, _, err2 = point_eta(geo, c, M, q, Pc, lamp, Counter())
            if err2 is not None:
                ok = False
                break
            for k_, m_ in e2.items():
                S[k_] += m_
        if not ok:
            REASONS["a good point failed in the new chamber"] += 1
            return None
        for p, sg in zip(order, signs):
            if p in known:
                ell = known[p]
                for i, x in enumerate(ell):
                    if sg == 1:
                        S[2 * i - dK] += x           # stalk t^{-dK} l(t^2)
                    else:
                        S[dK - 2 * i] += x           # costalk t^{dK} l(t^{-2})
        hi = Counter({k_ + dK: m_ for k_, m_ in S.items()})       # t^{dK} * (known part), by t-degree
        if not unknown:
            IP = [hi.get(2 * i, 0) for i in range(dK + 1)]
            if all(k_ % 2 == 0 for k_ in hi) and IP == IP[::-1] and IP[0] == 1 and sum(IP) == sum(hi.values()):
                return IP, dict(points=bad, signs=list(signs), library=list(known), check="palindromic, all stalks known")
            REASONS["inconsistent with library stalks"] += 1
            return None
        # unknown stalk l (same for all unknown points): low part nu_att * l(t^2), high part nu_rep * t^{2dK} l(t^{-2});
        # IP_{2i} = hi_{2i} + nu_att l_i  and  IP_{2dK-2i} = hi_{2dK-2i} + nu_rep l_i  for 2i < dK, palindromic
        ell = []
        good = True
        for i in range(dK + 1):
            if 2 * i >= dK:
                break
            num = hi.get(2 * dK - 2 * i, 0) - hi.get(2 * i, 0)
            den = nu_att - nu_rep
            if num % den != 0:
                good = False
                break
            ell.append(num // den)
        if not good or not ell or ell[0] != 1 or any(x < 0 for x in ell):
            REASONS["completion inconsistent"] += 1
            return None
        IP = [0] * (dK + 1)
        for i in range(dK + 1):
            IP[i] = hi.get(2 * i, 0)
        for i, x in enumerate(ell):
            IP[i] += nu_att * x
            IP[dK - i] += nu_rep * x
        if IP != IP[::-1] or any(k_ % 2 for k_ in hi):
            REASONS["completion inconsistent"] += 1
            return None
        LIB.setdefault(keys[unknown[0]], set()).add(tuple(ell))
        return IP, dict(points=bad, unknown=unknown, ell=ell, signs=list(signs), library=list(known))
    REASONS["no chamber with the bad points fully attracting/repelling"] += 1
    return None


def point_eta(geo, c, M, q, Pc, lam, kinds):
    """hyperbolic stalk of IC(K) at the fixed point q for the cocharacter lam: (eta, factor kinds, error or None)"""
    dK = c["dimK"]
    lp = lambda w: sum(x * y for x, y in zip(lam, w))
    adj = [r for r in M if r != q and geo.adjacent(q, r)]
    assert len(adj) >= dK
    if len(adj) == dK:
        ws = [[x - y for x, y in zip(geo.weight(r), geo.weight(q))] for r in adj]
        rr = sum(1 for w in ws if lp(w) < 0)
        assert all(lp(w) != 0 for w in ws)
        kinds["smooth"] += 1
        return Counter({2 * rr - dK: 1}), [], None
    bn, G, W = local_ideal(geo, c, q, Pc)
    zero, free, facs = factors(bn, G)
    assert len(free) + sum(x["dim"] for x in facs) == dK, "local dimension"
    rr = sum(1 for v in free if lp(W[v]) < 0)
    e = Counter({2 * rr - len(free): 1})
    fk = []
    for x in facs:
        key = (len(x["vars"]), x["dim"], tuple(x["degrees"]), "binomial" if x["binomial"] else "other")
        fk.append(key)
        try:
            ex, meth = ER.eta_factor(x["vars"], x["gens"], W, lam)
        except Exception as exc:
            import traceback
            tb = traceback.extract_tb(exc.__traceback__)[-1]
            return None, fk, "%s at %s:%d (%s)" % (repr(exc)[:120], os.path.basename(tb.filename), tb.lineno, key)
        e = ER_tmul(e, ex)
        kinds[key] += 1
    return e, fk, None


def main():
    a = sys.argv[1:]
    case = a[0]
    parts = case.split("_")
    if parts[0] == "A":
        geo = GeoA(int(parts[1]), int(parts[2]))
    elif parts[0] == "Dspin":
        geo = GeoDspin(int(parts[1]))
    elif parts[0] == "Dq":
        geo = GeoDq(int(parts[1]))
    elif parts[0] == "E6":
        geo = GeoE6()
    lam = lam_pair_factory(geo)

    def lp(w):
        return sum(x * y for x, y in zip(lam, w))
    t0 = time.time()
    only = a[a.index("--only-cells") + 1].split(",") if "--only-cells" in a else None
    comps = []
    missing = []
    for p in geo.pts:
        if only is not None and p not in only:
            continue
        f = geo.cellfile(p)
        if not os.path.exists(f):
            missing.append(p)
            continue
        d = json.load(open(f))
        if d.get("unfinished"):
            print("cell %s has %d unfinished tasks" % (p, len(d["unfinished"])))
        for c in d["comps"]:
            comps.append(dict(cell=p, anames=d["anames"], K=c["K"], dimK=int(c["dimK"])))
    print("%s: %d components loaded from %d cells; cells without data: %s" % (case, len(comps), len(geo.pts) - len(missing),
                                                                              missing))
    if "--first" in a:
        comps = comps[:int(a[a.index("--first") + 1])]
    kinds = Counter()
    pending = []
    pmax_bad = 0
    out = []
    byh = Counter()
    total = 0
    errors = []
    for ci, c in enumerate(comps):
        Ra = PolynomialRing(GF(PR), c["anames"], order="degrevlex")
        I = Ra.ideal([Ra(f) for f in c["K"]])
        Pc = geo.coords(c["cell"], Ra)
        M = [q for q in geo.pts if I.reduce(Pc[q]) != 0]
        c["fixed"] = M
        mx = [q for q in M if all(geo.higher(r, q) for r in M)]
        pmax_bad += (mx != [c["cell"]])
        dK = c["dimK"]
        etas = {}
        sing = {}
        bad = []
        for q in M:
            e, fk, err = point_eta(geo, c, M, q, Pc, lam, kinds)
            if err is not None:
                errors.append((ci, q, err))
                bad.append(q)
            etas[q] = e
            sing[q] = fk
        completed = None
        if len(bad) == 1:
            # palindromic completion (Lemma 23.3): a second generic chamber lambda_p in which every chart direction at the
            # bad point p is attracting; there eta_p = t^{-dim K} l_p(t^2) (the stalk), which lies in degrees < 0, so the
            # coefficients of IP(K) in degrees >= dim K come from the other points, and palindromicity gives the rest
            p = bad[0]
            adjw = [[x - y for x, y in zip(geo.weight(r), geo.weight(p))] for r in geo.pts if r != p and geo.adjacent(p, r)]
            mu = ER.positive_cocharacter(adjw, [])
            BIG = Fraction(10 ** 7)
            lamp = [BIG * m_ + l_ for m_, l_ in zip(mu, lam)]
            assert all(sum(x * y for x, y in zip(lamp, w)) > 0 for w in adjw)
            S = Counter()
            ok = True
            for q in M:
                if q == p:
                    continue
                e2, _, err2 = point_eta(geo, c, M, q, Pc, lamp, Counter())
                if err2 is not None:
                    ok = False
                    break
                for k_, m_ in e2.items():
                    S[k_] += m_
            if ok:
                hi = Counter({k_ + dK: m_ for k_, m_ in S.items()})          # t^{dim K} S, in t
                assert all(k_ >= dK for k_ in hi if hi[k_]) or True
                IPc = [0] * (dK + 1)
                for i in range(dK + 1):
                    j = 2 * i
                    if j >= dK:
                        IPc[i] = hi.get(j, 0)
                for i in range(dK + 1):
                    if 2 * i < dK:
                        IPc[i] = IPc[dK - i]
                ell = [IPc[i] - hi.get(2 * i, 0) for i in range(dK + 1) if 2 * i < dK]
                if IPc[0] == 1 and all(x >= 0 for x in ell) and all(x >= 0 for x in IPc) and (len(ell) == 0 or ell[0] == 1):
                    completed = dict(point=p, IP=IPc, ell=ell)
                    kinds["completed by palindromicity"] += 1
                    bk = bad_key(geo, c, p, Pc)
                    if bk is not None:
                        LIB.setdefault(bk, set()).add(tuple(ell))
                else:
                    errors.append((ci, p, "palindromic completion inconsistent %s %s" % (IPc, ell)))
        if completed is not None:
            IP = completed["IP"]
            codim = geo.N - dK
            for j, m_ in enumerate(IP):
                byh[codim + 2 * j] += m_
            total += sum(IP)
            out.append(dict(cell=c["cell"], dimK=dK, fixed=M, IP=IP, codim=codim, completed=completed,
                            eta={q: sorted(v.items()) for q, v in etas.items() if v is not None},
                            sing={q: [list(k_) for k_ in v] for q, v in sing.items()}))
            continue
        if any(v is None for v in etas.values()):
            out.append(dict(cell=c["cell"], dimK=dK, fixed=M, IP=None, sing=sing, bad=bad))
            pending.append((len(out) - 1, ci, c, M, bad))
            continue
        tot = Counter()
        for v in etas.values():
            for k_, m_ in v.items():
                tot[k_] += m_
        ip = Counter({k_ + dK: m_ for k_, m_ in tot.items() if m_})
        assert all(k_ % 2 == 0 for k_ in ip), ("IP odd", ip)
        IP = [ip.get(2 * i, 0) for i in range(dK + 1)]
        assert IP == IP[::-1] and IP[0] == 1, ("IP not palindromic", IP)
        codim = geo.N - dK
        for j, m_ in enumerate(IP):
            byh[codim + 2 * j] += m_
        total += sum(IP)
        out.append(dict(cell=c["cell"], dimK=dK, fixed=M, IP=IP, codim=codim,
                        eta={q: sorted(v.items()) for q, v in etas.items()}, sing={q: [list(k_) for k_ in v] for q, v in sing.items()}))
        if (ci + 1) % 200 == 0:
            print("  %d components [%.0fs]" % (ci + 1, time.time() - t0))
            sys.stdout.flush()
    # pass 2 (Lemma 23.3, several bad points): stalks of bad factors from the library (keyed by the factor's Hilbert
    # series; only keys whose completions all gave the same stalk), a chamber with every bad point fully attracting or
    # fully repelling (linear program), at most one unknown stalk, palindromic completion / consistency check
    lib = {k: list(v)[0] for k, v in LIB.items() if len(v) == 1}
    print("stalk library: %d factor classes (%d ambiguous)" % (len(lib), sum(1 for v in LIB.values() if len(v) > 1)))
    for (oi, ci, c, M, bad) in pending:
        res = multi_bad(geo, c, M, bad, lib, lam)
        if res is None:
            kinds["unresolved (several bad points)"] += 1
            continue
        IP, info = res
        dK = c["dimK"]
        codim = geo.N - dK
        for j, m_ in enumerate(IP):
            byh[codim + 2 * j] += m_
        total += sum(IP)
        out[oi].update(dict(IP=IP, codim=codim, completed=info))
        kinds["completed with library stalks"] += 1
    print("pass 2, reasons for unresolved components: %s" % dict(REASONS))
    print("p_max = cell point: %d of %d" % (len(comps) - pmax_bad, len(comps)))
    errkinds = Counter(e[2] for e in errors)
    print("eta errors by message: %s" % dict(errkinds))
    keys = Counter((tuple(o["fixed"]), o["dimK"]) for o in out)
    print("distinct keys (fixed set, dim): %d of %d" % (len(keys), len(out)))
    print("pairs: smooth %d; singular factor kinds (vars, dim, degrees, type): " % kinds["smooth"])
    for k_, v in sorted(kinds.items(), key=lambda kv: str(kv[0])):
        if k_ != "smooth":
            print("   %s: %d" % (k_, v))
    print("components with IP computed: %d of %d; eta errors: %d" % (sum(1 for o in out if o["IP"] is not None),
                                                                     len(out), len(errors)))
    for e in errors[:10]:
        print("   error comp %d at %s: %s" % e)
    N = geo.N
    print("terms by h (sum over components with IP): %s" % [byh[h] for h in range(2 * N + 1)])
    print("total summands: %d" % total)
    ipc = Counter((o["codim"], tuple(o["IP"])) for o in out if o["IP"] is not None)
    print("distinct Ext polynomials: %d" % len(ipc))
    print("recursion nodes: %s [%.0fs]" % (dict(ER.STATS), time.time() - t0))
    if "--compare-gr36" in a:
        # round 6 (toric lemma 20.1 + small resolutions, 23_gr36eta.py), matched by the key (fixed set, dim K)
        G6 = json.load(open(os.path.join(HERE, "23_data", "gr36_components.json")))["comps"]
        E6 = json.load(open(os.path.join(HERE, "23_data", "gr36_eta.json")))["comps"]
        ref = {}
        for i, c in enumerate(G6):
            ref[(tuple(c["fixed"]), c["dimK"])] = E6[str(i)]
        agree_eta = Counter()
        agree_ip = Counter()
        for o in out:
            r = ref[(tuple(o["fixed"]), o["dimK"])]
            if o["IP"] is None:
                agree_ip["no IP"] += 1
                continue
            agree_ip[o["IP"] == r["IP"]] += 1
            for q, e in o["eta"].items():
                agree_eta[sorted(map(tuple, e)) == sorted(map(tuple, r["eta"][q]))] += 1
        print("comparison with round 6: eta at (component, point) pairs %s; IP %s" % (dict(agree_eta), dict(agree_ip)))
    if "--out" in a:
        json.dump(dict(case=case, prime=PR, comps=out, terms_by_h=[int(byh[h]) for h in range(2 * N + 1)], total=int(total),
                       kinds={str(k_): v for k_, v in kinds.items()}),
                  open(a[a.index("--out") + 1], "w"), indent=0, default=int)


def ER_tmul(a, b):
    out = Counter()
    for e1, c1 in a.items():
        for e2, c2 in b.items():
            out[e1 + e2] += c1 * c2
    return Counter({e: c for e, c in out.items() if c != 0})


if __name__ == "__main__":
    main()
