"""
39 -- complement idempotents by the splitting formula of 35 Thm 35.2 (copied from 35_idem.py, SHA-256
0bdc41619f113201e769125a6e85a9dda1b96e61f520cca3cae7d2ad313d077f: split_summand, split_multi, build), in the engine of
39_lib (modular orbit evaluation, parameters 1).

For a complement type T with state x (the first state of 26's combination = its source):
  * decomposition (H1): [P'_x] = [P_T] + sum_W c_W [P_W] read from 26's combinations (no Gram series, no product):
    e_x - combo(T) = sum_W c_W combo(W), solved exactly over Q on a small candidate set and checked to be an exact
    identity with non-negative integer c_W (all summands in degree 0: the combinations carry no q-shifts);
  * whole W (state t): the unique delta = 0 coset D: x -> t (asserted: exactly one, none with delta < 0),
    a = Phi_D, b = Phi_{D^-1}, b a = lambda g_t (lambda read as a constant on M_t; non-zero), eps_W = a b / lambda;
  * complement W (state s_W, idempotent G_W built first): the first delta = 0 cosets x -> s_W, s_W -> x (order of
    cosets_upto) with non-zero sandwich a = Phi_D G_W, b = G_W Phi_D'; b a = lambda G_W; eps_W = a b / lambda;
  * multiplicity c_W > 1: 35's split_multi (pairing matrix of all delta = 0 sandwiches, greedy invertible minor);
  * G_T = 1 - sum_W eps_W on M_x.  Checks: G_T != 0, G_T^2 = G_T, the eps pairwise orthogonal (sampled).
Stored cases: compared with the stored idempotent (klrw json of the part files, read-only through R32_lib.load_case).
Output: PARTS/<case>_G/<T>.pkl (operator: {key: uint32 array (Q, nG)}), 39_data/idem_<case>.json (decompositions,
lambdas, checks).

    sage -python 39_idem.py CASE [--compare] [--controls]
"""
import os
import sys
import json
import pickle
import importlib
from fractions import Fraction
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
X = importlib.import_module("39_lib")
P = X.P


def gdir(case):
    d = os.path.join(X.PARTS, "%s_G" % case)
    os.makedirs(d, exist_ok=True)
    return d


def save_G(case, T, G):
    with open(os.path.join(gdir(case), "%d.pkl" % T), "wb") as f:
        pickle.dump({k: v.astype(np.uint32) for k, v in G.items()}, f, protocol=4)


def load_G(case, T):
    p = os.path.join(gdir(case), "%d.pkl" % T)
    if not os.path.exists(p):
        return None
    with open(p, "rb") as f:
        d = pickle.load(f)
    return {k: v.astype(np.int64) for k, v in d.items()}


class Gstore:
    """lazy cache of the complement idempotents of a case"""

    def __init__(self, case, maxn=400):
        self.case = case
        self.c = {}
        self.maxn = maxn

    def __call__(self, T):
        if T not in self.c:
            if len(self.c) >= self.maxn:
                self.c.clear()
            G = load_G(self.case, T)
            if G is None:
                raise KeyError("no idempotent stored for type %d" % T)
            self.c[T] = G
        return self.c[T]


def decompose(C, T):
    """{W: c_W} with e_x - combo(T) = sum_W c_W combo(W) (exact, non-negative integers), x = C.st[T]"""
    x = C.st[T]
    r = defaultdict(Fraction)
    r[x] += 1
    for s, c in C.combo[T].items():
        r[s] -= c
    r = {s: v for s, v in r.items() if v}
    if not r:
        return {}
    bystate = defaultdict(list)
    for W in range(C.n):
        bystate[C.st[W]].append(W)
    cand = set()
    rows = set(r)
    for _ in range(6):
        for s in list(rows):
            for W in bystate.get(s, []):
                if W != T:
                    cand.add(W)
        cl = sorted(cand)
        for W in cl:
            rows |= set(C.combo[W])
        rl = sorted(rows)
        ridx = {s: i for i, s in enumerate(rl)}
        # solve M c = r exactly (Fraction Gaussian elimination on the columns cl)
        M = [[Fraction(0)] * len(cl) + [r.get(s, Fraction(0))] for s in rl]
        for j, W in enumerate(cl):
            for s, c in C.combo[W].items():
                M[ridx[s]][j] += c
        sol = gauss_solve(M, len(cl))
        if sol is not None:
            out = {W: c for W, c in zip(cl, sol) if c}
            # exact check
            chk = defaultdict(Fraction)
            for W, c in out.items():
                for s, cc in C.combo[W].items():
                    chk[s] += c * cc
            chk = {s: v for s, v in chk.items() if v}
            if chk == r and all(c.denominator == 1 and c > 0 for c in out.values()):
                return {W: int(c) for W, c in out.items()}
    raise ValueError("no decomposition found for type %d" % T)


def gauss_solve(M, n):
    """M: rows [a_1..a_n | b]; one solution (free variables 0) or None if inconsistent"""
    M = [row[:] for row in M]
    piv = []
    r = 0
    for c in range(n):
        pr = None
        for i in range(r, len(M)):
            if M[i][c] != 0:
                pr = i
                break
        if pr is None:
            continue
        M[r], M[pr] = M[pr], M[r]
        iv = 1 / M[r][c]
        M[r] = [x * iv for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [x - f * y for x, y in zip(M[i], M[r])]
        piv.append(c)
        r += 1
    for i in range(r, len(M)):
        if M[i][n] != 0:
            return None
    sol = [Fraction(0)] * n
    for i, c in enumerate(piv):
        sol[c] = M[i][n]
    return sol


def split_whole(E, C, x, W, wrong=False):
    t = C.st[W]
    cos = X.cosets(E.adj, x, t)
    c0 = [c for c in cos if c["delta"] == 0]
    assert len(c0) == 1 and all(c["delta"] >= 0 for c in cos), ("(H1)/(a) fails", x, t, [c["delta"] for c in cos])
    d = c0[0]["d"]
    if wrong:
        c2 = [c for c in cos if c["delta"] == 2]
        if not c2:
            return None
        d = c2[0]["d"]
    a = E.pp(x, t, d)
    b = E.pp(t, x, X.inverse(d))
    lam = E.const_of(E.comp(b, a), t)
    if wrong and not lam:
        lam = 1
    assert lam, ("lambda not a non-zero constant", x, t)
    il = pow(int(lam), P - 2, P)
    eps = E.sym(E.scal(E.comp(a, b), il), x)
    return eps, int(lam), dict(ncc=X.ncc_of(x, d), lam=str(X.ratrec(lam)))


def split_compl(E, C, x, W, GW):
    sW = C.st[W]
    ca = [c for c in X.cosets(E.adj, x, sW) if c["delta"] <= 0]
    cb = [c for c in X.cosets(E.adj, sW, x) if c["delta"] <= 0]
    assert all(c["delta"] == 0 for c in ca + cb), "negative delta between x and a complement source"
    a = b = None
    info = {}
    for k, c in enumerate(ca):
        z = E.sym(E.comp(E.pp(x, sW, c["d"]), GW), x)
        if z:
            a, info["a_coset"] = z, k
            break
    for k, c in enumerate(cb):
        z = E.sym(E.comp(GW, E.pp(sW, x, c["d"])), sW)
        if z:
            b, info["b_coset"] = z, k
            break
    assert a is not None and b is not None, "no non-zero sandwich"
    ba = E.sym(E.comp(b, a), sW)
    lam = E.ratio(ba, GW)
    assert lam, "b a is not a non-zero multiple of G_W"
    il = pow(int(lam), P - 2, P)
    eps = E.sym(E.scal(E.comp(a, b), il), x)
    info["lam"] = str(X.ratrec(lam))
    info["n_cosets"] = (len(ca), len(cb))
    return eps, int(lam), info


def split_multi(E, C, x, W, mult, GW):
    """summand W with multiplicity mult (degree 0): pairing matrix of the delta = 0 sandwiches, an invertible
    mult x mult minor (greedy, coset order), eps = sum_{k,l} a_k (M^-1)_{kl} b_l  (copy of 35_idem.split_multi)"""
    sW = C.st[W]
    GW = GW if GW is not None else {E.e: E.ONE.copy()}
    ca = [c for c in X.cosets(E.adj, x, sW) if c["delta"] == 0]
    cb = [c for c in X.cosets(E.adj, sW, x) if c["delta"] == 0]
    As = [z for z in (E.sym(E.comp(E.pp(x, sW, c["d"]), GW), x) for c in ca) if z]
    Bs = [z for z in (E.sym(E.comp(GW, E.pp(sW, x, c["d"])), sW) for c in cb) if z]
    GWs = E.sym(GW, sW)
    Pm = [[E.ratio(E.sym(E.comp(b, a), sW), GWs) for a in As] for b in Bs]
    assert all(p is not None for row in Pm for p in row)
    rows, cols = [], []
    for l in range(len(Bs)):
        for k in range(len(As)):
            if k in cols:
                continue
            rr, kk = rows + [l], cols + [k]
            rk, _ = X.rank_mod([[Pm[i][j] for j in kk] for i in rr])
            if rk == len(rr):
                rows, cols = rr, kk
                break
        if len(rows) == mult:
            break
    assert len(rows) == mult, "no invertible pairing minor"
    Mm = [[Pm[i][j] for j in cols] for i in rows]
    # inverse mod P of Mm (Mm[l][k] = b_l a_k): eps = sum_{k,l} a_k (Mm^-1)[k][l] b_l
    n = mult
    aug = [[Mm[i][j] % P for j in range(n)] + [1 if j == i else 0 for j in range(n)] for i in range(n)]
    for c in range(n):
        pr = next(i for i in range(c, n) if aug[i][c])
        aug[c], aug[pr] = aug[pr], aug[c]
        iv = pow(aug[c][c], P - 2, P)
        aug[c] = [(v * iv) % P for v in aug[c]]
        for i in range(n):
            if i != c and aug[i][c]:
                f = aug[i][c]
                aug[i] = [(v - f * w) % P for v, w in zip(aug[i], aug[c])]
    Mi = [row[n:] for row in aug]
    eps = {}
    for k in range(n):
        for l in range(n):
            if Mi[k][l]:
                eps = E.add((1, eps), (Mi[k][l], E.comp(As[cols[k]], Bs[rows[l]])))
    eps = E.sym(eps, x)
    return eps, None, dict(mult=mult, M=str([[str(X.ratrec(v)) for v in r] for r in Mm]))


def build(E, C, T, Gget, dec, control=None):
    x = C.st[T]
    eps_tot = {}
    infos = {}
    for j, (W, m) in enumerate(sorted(dec.items())):
        if control == ("omit", j):
            continue
        if m > 1:
            eps, lam, info = split_multi(E, C, x, W, m, None if C.whole[W] else Gget(W))
        elif C.whole[W]:
            res = split_whole(E, C, x, W, wrong=(control == ("wrong", j)))
            if res is None:
                return None, None
            eps, lam, info = res
        else:
            eps, lam, info = split_compl(E, C, x, W, Gget(W))
        if control == ("double", j):
            eps = E.scal(eps, pow(2, P - 2, P))
        infos[W] = info
        eps_tot = E.add((1, eps_tot), (1, eps))
    G = E.add((1, {E.e: E.ONE.copy()}), (P - 1, eps_tot))
    return E.sym(G, x), infos


def main():
    a = sys.argv[1:]
    case = a[0]
    compare = "--compare" in a
    controls = "--controls" in a
    if "--pred" in a:
        X.print_pred(a[a.index("--pred") + 1])
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 39
    gname = case if seed == 39 else "%s_s%d" % (case, seed)     # idempotents at another seed: separate folder
    C = X.Case(case, seed=seed)
    E = C.E
    comps = [T for T in range(C.n) if not C.whole[T]]
    X.log("%s: %d types, %d complements, |G| = %d, Q = %d" % (case, C.n, len(comps), E.nG, E.Q))
    P0 = None
    if compare:
        P0, wh = X.RL.load_case(case)
        assert wh == C.whole
    built = {}

    def Gget(W):
        if W not in built:
            g = load_G(gname, W)
            if g is None:
                g = make(W)
            built[W] = g
        return built[W]
    decs = {}
    infos_all = {}
    stat = Counter()

    def make(T):
        dec = decompose(C, T)
        decs[T] = dec
        for W in dec:
            if not C.whole[W]:
                Gget(W)
        G, infos = build(E, C, T, Gget, dec)
        infos_all[T] = infos
        save_G(gname, T, G)
        return G
    out = []
    for i, T in enumerate(comps):
        G = Gget(T)
        x = C.st[T]
        dec = decs.get(T) or decompose(C, T)
        decs[T] = dec
        GG = E.sym(E.comp(G, G), x)
        idem = set(GG) == set(G) and all((GG[k] == G[k]).all() for k in G)
        stat["G_T idempotent: %s" % idem] += 1
        stat["G_T non-zero: %s" % bool(G)] += 1
        for W, m in dec.items():
            stat["summand: %s, multiplicity %d" % ("whole" if C.whole[W] else "complement", m)] += 1
        rec = dict(T=T, x=X.state_text(x), summands={str(W): m for W, m in dec.items()},
                   info={str(W): v for W, v in infos_all.get(T, {}).items()}, idem=idem, nkeys=len(G))
        if compare:
            Gs = E.sym(E.from_json(x, P0["g_json"][T]), x)
            eq = set(Gs) == set(G) and all((Gs[k] == G[k]).all() for k in G)
            stat["G_T (formula) == stored idempotent: %s" % eq] += 1
            rec["eq_stored"] = eq
            if controls:
                det = 0
                tot = 0
                for j in range(len(dec)):
                    for ctl in (("double", j), ("omit", j)):
                        Gc, _ = build(E, C, T, Gget, dec, control=ctl)
                        if Gc is None:
                            continue
                        tot += 1
                        hit = not (set(Gc) == set(Gs) and all((Gs[k] == Gc[k]).all() for k in Gc))
                        det += hit
                stat["controls (one summand doubled / omitted) detected"] += det
                stat["controls run"] += tot
        out.append(rec)
        if (i + 1) % 20 == 0 or i + 1 == len(comps):
            X.log("  %d / %d complements; %s" % (i + 1, len(comps), dict(stat)))
    X.log("RESULT %s:" % case)
    for k, v in sorted(stat.items()):
        X.log("   %6d  %s" % (v, k))
    lamc = Counter()
    for r in out:
        for W, inf in r["info"].items():
            lamc[inf.get("lam", "multi")] += 1
    X.log("   lambda values: %s" % dict(lamc))
    X.jdump(dict(case=case, seed=seed, rows=out, stat=dict(stat)), os.path.join(X.DATA, "idem_%s.json.gz" % gname))
    X.log("wrote", os.path.join(X.DATA, "idem_%s.json.gz" % gname))


if __name__ == "__main__":
    main()
