"""
R23 (referee) -- independent type-by-type comparison of the KLRW types with the referee's zero-fibre components.

    sage -python R23_match.py CASE ZF_JSON          CASE in A3_w2, A4_w2, D4_w1

KLRW side (refereed 21 data, parsed here):
  * A3_w2: 21_data/minres_A3_w2.json (R21b-checked explicit minimal resolution): Ext polynomial of a type = number of
    summands of that type per homological degree; E_min(T) = envelopes carrying a surviving summand of T.
  * all cases: 21_data/top_CASE.json: Ext polynomial from 'table' (minimal multiplicities), E_all(T) = envelopes k with a
    vertex projective of the brane containing P_T (any summand, cancelled or not; this is 23's E(T)).
  * envelope k -> weight omega_kL - sum_{p in J_k} alpha_{c(p)} (15_data/brane_CASE.json), i.e. a T-fixed point.
Sheaf side (referee's own):
  * components K from R23_zerofibre.py (fixed points, dim, homogeneous ideal);
  * IP(K): (i) if K = u.X_mu (a W-translate of a Schubert variety; tested by fixed points + dimension + the ideal of K
    containing every coordinate y_nu, nu not a fixed point, which forces K inside u.X_mu), IP = sum_{nu <= mu}
    s^{l(nu)} P_{nu, mu}(s) with sage's Kazhdan-Lusztig polynomials of W at the maximal coset representatives;
    (ii) else, if K is smooth at all its fixed points (Zariski tangent space from the ideal), the Bialynicki-Birula
    polynomial sum_p s^{#positive tangent weights}; (iii) else "unresolved" (treated by hand in R23 section 2).
Prediction tested: E(T) = K^T and Ext_T(t) = t^{codim K} IP(K; t^2), as a bijection types <-> components.
"""
import sys
import os
import json
import itertools
from collections import Counter, defaultdict
from sage.all import WeylGroup, QQ, PolynomialRing, vector
from sage.combinat.kazhdan_lusztig import KazhdanLusztigPolynomial

HERE = os.path.dirname(os.path.abspath(__file__))


def weights_of_envelopes(case):
    br = json.load(open(os.path.join(HERE, "15_data", "brane_%s.json" % case)))
    t, n = br["cartan"][0], int(br["cartan"][1])
    kL = int(br["kL"])
    col = {p: int(c) for p, c in br["elements"]}
    out = {}
    for k, J in br["ideals"].items():
        if t == "A":
            w = [1 if i < kL else 0 for i in range(n + 1)]
            for p in J:
                c = col[p]
                w[c - 1] -= 1
                w[c] += 1
            assert sorted(w) == [0] * (n + 1 - kL) + [1] * kL
            lab = "".join(str(i + 1) for i in range(n + 1) if w[i] == 1)
        else:
            assert kL == 1
            w = [1] + [0] * (n - 1)
            for p in J:
                c = col[p]
                if c < n:
                    w[c - 1] -= 1
                    w[c] += 1
                else:
                    w[n - 2] -= 1
                    w[n - 1] -= 1
            nz = [i for i in range(n) if w[i] != 0]
            assert len(nz) == 1 and abs(w[nz[0]]) == 1
            lab = "%+d" % (w[nz[0]] * (nz[0] + 1))
        out[int(k)] = lab
    return (t, n, kL), out


def klrw_types(case, env_w):
    res = {}
    top = json.load(open(os.path.join(HERE, "21_data", "top_%s.json" % case)))
    eall = defaultdict(set)
    for v in top["vertex_summands"]:
        for T, sh in v["summands"]:
            eall[T].add(env_w[v["k"]])
    for row in top["table"]:
        T = row["type"]
        ext = Counter()
        for h, a, m in row["rows"]:
            ext[h] += m
        res[T] = {"rep": row["rep_state"], "ext": dict(ext), "E_all": tuple(sorted(eall[T]))}
    if case == "A3_w2":
        mr = json.load(open(os.path.join(HERE, "21_data", "minres_A3_w2.json")))
        emin = defaultdict(set)
        extm = defaultdict(Counter)
        for s in mr["summands"]:
            emin[s["type"]].add(env_w[s["envelope"]])
            extm[s["type"]][s["h"]] += 1
        for T in res:
            res[T]["E_min"] = tuple(sorted(emin[T]))
            res[T]["ext_minres"] = dict(extm[T])
        assert set(extm) == set(res)
    return res


class Flag:
    """G/P_omega for (A, n, k) -> Gr(k, n+1), (D, n, 1) -> Q^{2n-2}; fixed points labelled as in R23_zerofibre"""

    def __init__(self, t, n, k):
        self.t, self.n, self.k = t, n, k
        self.W = WeylGroup([t, n], prefix="s")
        self.amb = self.W.domain()
        om = self.amb.fundamental_weights()[k]
        R = PolynomialRing(QQ, "q")
        self.q = R.gen()
        self.KL = KazhdanLusztigPolynomial(self.W, self.q)
        orbit = defaultdict(list)
        for w in self.W:
            orbit[self.label(w.action(om))].append(w)
        self.min = {mu: min(ws, key=lambda w: w.length()) for mu, ws in orbit.items()}
        self.max = {mu: max(ws, key=lambda w: w.length()) for mu, ws in orbit.items()}
        self.ell = {mu: self.min[mu].length() for mu in orbit}
        self.points = sorted(orbit)
        self.om = om
        self.Ws = list(self.W)

    def label(self, v):
        v = list(v.to_vector())
        if self.t == "A":
            return "".join(str(i + 1) for i, x in enumerate(v) if x == 1)
        i = next(i for i, x in enumerate(v) if x != 0)
        return "%+d" % (int(v[i]) * (i + 1))

    def act(self, u, mu):
        w = self.min[mu]
        return self.label((u * w).action(self.om))

    def schubert(self, mu):
        """fixed points of X_mu and IP(X_mu)"""
        fx = [nu for nu in self.points if self.min[nu].bruhat_le(self.min[mu])]
        ip = Counter()
        for nu in fx:
            P = self.KL.P(self.max[nu], self.max[mu])
            for e, c in enumerate(P.list()):
                ip[self.ell[nu] + e] += int(c)
        d = self.ell[mu]
        return frozenset(fx), [ip[i] for i in range(d + 1)]


def tangent_dims(K, fl):
    """Zariski tangent dimension of K at each fixed point, and the list of tangent coordinates (labels)"""
    from sage.all import PolynomialRing as PR
    gens_str = K["ideal"]
    if fl.t == "A":
        names = ["p" + mu for mu in fl.points]
    else:
        names = ["y" + mu.replace("+", "").replace("-", "m") for mu in fl.points]
    R = PR(QQ, names, order="degrevlex")
    gens = [R(g) for g in gens_str]
    out = {}
    for i, mu in enumerate(fl.points):
        if mu not in K["fixed"]:
            continue
        sub = [R.gen(j) if j != i else R(1) for j in range(len(names))]
        lin = set()
        for g in gens:
            h = g(sub)
            for mon, c in h.dict().items():
                if sum(mon) == 1:
                    lin.add(list(mon).index(1))
        # tangent coordinates: variables (j != i) not appearing as a linear part; but only those of the tangent space
        # of the ambient projective space -- we need the tangent space of K inside P^M, i.e. all j != i
        tang = [fl.points[j] for j in range(len(names)) if j != i and j not in lin]
        out[mu] = tang
    return out


def wt(mu, fl):
    """T-weight of the fixed point mu (as a vector)"""
    if fl.t == "A":
        v = [0] * (fl.n + 1)
        for c in mu:
            v[int(c) - 1] = 1
        return v
    v = [0] * fl.n
    j = int(mu)
    v[abs(j) - 1] = 1 if j > 0 else -1
    return v


def bb_poly(K, fl, tang):
    lam = [1000003 ** 0 * (17 ** i + 3 * i * i) for i in range(len(wt(fl.points[0], fl)))]
    ip = Counter()
    for mu, tl in tang.items():
        npos = 0
        for nu in tl:
            dw = [a - b for a, b in zip(wt(nu, fl), wt(mu, fl))]
            val = sum(l * x for l, x in zip(lam, dw))
            assert val != 0
            if val > 0:
                npos += 1
        ip[npos] += 1
    d = K["dimK"]
    return [ip[i] for i in range(d + 1)]


def main():
    case, zfp = sys.argv[1], sys.argv[2]
    (t, n, kL), env_w = weights_of_envelopes(case)
    print("%s: envelopes -> fixed points %s" % (case, env_w))
    types = klrw_types(case, env_w)
    fl = Flag(t, n, kL)
    N = max(fl.ell.values())
    # all Schubert translates
    sch = {}
    for mu in fl.points:
        fx, ip = fl.schubert(mu)
        for u in fl.Ws:
            f2 = frozenset(fl.act(u, nu) for nu in fx)
            sch.setdefault((f2, fl.ell[mu]), ip)
    print("W-translates of Schubert varieties: %d distinct (fixed set, dim)" % len(sch))
    zf = json.load(open(zfp))
    comps = []
    how = Counter()
    for K in zf:
        fx = frozenset(K["fixed"])
        d = K["dimK"]
        rec = {"fixed": tuple(sorted(fx)), "dim": d}
        key = (fx, d)
        if key in sch:
            # containment in u.X_mu: every coordinate outside the fixed set is in the ideal
            names_out = [("p" + mu) if t == "A" else ("y" + mu.replace("+", "").replace("-", "m"))
                         for mu in fl.points if mu not in fx]
            if all(nm in K["ideal"] for nm in names_out):
                rec["ip"] = sch[key]
                rec["how"] = "KL"
        if "ip" not in rec:
            tang = tangent_dims(K, fl)
            if all(len(v) == d for v in tang.values()):
                rec["ip"] = bb_poly(K, fl, tang)
                rec["how"] = "BB(smooth)"
            else:
                rec["how"] = "unresolved"
                rec["tangent_dims"] = {mu: len(v) for mu, v in tang.items()}
        how[rec["how"]] += 1
        comps.append(rec)
    print("components: %d; IP obtained by %s" % (len(comps), dict(how)))
    for c in comps:
        if c["how"] == "unresolved":
            print("   unresolved: dim %d fixed %s tangent dims %s" % (c["dim"], " ".join(c["fixed"]), c["tangent_dims"]))

    def extpoly(c):
        if "ip" not in c:
            return None
        return tuple(sorted((N - c["dim"] + 2 * i, m) for i, m in enumerate(c["ip"]) if m))

    for Ekey in (["E_min", "E_all"] if case == "A3_w2" else ["E_all"]):
        bycomp = defaultdict(list)
        for i, c in enumerate(comps):
            bycomp[c["fixed"]].append(i)
        used = Counter()
        bad = []
        for T, ty in sorted(types.items()):
            ext = tuple(sorted((ty["ext_minres"] if Ekey == "E_min" else ty["ext"]).items()))
            cand = [i for i in bycomp.get(ty[Ekey], []) if extpoly(comps[i]) == ext]
            cand_any = bycomp.get(ty[Ekey], [])
            if len(cand) == 1:
                used[cand[0]] += 1
            else:
                bad.append((T, ty["rep"], ty[Ekey], ext, [extpoly(comps[i]) for i in cand_any]))
        print("[%s] types %d; matched to a component with K^T = E(T) and Ext = t^codim IP: %d; injective: %s; "
              "components hit: %d of %d" % (Ekey, len(types), sum(used.values()), all(v == 1 for v in used.values()),
                                           len(used), len(comps)))
        for b in bad[:20]:
            print("   NO MATCH: type %s rep %s %s=%s ext %s; components with that fixed set: %s" % (b[0], b[1], Ekey, b[2],
                                                                                              b[3], b[4]))
    if case == "A3_w2":
        same = sum(1 for ty in types.values() if ty["E_min"] == ty["E_all"])
        exts = sum(1 for ty in types.values() if ty["ext"] == ty["ext_minres"])
        print("A3_w2: E_min = E_all for %d of %d types; Ext(minres) = Ext(top) for %d types" % (same, len(types), exts))
        for T, ty in sorted(types.items()):
            if ty["E_min"] != ty["E_all"]:
                print("   type %s: E_min %s, E_all %s" % (T, ty["E_min"], ty["E_all"]))
    tot = sum(sum(c["ip"]) for c in comps if "ip" in c)
    print("total sum of IP over components: %d" % tot)


if __name__ == "__main__":
    main()
