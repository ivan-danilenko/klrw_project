"""
R23 (referee) -- local intersection cohomology of the zero-fibre components, and three tests built on it:

    sage -python R23_local.py CASE ZF_JSON [--dualall 23_data/dualall_CASE.json]

For every component K (referee's R23_zerofibre.py JSON):
  * IP(K) and the total local IH a_K(p) at every fixed point p, and the local IH polynomial along any T-stable K' in K:
      - K = u.X_mu (W-translate of a Schubert variety, tested as in R23_match.py): Kazhdan-Lusztig polynomials
        P_{x,mu}(s) at maximal coset representatives (sage); along K' the polynomial at x0 = max u^{-1}(K'^T);
      - K smooth at all fixed points (Zariski tangent space): BB polynomial, local IH 1;
      - "small" (by hand, R23 section 2): type A rank-2 strata whose blocks have size <= 2 (identified through the fixed
        set with the (L, pi) of 23 3.2): IP = [Gr(2,m)] prod [b_j], local IH (1+s)^{#size-2 blocks vanishing at the point};
        D_4 cones over Q^2 with a point vertex: IP = [4] + s[2], local IH 1+s at the vertex; the join Q12 * Q34:
        IP = [4](1+s)^2, local IH 1+s along Q12 and Q34.  (Small resolutions; smallness checked in R23 section 2.)
Tests (types matched to components through E_all and the Ext polynomial, as in R23_match.py):
  (1) the author's IH formulas (Lemma 3.3 / Lemma 4.2, implemented here from the text) = the referee's IP;
  (2) KLRW-side envelope counts n_T(p) = sum_a |sum_{v in envelope p} (-1)^{h(v)} #(summands of T at position a)| (21_top's stored position a) versus a_K(p)
      (if equal, the localisation sum is a reciprocity statement in KLRW terms);
  (3) with --dualall: block totals of the Koszul spaces (author's 23_dualall run) versus sum_p a_T(p) a_c(p), and the
      arrows versus the referee's own mu-prediction from exact ideal containment (codim c odd, coefficient of s^((c-1)/2)
      of the local IH of the bigger component along the smaller one).
"""
import sys
import os
import json
import itertools
import importlib
from collections import Counter, defaultdict
from sage.all import QQ, PolynomialRing

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RM = importlib.import_module("R23_match")
RC = importlib.import_module("R23_compare")


def qint(b):
    return [1] * b


def pmul(a, b):
    r = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            r[i + j] += x * y
    return r


def padd(a, b, sg=1):
    n = max(len(a), len(b))
    r = [(a[i] if i < len(a) else 0) + sg * (b[i] if i < len(b) else 0) for i in range(n)]
    while len(r) > 1 and r[-1] == 0:
        r.pop()
    return r


def gr2(m):
    num = pmul(qint(m), qint(m - 1))
    out = []
    for i in range(len(num) - 1):
        out.append(num[i])
        num[i + 1] -= num[i]
    return out


def lemma33(sizes):
    """23 Lemma 3.3 as stated in the text"""
    m = len(sizes)
    tot = gr2(m)
    for b in sizes:
        tot = pmul(tot, qint(b))
    big = [i for i, b in enumerate(sizes) if b >= 3]
    for r in range(1, len(big) + 1):
        for J in itertools.combinations(big, r):
            if m - r < 2:
                continue
            rest = [b for i, b in enumerate(sizes) if i not in J]
            term = lemma33(rest)
            for i in J:
                term = pmul(term, [0, 0] + qint(sizes[i] - 2))
            tot = padd(tot, term, -1)
    return tot


def lemma42(d, blocks):
    l = [1]
    for B in blocks:
        f = [0] * len(B)
        f[0] += 1
        f[len(B) - 1] += 1
        l = pmul(l, f)
    out = [0] * (d + 1)
    for k, c in enumerate(l):
        for j in range(k, d - k + 1):
            out[j] += c
    return out


def build(case, zfp):
    (t, n, kL), env_w = RM.weights_of_envelopes(case)
    fl = RM.Flag(t, n, kL)
    N = max(fl.ell.values())
    sch = {}
    for mu in fl.points:
        fx, ip = fl.schubert(mu)
        for u in fl.Ws:
            f2 = frozenset(fl.act(u, nu) for nu in fx)
            if (f2, fl.ell[mu]) not in sch:
                sch[(f2, fl.ell[mu])] = (u, mu, ip)
    zf = json.load(open(zfp))
    model = {}
    for m in (RC.modelA(n + 1) if t == "A" else RC.modelD(n)):
        model.setdefault((m["fixed"], m["dim"]), []).append(m)
    nm = (lambda mu: "p" + mu) if t == "A" else (lambda mu: "y" + mu.replace("+", "").replace("-", "m"))
    R = PolynomialRing(QQ, [nm(mu) for mu in fl.points], order="degrevlex")
    comps = []
    for K in zf:
        fx = frozenset(K["fixed"])
        d = K["dimK"]
        c = {"fixed": tuple(sorted(fx)), "dim": d, "I": R.ideal([R(g) for g in K["ideal"]])}
        mod = model.get((c["fixed"], d), [])
        c["model"] = mod[0] if len(mod) == 1 else None
        key = (fx, d)
        if key in sch and all(nm(mu) in K["ideal"] for mu in fl.points if mu not in fx):
            u, mu, ip = sch[key]
            c.update(how="KL", ip=ip, u=u, mu=mu)
        else:
            tang = RM.tangent_dims(K, fl)
            if all(len(v) == d for v in tang.values()):
                c.update(how="BB", ip=RM.bb_poly(K, fl, tang))
            else:
                c["how"] = "small"
                c["sing"] = [mu for mu, v in tang.items() if len(v) > d]
        comps.append(c)

    def local_poly(c, sub_fixed):
        """local IH polynomial of c along the generic point of a T-stable irreducible K' in c with fixed set sub_fixed"""
        if c["how"] == "BB":
            return [1]
        if c["how"] == "KL":
            u = c["u"]
            uinv = u.inverse()
            xs = [fl.act(uinv, p) for p in sub_fixed]
            x0 = [x for x in xs if all(fl.min[y].bruhat_le(fl.min[x]) for y in xs)]
            assert len(x0) == 1
            P = fl.KL.P(fl.max[x0[0]], fl.max[c["mu"]])
            return [int(a) for a in P.list()]
        m = c["model"]
        assert m is not None
        if t == "A":
            # blocks of size 2 vanishing at the generic point of K': B_j inside the complement of the support of K'
            supp = set(int(ch) for p in sub_fixed for ch in p)
            k = sum(1 for B in m["pi"] if len(B) == 2 and not (set(B) & supp))
            assert all(len(B) <= 2 for B in m["pi"]), "not small"
            r = [1]
            for _ in range(k):
                r = pmul(r, [1, 1])
            return r
        # type D: cone over Q^2 with point vertex, or the join
        blocks = m["pi"]
        supp = set(abs(int(p)) for p in sub_fixed)
        k = sum(1 for B in blocks if not (set(B) & supp))
        assert all(len(B) == 2 for B in blocks)
        r = [1]
        for _ in range(k):
            r = pmul(r, [1, 1])
        return r

    for c in comps:
        if c["how"] == "small":
            m = c["model"]
            assert m is not None
            if t == "A":
                sizes = [len(B) for B in m["pi"]]
                assert max(sizes) <= 2
                ip = gr2(len(sizes))
                for b in sizes:
                    ip = pmul(ip, qint(b))
            else:
                blocks = m["pi"]
                assert all(len(B) == 2 for B in blocks) and len(blocks) in (1, 2)
                if len(blocks) == 1:          # cone over Q^2 with point vertex (H of size 1, F the rest)
                    assert c["dim"] == 3 and len(m["H"]) == 1
                    ip = [1, 2, 2, 1]
                else:                         # join of two quadric surfaces
                    assert c["dim"] == 5 and not m["H"]
                    ip = pmul(qint(4), [1, 2, 1])
            c["ip"] = ip
        c["a"] = {p: sum(local_poly(c, [p])) for p in c["fixed"]}
    return t, n, N, fl, env_w, comps, local_poly


def main():
    case, zfp = sys.argv[1], sys.argv[2]
    t, n, N, fl, env_w, comps, local_poly = build(case, zfp)
    print("%s: components %d, IP by %s" % (case, len(comps), dict(Counter(c["how"] for c in comps))))
    # localisation of IH itself
    bad = [c for c in comps if sum(c["a"].values()) != sum(c["ip"])]
    print("sum_p a_K(p) = dim IH(K) for all components: %s" % (not bad))
    # (1) author's lemma formulas
    nb = 0
    for c in comps:
        m = c["model"]
        if m is None:
            nb += 1
            continue
        lp = lemma33([len(B) for B in m["pi"]]) if t == "A" else lemma42(m["dim"], m["pi"])
        if lp != c["ip"]:
            nb += 1
            print("   LEMMA MISMATCH: %s fixed %s: lemma %s, referee %s (%s)" % (m["pi"], c["fixed"], lp, c["ip"], c["how"]))
    print("(1) 23's Lemma %s formula = referee IP for %d of %d components" % ("3.3" if t == "A" else "4.2",
                                                                         len(comps) - nb, len(comps)))
    # KLRW types
    types = RM.klrw_types(case, env_w)
    top = json.load(open(os.path.join(HERE, "21_data", "top_%s.json" % case)))
    chi = defaultdict(Counter)       # (T, p) -> a -> signed count
    for v in top["vertex_summands"]:
        p = env_w[v["k"]]
        for T, sh in v["summands"]:
            chi[(T, p)][sh] += (-1) ** v["h"]      # the stored second entry is the position a itself
    byfix = defaultdict(list)
    for i, c in enumerate(comps):
        byfix[c["fixed"]].append(i)

    def ext_of(c):
        return tuple(sorted((N - c["dim"] + 2 * i, m) for i, m in enumerate(c["ip"]) if m))
    match = {}
    for T, ty in types.items():
        cand = [i for i in byfix.get(ty["E_all"], []) if ext_of(comps[i]) == tuple(sorted(ty["ext"].items()))]
        if len(cand) == 1:
            match[T] = cand[0]
    print("types %d, matched bijectively (E_all, Ext): %d, distinct components %d" % (
        len(types), len(match), len(set(match.values()))))
    # (2) envelope counts
    eq = 0
    diffs = []
    for T, i in match.items():
        c = comps[i]
        ok = True
        for p in fl.points:
            nT = sum(abs(x) for x in chi[(T, p)].values())
            aT = c["a"].get(p, 0)
            if nT != aT:
                ok = False
                diffs.append((T, p, nT, aT))
        eq += ok
    print("(2) n_T(p) (signed envelope counts) = a_K(p) (local IH) at every p: %d of %d types" % (eq, len(match)))
    for dd in diffs[:10]:
        print("     type %s point %s: n %d, a %d" % dd)
    if "--dualall" in sys.argv:
        du = json.load(open(sys.argv[sys.argv.index("--dualall") + 1]))
        ko = du["koszul"]
        loc_ok = rec_ok = tot = 0
        sym = 0
        Ks = 0
        for T in match:
            for c2 in match:
                kt = sum(ko.get(str(T), {}).get(str(c2), {}).values())
                Ks += kt
                a1, a2 = comps[match[T]]["a"], comps[match[c2]]["a"]
                L = sum(a1.get(p, 0) * a2.get(p, 0) for p in fl.points)
                nr = sum(sum(abs(x) for x in chi[(T, p)].values()) * sum(abs(x) for x in chi[(c2, p)].values())
                         for p in fl.points)
                tot += 1
                loc_ok += (kt == L)
                rec_ok += (kt == nr)
        print("(3a) Koszul block totals (author's dualall) = sum_p a_T(p)a_c(p): %d of %d pairs; = sum_p n_T(p)n_c(p): %d; "
              "dim B^! = %d" % (loc_ok, tot, rec_ok, Ks))
        # arrows: referee's own mu prediction from exact containment
        Gb = [c["I"].groebner_basis() for c in comps]
        idx = sorted(set(match.values()))

        def contained(i, j):      # K_i inside K_j
            return all(g.reduce(Gb[i]) == 0 for g in comps[j]["I"].gens())
        pred = set()
        for i, j in itertools.permutations(idx, 2):
            ci, cj = comps[i], comps[j]
            cod = cj["dim"] - ci["dim"]
            if cod <= 0 or cod % 2 == 0:
                continue
            if not set(ci["fixed"]) <= set(cj["fixed"]):
                continue
            if not contained(i, j):
                continue
            lp = local_poly(cj, list(ci["fixed"]))
            k = (cod - 1) // 2
            mu = lp[k] if k < len(lp) else 0
            if mu:
                pred.add(frozenset((i, j)))
        inv = {i: T for T, i in match.items()}
        comp_arrows = set()
        nonsym = 0
        arr = {(a, b): m for a, b, m in du["arrows"]}
        for (a, b), m in arr.items():
            if arr.get((b, a)) != m:
                nonsym += 1
            if a in match and b in match:
                comp_arrows.add(frozenset((match[a], match[b])))
        print("(3b) arrows: computed (author's dualall) %d pairs (%d arrows, %d non-symmetric); referee's mu-prediction "
              "%d pairs; equal: %s" % (len(comp_arrows), len(arr), nonsym, len(pred), comp_arrows == pred))
        if comp_arrows != pred:
            for s in list(comp_arrows - pred)[:8]:
                i, j = sorted(s)
                print("     computed only: %s dim %d / %s dim %d" % (comps[i]["fixed"], comps[i]["dim"], comps[j]["fixed"],
                                                                   comps[j]["dim"]))
            for s in list(pred - comp_arrows)[:8]:
                i, j = sorted(s)
                print("     predicted only: %s dim %d / %s dim %d" % (comps[i]["fixed"], comps[i]["dim"], comps[j]["fixed"],
                                                                    comps[j]["dim"]))


if __name__ == "__main__":
    main()
