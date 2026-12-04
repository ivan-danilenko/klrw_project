"""
R35 -- independent recomputation of front 35's Theorem 35.2 idempotents (own code: R35_lib; nothing from 35_*/R32_lib).

For each complement type U of CASE, at 26's source state x (26_data/canon_CASE.json):
 (H1) verified independently: [q^0]G_xx from the referee's own double-coset enumeration (no coset with delta < 0 and
      [q^0]G_xx = 1 + |S|), c_V = [q^0]<b_V, m_x> = 1 for every listed summand V and for U itself (combinations of the
      stored classes, terms json; own coset counts).  The LIST of summands S is read from front 35's decomposition file
      (35_data/decomp_CASE.json, read-only) and only used as the candidate list; the counts above certify it.
 Theorem 35.2: whole V: the unique delta = 0 coset x -> t_V, a_V = Phi_D, b_V = Phi_{D^-1} (reduced words: RIGHT
      INSERTION, not 35's bubble sort), lambda_V := (1).(b_V a_V) (b_V a_V = lambda g_t; checked on test polynomials);
      complement V: recursion, a_V = Phi_D g_V, b_V = g_V Phi_D' for the first delta = 0 cosets (own order: delta, length,
      d) with non-zero result; lambda from b_V a_V = lambda g_V on test polynomials.
      g_U(formula) = g_x - sum_V a_V b_V / lambda_V, applied to test polynomials of M_x (and random non-symmetric ones),
      compared with the stored klrw element g_json (26; applied by R35_lib from its json terms).
 Separation: for each coordinate (U and every V) some test polynomial has a non-zero image under its idempotent, so that
      equality on the tests implies equality in (g_x A g_x)_0 = kappa^{1+|S|} (R35 report §3).
 Controls (--controls): lambda doubled for one summand; one summand omitted; the sign of the delta = 0 coset's lambda
      flipped (== lambda negated); each must break the equality.

    sage -python R35_idem.py CASE [--keep] [--sample N] [--seed S] [--controls] [--types U1,U2,...]
"""
import os
import sys
import json
import time
import random
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import R35_lib as L  # noqa: E402

T0 = time.time()


def log(*a):
    import resource
    print("[%7.1fs]" % (time.time() - T0), *a,
          "{%.2f GB}" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30), flush=True)


def Hcoef(nblack, pieces, k):
    """[u^k] of 1/((1-u)^n prod_pieces [m]!_u)  (26 Lemma 26.2, u = q^2)"""
    ser = [1] + [0] * k
    # 1/(1-u)^n
    for _ in range(nblack):
        for i in range(1, k + 1):
            ser[i] += ser[i - 1]
    # 1/[m]!_u = prod_{j<=m} (1-u)/(1-u^j)
    for m in pieces:
        for j in range(1, m + 1):
            # multiply by (1-u)
            for i in range(k, 0, -1):
                ser[i] -= ser[i - 1]
            # divide by (1-u^j)
            for i in range(j, k + 1):
                ser[i] += ser[i - j]
    return ser[k]


def pieces_of(s, t, d):
    rs, rt = L.run_of(s), L.run_of(t)
    c = Counter()
    for p, q in enumerate(d):
        if s[p] > 0:
            c[(rs[p], rt[q])] += 1
    return list(c.values())


def q0pair(adj, s, t):
    """[q^0]G_st, and the list of cosets with delta <= 0"""
    nb = sum(1 for a in s if a > 0)
    cos = [c for c in L.double_cosets(adj, s, t) if c["delta"] <= 0]
    tot = 0
    for c in cos:
        if c["delta"] % 2 == 0:
            tot += Hcoef(nb, pieces_of(s, t, c["d"]), -c["delta"] // 2)
    return tot, cos


class Builder:
    def __init__(self, C, P, decomp, tests_deg=3):
        self.C, self.P = C, P
        self.dec = decomp
        self.G = {}          # U -> (function g_U on V_x, info)
        self.tests = {}
        self.tests_deg = tests_deg

    def T(self, s):
        if s not in self.tests:
            self.tests[s] = L.run_symmetric_tests(self.P, s, nrand=3, deg=self.tests_deg, seed=hash(s) % 1000)
        return self.tests[s]

    def T2(self, s):
        """extended test set (degree <= 5, 8 random combinations), used only when the default set sees nothing"""
        if not hasattr(self, "tests2"):
            self.tests2 = {}
        if s not in self.tests2:
            self.tests2[s] = L.run_symmetric_tests(self.P, s, nrand=8, deg=5, seed=(hash(s) + 7) % 1000)
        return self.tests2[s]

    def gfun(self, V):
        C, P = self.C, self.P
        if C.whole[V]:
            s = C.state[V]
            return lambda f, s=s: P.gidem(f, s)
        return self.build(V)[0]

    def split(self, x, V, control=None):
        """(a, b, lam, info) for the summand V of P'_x"""
        C, P = self.C, self.P
        info = {}
        if C.whole[V]:
            t = C.state[V]
            cos = L.double_cosets(C.adj, x, t)
            le0 = [c for c in cos if c["delta"] <= 0]
            info["cosets_le0"] = [(c["delta"], c["ncc"]) for c in le0]
            D = [c for c in le0 if c["delta"] == 0]
            if control == "delta2":
                D = [c for c in cos if c["delta"] == 2][:1]
                if not D:
                    return None
            d = D[0]["d"]
            di = L.inverse(d)
            a = P.pushpull(x, t, d)
            b = P.pushpull(t, x, di)
            info["ncc"] = D[0]["ncc"]
            # b_V a_V = "first b then a": apply b to f in V_t, then a; on f = 1 it gives lambda
            vals = [a(b(f)) for f in self.T(t)[:4]]
            lam = P.is_const(vals[0])
            ok = lam is not None and lam != 0 and all(v == lam * f for v, f in zip(vals, self.T(t)[:4]))
            info["b a = lam g_t on tests"] = bool(ok)
            return a, b, lam, info
        sV = C.state[V]
        gV = self.gfun(V)
        cxs = [c for c in L.double_cosets(C.adj, x, sV) if c["delta"] <= 0]
        csx = [c for c in L.double_cosets(C.adj, sV, x) if c["delta"] <= 0]
        info["cosets_le0 x->s_V"] = [(c["delta"], c["ncc"]) for c in cxs]
        info["cosets_le0 s_V->x"] = [(c["delta"], c["ncc"]) for c in csx]
        tx, tv = self.T(x), self.T(sV)
        a = b = None
        for k, c in enumerate([c for c in cxs if c["delta"] == 0]):
            phi = P.pushpull(x, sV, c["d"])
            cand = (lambda f, phi=phi: gV(phi(f)))
            if any(cand(f) != 0 for f in tx):
                a, info["a coset index"] = cand, k
                break
        for k, c in enumerate([c for c in csx if c["delta"] == 0]):
            phi = P.pushpull(sV, x, c["d"])
            cand = (lambda f, phi=phi: phi(gV(f)))
            if any(cand(f) != 0 for f in tv):
                b, info["b coset index"] = cand, k
                break
        if a is None or b is None:
            # retry with the extended test sets (the default ones may not see the V-coordinate)
            info["extended tests"] = True
            tx, tv = tx + self.T2(x), tv + self.T2(sV)
            if a is None:
                for k, c in enumerate([c for c in cxs if c["delta"] == 0]):
                    phi = P.pushpull(x, sV, c["d"])
                    cand = (lambda f, phi=phi: gV(phi(f)))
                    if any(cand(f) != 0 for f in tx):
                        a, info["a coset index"] = cand, k
                        break
            if b is None:
                for k, c in enumerate([c for c in csx if c["delta"] == 0]):
                    phi = P.pushpull(sV, x, c["d"])
                    cand = (lambda f, phi=phi: phi(gV(f)))
                    if any(cand(f) != 0 for f in tv):
                        b, info["b coset index"] = cand, k
                        break
        if a is None or b is None:
            info["FAILED"] = "no non-zero a or b (also with the extended tests)"
            return None
        lam = None
        ok = True
        for f in tv:
            gf = gV(f)
            if gf == 0:
                ok = ok and (a(b(f)) == 0)
                continue
            h = a(b(f))
            # h = lam * gf
            num = None
            for mono, cc in gf.dict().items():
                num = h.dict().get(mono, 0) / cc
                break
            if lam is None:
                lam = num
            ok = ok and (h == lam * gf)
        info["b a = lam g_V on tests"] = bool(ok and lam is not None and lam != 0)
        return a, b, lam, info

    def build(self, U, control=None, cache=True):
        if cache and control is None and U in self.G:
            return self.G[U]
        C, P = self.C, self.P
        x = C.state[U]
        row = self.dec[U]
        S = [e["V"] for e in row["source_summands"]]
        parts = []
        infos = {}
        for j, V in enumerate(S):
            ctl = None
            if control is not None and control[1] == j:
                if control[0] == "omit":
                    continue
                ctl = control[0]
            key = (U, V)
            if ctl is None and key in self._split_cache:
                a, b, lam, info = self._split_cache[key]
            else:
                res = self.split(x, V, control=("delta2" if ctl == "delta2" else None))
                if res is None:
                    return None, {"failed": V}
                a, b, lam, info = res
                if ctl is None and cache:
                    self._split_cache[key] = res
            if lam is None or lam == 0:
                if ctl is None:
                    return None, {"failed": V, "lam": str(lam)}
                return None, {"control lambda": str(lam)}     # control: b'a' not a non-zero multiple of g
            if ctl == "double":
                lam = 2 * lam
            if ctl == "neg":
                lam = -lam
            parts.append((a, b, lam))
            infos[V] = dict(info, lam=str(lam), lamobj=lam)

        def g(f, x=x, parts=parts):
            out = P.gidem(f, x)
            for a, b, lam in parts:
                out -= b(a(f)) * (1 / P.B(lam))      # eps_V = a_V b_V / lambda_V: first a_V, then b_V
            return out
        res = (g, infos)
        if control is None and cache:
            self.G[U] = res
        return res

    _split_cache = {}


def main():
    a = sys.argv[1:]
    case = a[0]
    keep = "--keep" in a
    controls = "--controls" in a
    C = L.Case(case)
    P = L.Poly(C.ct, C.L, keep=keep, frac=keep)
    dec = {r["U"]: r for r in L.jload(os.path.join(L.CK, "35_data", "decomp_%s.json" % case))["rows"]}
    comps = list(range(C.nW, C.nT))
    if "--types" in a:
        comps = [int(z) for z in a[a.index("--types") + 1].split(",")]
    elif "--sample" in a:
        rnd = random.Random(int(a[a.index("--seed") + 1]) if "--seed" in a else 3535)
        comps = sorted(rnd.sample(comps, min(len(comps), int(a[a.index("--sample") + 1]))))
    B = Builder(C, P, dec)
    if "--deg" in a:        # larger test sets (degree up to D, 8 random combinations)
        D = int(a[a.index("--deg") + 1])
        B.T = (lambda s, B=B, D=D: B.tests.setdefault(s, L.run_symmetric_tests(P, s, nrand=8, deg=D, seed=hash(s) % 1000)))
    log("%s: %d complement types to test; parameters %s" % (case, len(comps), "kept" if keep else "1"))
    stat = Counter()
    rows = []
    rnd = random.Random(7)
    for U in comps:
        x = C.state[U]
        row = dec[U]
        S = [e["V"] for e in row["source_summands"]]
        # (H1) independently
        q0xx, cxx = q0pair(C.adj, x, x)
        neg = [c for c in cxx if c["delta"] < 0]
        cV = {}
        for V in S + [U]:
            tot = 0
            for st, co in C.types[V]["combination"]:
                tot += int(co) * q0pair(C.adj, L.parse(st), x)[0]
            cV[V] = tot
        h1 = (q0xx == 1 + len(S)) and not neg and all(v == 1 for v in cV.values())
        stat["(H1) certified by own coset counts: %s" % h1] += 1
        g, infos = B.build(U)
        if g is None:
            stat["FORMULA FAILED"] += 1
            log("U=%d FAILED %s" % (U, infos))
            continue
        gs = P.json_element(x, C.P0["g_json"][U])
        tests = B.T(x) + [P.R(sum(rnd.randint(-2, 2) * P.y[rnd.randrange(C.L)] ** rnd.randint(0, 3)
                                  for _ in range(4))) for _ in range(2)]
        # separating tests: h = f.b_V (f in M_{t_V} resp. M_{s_V}) satisfies h.eps_V = h (b_V a_V = lambda g)
        for V in S:
            aa, bb, lam, _ = B._split_cache[(U, V)]
            sV = C.state[V]
            tests += [h for h in (bb(f) for f in B.T(sV)) if h != 0][:2]
        eq = all(g(f) == gs(f) for f in tests)
        idem = all(g(g(f)) == g(f) for f in tests[:6])
        # separation
        sep_T = any(g(f) != 0 for f in tests)
        sep_V = {}
        for V in S:
            aa, bb, lam, _ = B._split_cache[(U, V)]
            sep_V[V] = any(bb(aa(f)) != 0 for f in tests)
        sep = sep_T and all(sep_V.values())
        stat["formula == stored on tests: %s" % eq] += 1
        stat["formula idempotent on tests: %s" % idem] += 1
        stat["separating tests (every coordinate seen): %s" % sep] += 1
        stat["separating tests (every summand coordinate seen; T coordinate then follows from idempotency): %s" % all(sep_V.values())] += 1
        for V, inf in infos.items():
            kind = "whole" if C.whole[V] else "complement"
            stat["%s summand: lambda = %s" % (kind, inf["lam"] if not keep else ("+-monomial" if is_signed_monomial(P, inf["lamobj"]) else "OTHER: " + inf["lam"]))] += 1
            if C.whole[V]:
                stat["whole summand: cosets delta<=0 %s" % inf["cosets_le0"]] += 1
                stat["whole summand: b a = lam g_t on tests %s" % inf["b a = lam g_t on tests"]] += 1
            else:
                h3 = all(n == 0 for (dl, n) in inf["cosets_le0 x->s_V"] + inf["cosets_le0 s_V->x"] if dl == 0)
                stat["complement summand: (H3) all delta=0 cosets x<->s_V inversion-free: %s" % h3] += 1
                stat["complement summand: #delta=0 cosets x->s_V = %d, s_V->x = %d, any delta<0: %s" % (
                    sum(1 for (dl, n) in inf["cosets_le0 x->s_V"] if dl == 0),
                    sum(1 for (dl, n) in inf["cosets_le0 s_V->x"] if dl == 0),
                    any(dl < 0 for (dl, n) in inf["cosets_le0 x->s_V"] + inf["cosets_le0 s_V->x"]))] += 1
                stat["complement summand: first coset works (a idx %s, b idx %s)" % (inf.get("a coset index"), inf.get("b coset index"))] += 1
                stat["complement summand: b a = lam g_V on tests %s" % inf["b a = lam g_V on tests"]] += 1
        ctl = {}
        if controls:
            for j in range(len(S)):
                for kind in ("double", "omit"):
                    gc, _ = B.build(U, control=(kind, j), cache=False)
                    det = gc is None or not all(gc(f) == gs(f) for f in tests)
                    stat["control %s summand: detected %s" % (kind, det)] += 1
            # delta = 2 control: only for WHOLE summands having a delta = 2 coset (the complement branch of split()
            # ignores the control -- an earlier version counted those as 'not detected', R35 report §3.1)
            wj = [j for j, V in enumerate(S) if C.whole[V]
                  and any(c["delta"] == 2 for c in L.double_cosets(C.adj, x, C.state[V]))]
            if not wj:
                stat["control delta=2 coset: not applicable (no whole summand with a delta = 2 coset)"] += 1
            else:
                j = rnd.choice(wj)
                gc, info_c = B.build(U, control=("delta2", j), cache=False)
                if gc is None:
                    stat["control delta=2 coset: detected (b'a' not a non-zero constant multiple of g_t)"] += 1
                else:
                    det = not all(gc(f) == gs(f) for f in tests)
                    stat["control delta=2 coset in place of delta=0: formula changes, detected %s" % det] += 1
        rows.append(dict(U=U, x=L.fmt(x), S=S, q0xx=q0xx, cV={str(k): v for k, v in cV.items()}, h1=h1, equal=eq,
                         idempotent=idem, separating=sep, sep_T=sep_T, unseen=[V for V in S if not sep_V[V]],
                         lam={str(V): inf["lam"] for V, inf in infos.items()},
                         info={str(V): {k: (v if isinstance(v, (int, str, bool, type(None))) else str(v))
                                        for k, v in inf.items()} for V, inf in infos.items()}))
        log("U=%d |S|=%d (H1) %s  formula==stored %s  idempotent %s  separating %s (T seen %s, unseen summands %s)  lambdas %s" % (
            U, len(S), h1, eq, idem, sep, sep_T, [V for V in S if not sep_V[V]], [infos[V]["lam"] for V in S]))
    for k, v in sorted(stat.items()):
        log("  %5d  %s" % (v, k))
    out = os.path.join(L.CK, "R35_data", "idem_%s_%s%s%s.json" % (case, "params" if keep else "p1",
                                                                    "_ctl" if controls else "",
                                                                    ("_types" + a[a.index("--types") + 1].replace(",", "_"))
                                                                    if "--types" in a else ""))
    json.dump(dict(case=case, keep=keep, rows=rows, stats=dict(stat)), open(out, "w"), indent=0)
    log("done")


def is_signed_monomial(P, lam_str):
    lam = lam_str
    try:
        n, d = lam.numerator(), lam.denominator()
    except AttributeError:
        return False
    return len(n.monomials()) == 1 and len(d.monomials()) == 1 and abs(n.coefficients()[0] / d.coefficients()[0]) == 1


if __name__ == "__main__":
    main()
