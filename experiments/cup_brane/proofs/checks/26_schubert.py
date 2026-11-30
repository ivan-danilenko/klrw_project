#!/usr/bin/env python3
"""
26 (round 2) -- intersection cohomology Poincare polynomials IP(X_mu) of the Schubert varieties of a minuscule G/P, by the
parabolic Kazhdan-Lusztig basis (pure python3), and the test of 24 Prop. 24.6 against a terms file: the 2|W/W_P| - 1
types of Irr T^+- have Ext = t^{codim X_mu} IP(X_mu)(t^2).

Parabolic module (Soergel 1997 conventions; H_s^2 = 1 + (v^-1 - v) H_s, C_s = H_s + v), left module on the orbit W.omega
(weights mu of V(omega); mu <-> x in W^J with x omega = mu, l(mu) = ht(omega - mu)):
    C_s M_mu = M_{s mu} + v M_mu        if <mu, a_s^v> = 1   (s mu longer)
    C_s M_mu = M_{s mu} + v^-1 M_mu     if <mu, a_s^v> = -1  (s mu shorter)
    C_s M_mu = (v + v^-1) M_mu          if <mu, a_s^v> = 0   (module M, induced from the trivial H_J-module)
KL basis: underline M_mu = M_mu + sum_{nu < mu} m_{nu,mu} M_nu, self-dual, m in v Z[v]; built as C_s underline M_{mu'} minus
the v^0-parts.  Stalks: P_{nu,mu}(q) with m_{nu,mu}(v) = v^{l(mu)-l(nu)} P_{nu,mu}(v^-2); IP(X_mu) = sum_nu q^{l(nu)} P_{nu,mu}(q).
Checked on Gr(2,4) (the singular divisor: IP = 1 + 2q + 2q^2 + q^3) and against round 1's Gr(3,6) and OGr(5,10) data.

    python3 26_schubert.py CASE [TERMSFILE]
"""
import os
import sys
import json
import gzip
import importlib
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole")


def orbit(case):
    C = case.C
    n = len(C)
    start = tuple(1 if i == case.k - 1 else 0 for i in range(n))      # fundamental-weight coordinates
    ell = {start: 0}
    fr = [start]
    while fr:
        new = []
        for mu in fr:
            for i in range(n):
                if mu[i] == 1:
                    nu = tuple(mu[j] - C[i][j] for j in range(n))
                    if nu not in ell:
                        ell[nu] = ell[mu] + 1
                        new.append(nu)
        fr = new
    return ell


def s_act(case, i, mu):
    return tuple(mu[j] - mu[i] * case.C[i][j] for j in range(len(mu)))


def lpoly_add(a, b, c=1):
    out = dict(a)
    for k, x in b.items():
        out[k] = out.get(k, 0) + c * x
        if out[k] == 0:
            del out[k]
    return out


def kl_basis(case):
    """dict mu -> {nu: m_{nu,mu} as {power of v: coeff}}"""
    ell = orbit(case)
    order = sorted(ell, key=lambda m: ell[m])
    KL = {}
    top = order[0]
    KL[top] = {top: {0: 1}}
    n = len(case.C)
    for mu in order[1:]:
        # s with <mu, a_s> = -1: mu = s mu', l(mu') = l(mu) - 1
        i = [j for j in range(n) if mu[j] == -1][0]
        mup = s_act(case, i, mu)
        assert ell[mup] == ell[mu] - 1
        res = {}
        for nu, p in KL[mup].items():
            c = nu[i]
            snu = s_act(case, i, nu)
            if c == 1:          # C_s M_nu = M_{s nu} + v M_nu
                res[snu] = lpoly_add(res.get(snu, {}), p)
                res[nu] = lpoly_add(res.get(nu, {}), {k + 1: x for k, x in p.items()})
            elif c == -1:       # C_s M_nu = M_{s nu} + v^-1 M_nu
                res[snu] = lpoly_add(res.get(snu, {}), p)
                res[nu] = lpoly_add(res.get(nu, {}), {k - 1: x for k, x in p.items()})
            else:               # (v + v^-1) M_nu
                res[nu] = lpoly_add(res.get(nu, {}), {k + 1: x for k, x in p.items()})
                res[nu] = lpoly_add(res.get(nu, {}), {k - 1: x for k, x in p.items()})
        res = {k: v for k, v in res.items() if v}
        assert res.get(mu) == {0: 1}, (mu, res.get(mu))
        # subtract v^0 parts at lower nu, longest first
        for nu in sorted(res, key=lambda x: -ell[x]):
            if nu == mu or nu not in res:
                continue
            c0 = res[nu].get(0, 0)
            if c0:
                for nu2, p2 in KL[nu].items():
                    res[nu2] = lpoly_add(res.get(nu2, {}), p2, -c0)
                res = {k: v for k, v in res.items() if v}
        for nu, p in res.items():
            if nu != mu:
                assert all(k >= 1 for k in p), (mu, nu, p)
        KL[mu] = res
    return ell, KL


def ip_polys(case):
    ell, KL = kl_basis(case)
    out = {}
    for mu, row in KL.items():
        IP = Counter()
        for nu, p in row.items():
            d = ell[mu] - ell[nu]
            for k, x in p.items():
                assert (d - k) % 2 == 0
                IP[ell[nu] + (d - k) // 2] += x
        out[mu] = (ell[mu], [IP[i] for i in range(ell[mu] + 1)])
    return out


def main():
    name = sys.argv[1]
    case = W.Case(name)
    ips = ip_polys(case)
    N = max(l for l, _ in ips.values())
    rs = sum(1 for l, P in ips.values() if P == P[::-1])
    print("%s: %d Schubert varieties, dim G/P = %d; IP palindromic for all: %s; rationally smooth (P = IP palindromic and "
          "Poincare palindromic): see below" % (name, len(ips), N, all(P == P[::-1] for l, P in ips.values())))
    for mu, (l, P) in sorted(ips.items(), key=lambda x: x[1][0]):
        print("   l = %2d  IP = %s" % (l, P))
    if len(sys.argv) > 2:
        f = sys.argv[2]
        d = json.load(gzip.open(f, "rt") if f.endswith(".gz") else open(f))
        H = d.get("hmax", 2 * N)
        mult = Counter(tuple(t["ext"][:H + 1]) for t in d["types"])
        ok = 0
        fails = []
        for mu, (l, P) in ips.items():
            poly = [0] * (H + 1)
            for i, x in enumerate(P):
                if N - l + 2 * i <= H:
                    poly[N - l + 2 * i] += x
            need = 1 if l == N else 2
            if mult.get(tuple(poly), 0) >= need:
                ok += 1
            else:
                fails.append((l, P, mult.get(tuple(poly), 0)))
        print("24 Prop. 24.6 against %s (levels h <= %d): t^codim IP(X_mu)(t^2) occurs with multiplicity >= 2 (top: >= 1) for "
              "%d of %d Schubert varieties%s" % (os.path.basename(f), H, ok, len(ips), ("; FAILS %s" % fails[:4]) if fails
                                                 else ""))


if __name__ == "__main__":
    main()
