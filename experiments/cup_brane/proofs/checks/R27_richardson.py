"""
R27 -- the Richardson IH formula (27.6) for Gr(2,4) (and Gr(2,5), Gr(3,6) if asked), recomputed from scratch.

(a) 27's formula, as stated:  IP(R(u,w))(s) = sum_{u <= x <= w, x in W^P} P_{x,w}(s) s^{l(x)-l(u)} P_{w0 x, w0 u}(1/s),
    with P_{x,w} := P_{x, w_max} (KL polynomials of S_n; w_max = maximal representative = IC stalk of the G/P Schubert
    variety X_{wP} at xP), P_{w0x,w0u} := P_{w0 x, w0 u} (w0 u is a maximal representative since u is minimal).
(b) Proudfoot, arXiv:1712.01250, Thm 4.3 + Remark 4.4 (G/B):  Z_{xw}(t) = sum_{x<=y<=w} P_{y,w}(t) t^{l(y)-l(x)}
    P_{w0y,w0x}(1/t) is the IH Poincare polynomial of the Richardson variety X_w cap X^x of G/B.  The preimage of
    R_P(u,w) in G/B is R_B(u, w w0P) (u minimal, w w0P maximal), a Zariski-locally trivial P/B-bundle, so
    IP(R_P(u,w)) = Z_{u, w w0P} / P(P/B).
(c) 23's geometric model data (23_data/hyp_A4.json): the component with fixed points [u,w] and dim l(w)-l(u).
KL polynomials of S_n computed here by the standard recursion (no import from 27).

    python3 R27_richardson.py [n k]     (default 4 2)
"""
import sys, os, json, itertools
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
k = int(sys.argv[2]) if len(sys.argv) > 2 else 2

perms = list(itertools.permutations(range(1, n + 1)))


def length(w):
    return sum(1 for i in range(n) for j in range(i + 1, n) if w[i] > w[j])


def bruhat_leq(x, w):
    for i in range(1, n + 1):
        a = sorted(x[:i])
        b = sorted(w[:i])
        if any(p > q for p, q in zip(a, b)):
            return False
    return True


def lmul(i, w):          # s_i w : swap values i, i+1
    return tuple(i + 1 if a == i else i if a == i + 1 else a for a in w)


L = {w: length(w) for w in perms}
LEQ = {(x, w): bruhat_leq(x, w) for x in perms for w in perms}
w0 = tuple(range(n, 0, -1))


def padd(p, q, c=1, shift=0):
    out = defaultdict(int, p)
    for e, a in q.items():
        out[e + shift] += c * a
    return {e: a for e, a in out.items() if a}


KL = {}
for w in sorted(perms, key=lambda w: L[w]):
    for x in perms:
        if not LEQ[(x, w)]:
            KL[(x, w)] = {}
            continue
        if x == w:
            KL[(x, w)] = {0: 1}
            continue
        # s with s w < w (left descent)
        s = next(i for i in range(1, n) if L[lmul(i, w)] < L[w])
        v = lmul(s, w)
        sx = lmul(s, x)
        c = 1 if L[sx] < L[x] else 0
        p = {}
        p = padd(p, KL.get((sx, v), {}), 1, 1 - c)
        p = padd(p, KL.get((x, v), {}), 1, c)
        for z in perms:
            if L[lmul(s, z)] < L[z] and LEQ[(x, z)] and LEQ[(z, v)] and z != v:
                pz = KL[(z, v)]
                d = L[v] - L[z]
                if d % 2 == 1 and pz.get((d - 1) // 2, 0):
                    mu = pz[(d - 1) // 2]
                    p = padd(p, KL[(x, z)], -mu, (L[w] - L[z]) // 2)
        KL[(x, w)] = p
assert all(c >= 0 for p in KL.values() for c in p.values())


def coset_key(w):
    return frozenset(w[:k])


minrep, maxrep = {}, {}
for w in perms:
    kk = coset_key(w)
    if kk not in minrep or L[w] < L[minrep[kk]]:
        minrep[kk] = w
    if kk not in maxrep or L[w] > L[maxrep[kk]]:
        maxrep[kk] = w
WP = sorted(minrep.values(), key=lambda w: L[w])
lw0P = max(L[w] for w in perms if coset_key(w) == frozenset(range(1, k + 1)))
PB = defaultdict(int)
for w in perms:
    if coset_key(w) == frozenset(range(1, k + 1)):
        PB[L[w]] += 1


def ev(p, inv=False, shift=0):
    return {(-e if inv else e) + shift: a for e, a in p.items()}


def mul(p, q):
    out = defaultdict(int)
    for e1, a in p.items():
        for e2, b in q.items():
            out[e1 + e2] += a * b
    return {e: a for e, a in out.items() if a}


def divide(p, q):
    """exact polynomial division p / q (dicts, non-negative exponents)"""
    p = dict(p)
    out = {}
    dq = max(q)
    while p:
        dp = max(p)
        if dp < dq:
            return None
        c = p[dp] / q[dq]
        if c != int(c):
            return None
        out[dp - dq] = int(c)
        p = padd(p, q, -int(c), dp - dq)
    return out


def tolist(p):
    if not p:
        return []
    return [p.get(e, 0) for e in range(max(p) + 1)]


def Z(x, w):     # Proudfoot, G/B
    tot = {}
    for y in perms:
        if LEQ[(x, y)] and LEQ[(y, w)]:
            tot = padd(tot, mul(KL[(y, w)], ev(KL[(lmul_w0(y), lmul_w0(x))], True, L[y] - L[x])))
    return tot


def lmul_w0(y):
    return tuple(n + 1 - a for a in y)


# 23's data (Gr(2,4) only, if present)
comps = None
fn = os.path.join(HERE, "23_data", "hyp_A%d.json" % n)
if k == 2 and os.path.exists(fn):
    comps = json.load(open(fn))["comps"]

lab = lambda w: "".join(str(a) for a in sorted(w[:k]))
npairs = agree_P = agree_23 = found_23 = 0
rows = []
for u in WP:
    for w in WP:
        if not LEQ[(u, w)]:
            continue
        npairs += 1
        wmax = maxrep[coset_key(w)]
        f27 = {}
        for x in WP:
            if LEQ[(u, x)] and LEQ[(x, w)]:
                f27 = padd(f27, mul(KL[(x, wmax)], ev(KL[(lmul_w0(x), lmul_w0(u))], True, L[x] - L[u])))
        zb = Z(u, wmax)
        fP = divide(zb, dict(PB))
        ok = fP == f27
        agree_P += ok
        r23 = None
        if comps is not None:
            fixed = {lab(x) for x in WP if LEQ[(u, x)] and LEQ[(x, w)]}
            cand = [c for c in comps if set(c["per"]) == fixed and c["dimK"] == L[w] - L[u]]
            if len(cand) == 1:
                found_23 += 1
                r23 = cand[0]["ip"]
                agree_23 += (tolist(f27) == r23)
        rows.append((lab(u), lab(w), tolist(f27), tolist(fP) if fP is not None else None, r23))
print("Gr(%d,%d): %d Bruhat pairs u <= w in W^P" % (k, n, npairs))
print("(27.6) = Proudfoot's G/B formula / P(P/B) (P(P/B) = %s): %d / %d" % (tolist(PB), agree_P, npairs))
if comps is not None:
    print("(27.6) = IP of 23's component with the same fixed points and dimension: %d / %d (component found for %d)"
          % (agree_23, npairs, found_23))
for r in rows:
    print("  R(%s, %s): (27.6) %s ; Proudfoot/P(P/B) %s ; 23 %s" % r)
