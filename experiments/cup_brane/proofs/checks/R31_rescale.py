#!/usr/bin/env python3
"""
R31 -- can a rescaling of the arrows make the DIAGONAL coefficients +-1 as well (31 §1.3: "whether an arrow rescaling
removes [a coefficient 2] was not tested")?  From R31_data/rel_CASE.json.gz (canonical normalisation).

Unknowns: l_alpha = log|lambda_alpha| (alpha -> lambda_alpha alpha), one rational unknown per arrow and per prime p.
Constraints (all must hold for p = 2, 3, 5, 7):
  off-diagonal: every off-diagonal coefficient ratio stays of absolute value 1 (it is 1 in the canonical normalisation):
      l(T,U) + l(U,V) - l(T,U0) - l(U0,V) = 0;
  diagonal: every stored relation row of D(T) (a fundamental circuit of the 2-cycles) gets coefficients of equal absolute
      value: for the 2-cycle c_U = alpha_TU alpha_UT with coefficient a_U,
      l(T,U) + l(U,T) - l(T,U0) - l(U0,T) = v_p(|a_U / a_U0|).
Consistency of A l = b over Q, decided by ranks modulo two primes (rank[A|b] = rank A modulo both).  Inconsistent => no
rescaling makes those diagonal circuits +-1 while keeping the off-diagonal +-1; then a witness: a minimal set of
equations whose combination is 0 = non-zero.

    python3 R31_rescale.py CASE
"""
import os
import sys
import json
import gzip
from fractions import Fraction
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from R31_lib import log  # noqa: E402

PR = [2147483647, 2147483629]


def vp(q, p):
    q = Fraction(q)
    n, d = abs(q.numerator), q.denominator
    e = 0
    while n % p == 0:
        n //= p
        e += 1
    while d % p == 0:
        d //= p
        e -= 1
    return e


def consistent(rows, nvar, P):
    """rows: list of (dict var->int, rhs int); returns (rank A, rank [A|b]) mod P"""
    piv = {}
    rkA = 0
    incons = 0
    for (r, b) in rows:
        r = {k: v % P for k, v in r.items() if v % P}
        b %= P
        while r:
            k = max(r)
            if k in piv:
                pr, pb = piv[k]
                f = r[k]
                for kk, vv in pr.items():
                    r[kk] = (r.get(kk, 0) - f * vv) % P
                    if not r[kk]:
                        del r[kk]
                b = (b - f * pb) % P
            else:
                inv = pow(r[k], P - 2, P)
                piv[k] = ({kk: vv * inv % P for kk, vv in r.items()}, b * inv % P)
                rkA += 1
                break
        else:
            if b:
                incons += 1
    return rkA, incons


def main():
    case = sys.argv[1]
    with gzip.open(os.path.join(HERE, "R31_data", "rel_%s.json.gz" % case), "rt") as f:
        d = json.load(f)
    arrows = [tuple(a) for a in d["arrows"]]
    aidx = {a: i for i, a in enumerate(arrows)}
    mids = {tuple(int(x) for x in k.split(",")): v for k, v in d["mids"].items()}
    rel = {tuple(int(x) for x in k.split(",")): [{int(U): Fraction(a) for U, a in r} for r in v]
           for k, v in d["rel"].items()}
    off = []
    diag = defaultdict(list)    # prime -> rows
    vals = Counter()
    for (T, V), Us in mids.items():
        R = rel[(T, V)]
        if T != V:
            k = len(Us)
            b = k - len(R)
            if b in (0, k) or k < 2:
                continue
            U0 = Us[0]
            for U in Us[1:]:
                r = Counter()
                for e in ((T, U), (U, V)):
                    r[aidx[e]] += 1
                for e in ((T, U0), (U0, V)):
                    r[aidx[e]] -= 1
                off.append(({k_: v for k_, v in r.items() if v}, 0))
        else:
            for row in R:
                Ur = sorted(row)
                U0 = Ur[0]
                for U in Ur[1:]:
                    ratio = abs(row[U] / row[U0])
                    vals[str(ratio)] += 1
                    r = Counter()
                    for e in ((T, U), (U, T)):
                        r[aidx[e]] += 1
                    for e in ((T, U0), (U0, T)):
                        r[aidx[e]] -= 1
                    for p in (2, 3, 5, 7):
                        diag[p].append(({k_: v for k_, v in r.items() if v}, vp(ratio, p)))
    log("%s: %d arrows; %d off-diagonal ratio equations; diagonal ratio equations %d, |ratios| %s" % (
        case, len(arrows), len(off), len(diag[2]), dict(vals)))
    log("   rank of the off-diagonal |ratio| system: %s (mod the two primes); #arrows - #types = %d" % (
        [consistent(off, len(arrows), P)[0] for P in PR], len(arrows) - len(set(a for a, _ in arrows))))
    for p in (2, 3, 5, 7):
        if not any(b for _, b in diag[p]):
            log("   prime %d: no diagonal ratio involves %d" % (p, p))
            continue
        out = []
        for P in PR:
            rk0, inc0 = consistent(off, len(arrows), P)
            rk, inc = consistent(off + diag[p], len(arrows), P)
            out.append((rk0, rk, inc))
        log("   prime %d: rank(off-diagonal) %s, rank(all) %s, inconsistent rows %s (mod the two primes)" % (
            p, [o[0] for o in out], [o[1] for o in out], [o[2] for o in out]))
        log("   => %s" % ("a rescaling making these diagonal circuits +-1 EXISTS (for this prime)" if all(o[2] == 0 for o in out)
                          else "NO rescaling makes all these diagonal circuits +-1 while keeping the off-diagonal +-1"))


if __name__ == "__main__":
    main()
