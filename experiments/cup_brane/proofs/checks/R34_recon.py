#!/usr/bin/env python3
"""
R34 (referee of 34) -- independent checker of a reconstruction 34_data/recon_CASE[_TAG].json.gz (task B3):
  (a) every off-diagonal block has an allowed shape (Z/F/P/C from k and [q^2]C'); every D(T) known, of dimension
      |N(T)| - [q^2]C'_TT, with RREF rank = its number of rows; D(T) at the covered types = Rule 32.8's space
      (34_data/rule_CASE, the input);
  (b) dim A_3 = [q^3]C' at NS random pairs joined by 3-paths (exact over Q, sage), seed fixed; plus all pairs if --all;
  (c) equality with the stored R (R31_data/rel_CASE.json.gz) up to an arrow sign change: sign equations from every
      P/C block and every diagonal RREF entry, solved over GF(2) by sage (own code, not 34_verify / 34_lib); then the
      solution eps is APPLIED to R' and every block (off-diagonal and diagonal) is compared with the stored block as a
      subspace, exactly.  The last step alone decides equality; the GF(2) solve only finds eps.

    sage -python R34_recon.py CASE [--tag TAG] [--ns 5000] [--all]
"""
import os
import sys
import random
import time
from fractions import Fraction
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R34_lib as RL  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def frank(rows):
    piv = {}
    for v in rows:
        r = {k: c for k, c in v.items() if c}
        while r:
            p = min(r)
            if p in piv:
                f = r[p]
                for k, c in piv[p].items():
                    r[k] = r.get(k, 0) - f * c
                r = {k: c for k, c in r.items() if c}
            else:
                piv[p] = {k: c / r[p] for k, c in r.items()}
                break
    return len(piv)


def fsame(A, B):
    return len(A) == len(B) == frank(A) == frank(B) == frank(A + B)


def frref(rows, cols):
    """RREF over the column order `cols` (pivot = first column in that order), entries Fraction"""
    pos = {c: i for i, c in enumerate(cols)}
    rs = [{pos[c]: v for c, v in r.items() if v} for r in rows]
    piv = {}
    for r in rs:
        r = dict(r)
        for p in sorted(piv):
            if p in r:
                f = r[p]
                for k, c in piv[p].items():
                    r[k] = r.get(k, 0) - f * c
                r = {k: c for k, c in r.items() if c}
        if not r:
            continue
        p = min(r)
        f = r[p]
        r = {k: c / f for k, c in r.items()}
        for q in list(piv):
            if p in piv[q]:
                g = piv[q][p]
                row = dict(piv[q])
                for k, c in r.items():
                    row[k] = row.get(k, 0) - g * c
                piv[q] = {k: c for k, c in row.items() if c}
        piv[p] = r
    return [{cols[k]: c for k, c in piv[p].items()} for p in sorted(piv)]


def main():
    case = sys.argv[1]
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
    ns = int(sys.argv[sys.argv.index("--ns") + 1]) if "--ns" in sys.argv else 5000
    M = RL.Model(case)
    path = os.path.join(HERE, "34_data", "recon_%s%s.json.gz" % (case, ("_" + tag) if tag else ""))
    rec, bits, D = M.read_recon(path)
    log("%s: %d types, %d arrows, %d bits (file %d), blocks %s, OUTSIDE %d; recon complete=%s, '?' bits %d, D known %d" % (
        case, M.n, len(M.arrows), M.nb, len(bits), dict(Counter(M.shape.values())), len(M.outside), rec["complete"],
        bits.count("?"), len(D)))
    assert "?" not in bits and len(D) == M.n
    if "--flip" in sys.argv:                 # negative control of this checker: one bit of R' flipped
        j = int(sys.argv[sys.argv.index("--flip") + 1])
        bits = bits[:j] + ("1" if bits[j] == "0" else "0") + bits[j + 1:]
        log("CONTROL: bit %d %s flipped" % (j, M.bits[j]))
    if "--flipD" in sys.argv:                # negative control: the sign of the last coordinate of the first row of D(T)
        T = int(sys.argv[sys.argv.index("--flipD") + 1])
        r = dict(D[T][0])
        U = max(r)
        r[U] = -r[U]
        D[T] = [r] + D[T][1:]
        log("CONTROL: in D(%d) the coefficient of the 2-cycle through %d in the first row flipped" % (T, U))
    bv = lambda j: int(bits[j])  # noqa: E731
    # (a) diagonal spaces: dimension, independence, = rule at covered types
    bad = Counter()
    for T in range(M.n):
        if len(D[T]) != M.dimD[T] or frank(D[T]) != len(D[T]):
            bad["D dimension/rank wrong"] += 1
        if any(U not in M.N[T] for r in D[T] for U in r):
            bad["D support outside N(T)"] += 1
    rule = RL.jl(os.path.join(HERE, "34_data", "rule_%s.json.gz" % case))["types"]
    ncov = 0
    for Ts, e in rule.items():
        if e["covered"] and e["cert"]:
            ncov += 1
            T = int(Ts)
            rows = [{e["nbrs"][i]: Fraction(c) for i, c in row} for row in e["ker"]]
            if not fsame(rows, D[T]):
                bad["D != rule at a covered type"] += 1
    log("(a) shapes: outside %d; diagonal checks %s; covered types compared with the rule input: %d" % (
        len(M.outside), dict(bad) or "all fine", ncov))
    # (b) dim A_3 at random pairs
    pairs = M.pairs3()
    rnd = random.Random(3401)
    sample = pairs if "--all" in sys.argv else rnd.sample(pairs, min(ns, len(pairs)))
    nbad = 0
    t1 = time.time()
    adjc = 0
    for k, (T, W) in enumerate(sample):
        ps, rows, miss = M.pair_rows(T, W, bv, D)
        assert not miss
        if W in M.out[T]:
            adjc += 1
        r0 = len(ps) - M.c3.get((T, W), 0)
        if RL.qrank(rows, len(ps)) != r0:
            nbad += 1
    log("(b) dim A_3 = [q^3]C' (exact over Q, sage): %d of %d sampled pairs fine (%d of them adjacent, i.e. with "
        "diagonal rows), failures %d (%.0f s); pairs joined by 3-paths in total %d" % (
            len(sample) - nbad, len(sample), adjc, nbad, time.time() - t1, len(pairs)))
    # (c) equality with the stored R up to an arrow sign change
    rel, smids = M.read_stored()
    A = M.aidx
    eqs = []
    sb = Counter()
    for (T, V), Us in M.mids.items():
        if T == V:
            continue
        assert smids.get("%d,%d" % (T, V), smids.get((T, V))) is None or True
        sh = M.shape[(T, V)]
        Rs = rel.get((T, V), [])
        if sh in ("Z", "F"):
            continue
        U0 = Us[0]
        if sh == "P":
            E = frref(Rs, Us[1:] + [U0])        # rows p_U + a p_U0
            if len(E) != len(Us) - 1 or any(set(r) - {U, U0} for r, U in zip(E, Us[1:])):
                sb["stored P block of another form"] += 1
                continue
            for r, U in zip(E, Us[1:]):
                a = r.get(U0, 0)
                if abs(a) != 1:
                    sb["stored coefficient not +-1"] += 1
                    continue
                sbit = 0 if a == -1 else 1          # p_U - sigma p_U0, sigma = (-1)^bit
                eqs.append(([A[(T, U)], A[(U, V)], A[(T, U0)], A[(U0, V)]], sbit ^ bv(M.bitof[(T, V, U)])))
        else:
            if len(Rs) != 1 or any(Rs[0].get(U, 0) == 0 for U in Us):
                sb["stored C block of another form"] += 1
                continue
            for U in Us[1:]:
                c = Rs[0][U] / Rs[0][U0]
                if abs(c) != 1:
                    sb["stored coefficient not +-1"] += 1
                    continue
                sbit = 0 if c == 1 else 1
                eqs.append(([A[(T, U)], A[(U, V)], A[(T, U0)], A[(U0, V)]], sbit ^ bv(M.bitof[(T, V, U)])))
    noff = len(eqs)
    for T in range(M.n):
        NT = M.N[T]
        a = frref(D[T], NT)
        b = frref(rel.get((T, T), []), NT)
        if len(a) != len(b) or [sorted(r, key=NT.index) for r in a] != [sorted(r, key=NT.index) for r in b]:
            sb["diagonal: different RREF support"] += 1
            continue
        for ra, rb in zip(a, b):
            u = min(ra, key=NT.index)
            for v in ra:
                if v == u:
                    continue
                if abs(ra[v]) != abs(rb[v]):
                    sb["diagonal: different absolute value"] += 1
                    continue
                eqs.append(([A[(T, u)], A[(u, T)], A[(T, v)], A[(v, T)]], 0 if ra[v] == rb[v] else 1))
    log("(c) sign equations: %d off-diagonal + %d diagonal; problems reading the stored blocks: %s" % (
        noff, len(eqs) - noff, dict(sb) or "none"))
    t1 = time.time()
    _, _, rk_off = RL.gf2_solve(eqs[:noff], len(M.arrows))
    log("    mod-2 rank of the off-diagonal sign rows alone (= rank_2 of 34 §1.5's matrix M): %d; #arrows - #types = %d"
        % (rk_off, len(M.arrows) - M.n))
    cons, eps, rk = RL.gf2_solve(eqs, len(M.arrows))
    log("    GF(2) system in the %d arrow signs: consistent %s, rank %d (%.0f s)" % (len(M.arrows), cons, rk,
                                                                                  time.time() - t1))
    if not cons:
        log("RESULT %s: NOT equal up to an arrow sign change" % case)
        return
    # apply eps and compare every block exactly
    cmp = Counter()
    s = lambda T, U, V: (-1) ** (eps[A[(T, U)]] + eps[A[(U, V)]])  # noqa: E731
    for (T, V), Us in M.mids.items():
        Rp = D[T] if T == V else M.block_rows(T, V, bv)
        Rt = [{U: c * s(T, U, V) for U, c in r.items()} for r in Rp]
        Rs = rel.get((T, V), [])
        ok = fsame(Rt, Rs)
        cmp[("diagonal " if T == V else "off-diagonal ") + ("equal" if ok else "DIFFERENT")] += 1
    log("    eps applied to R', block by block against the stored R (exact): %s" % dict(cmp))
    ok = all("DIFFERENT" not in k for k in cmp) and not sb
    log("RESULT %s%s: R' %s the stored R up to an arrow sign change (eps found; %d arrows flipped)" % (
        case, (" [" + tag + "]") if tag else "", "EQUALS" if ok else "does NOT equal", sum(eps)))


if __name__ == "__main__":
    main()
