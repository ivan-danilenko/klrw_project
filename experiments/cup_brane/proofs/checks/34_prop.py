#!/usr/bin/env python3
"""
34 -- JOINT PROPAGATION of the off-diagonal signs and the diagonal relation spaces (front 34), PRODUCTS-FREE.

Input (34_lib.Case): C' mod q^4 from the states (34_cartan.py), the shapes of the off-diagonal relations from (k, [q^2]C')
by Conjecture 31.3 (+-1 normalisation), D(T) by Rule 32.8 at the covered types (34_rule.py), D = 0 / D = all where
dim D(T) = |N(T)| - [q^2]C'_TT forces it.  NOTHING ELSE: no stored relation, no product, no stored complex.

Unknowns: one absolute sign bit per off-diagonal coefficient beyond the first of a (P) or (C) block; D(T) at every other
type.  Candidate set S = all (bits, D) with these shapes / known D's such that dim A_3(T,W) = [q^3]C'_TW at every pair.
Gauge: the group G_0 of arrow sign changes preserving D(T) at the types known at the start acts on S.
SLICE: the bits at the pivot positions F of an echelon basis of G_0's image on the bits are set to 0; every G_0-orbit meets
the slice exactly once.  The goal is to show  S cap slice = {one point}  (then S = G_0 . R', R' the point), i.e. R is
determined up to isomorphism by the input.

Steps (every step is a valid deduction for EVERY candidate in the slice; nothing is guessed):
  (a) sign equations: at every pair whose diagonal spaces are known, the admissible set of its bits inside the current
      projection of the solution space is computed EXACTLY (enumeration of a complement of the projected local gauge;
      R31 §3.1's invariance argument) and its affine hull is added as GF(2) equations (valid even if it is not affine);
  (b) certificate (R31 §5.3, R32 §6) at an unknown T, from the pairs (T,W), (X,T) whose other end is known and whose bits
      are all pinned: dim(D(T) cap Z) = rank(other rows) + dim D(T) - (#3-paths - [q^3]C') is a NUMBER read off the
      input; D(T) = sum of the Z inside it, or = intersection of the Z containing it, when the dimension matches;
  (c) repeat until nothing changes.  Then: all bits pinned and all D known => S cap slice = {R'}; otherwise the residual
      freedom is reported.  Finally R' is checked to lie in S (dim A_3 = [q^3]C' at every pair, exact over Q).

    python3 34_prop.py CASE [--e1 12] [--cap 16] [--partial] [--pred NAME] [--tag TAG]
                            [--seed-wrong-D T] [--seed-wrong-c3 T,W] [--force-bit J,V] [--no-rule]
"""
import os
import sys
import json
import gzip
import time
import hashlib
from fractions import Fraction
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib  # noqa: E402
L = importlib.import_module("34_lib")
log = L.log


def arg(name, default=None, conv=str):
    a = sys.argv
    return conv(a[a.index(name) + 1]) if name in a else default


def main():
    case = sys.argv[1]
    e1 = arg("--e1", 12, int)
    cap = arg("--cap", 16, int)
    tag = arg("--tag", "")
    pred = arg("--pred")
    log("command: python3 34_prop.py " + " ".join(sys.argv[1:]))
    if pred:
        pf = os.path.join(HERE, "34_data", "pred_%s.txt" % pred)
        data = open(pf, "rb").read()
        log("PREDICTION FILE %s  SHA-256 %s" % (pf, hashlib.sha256(data).hexdigest()))
        for line in data.decode().splitlines():
            log("   | " + line)
    C = L.Case(case, use_rule=("--no-rule" not in sys.argv), partial=("--partial" in sys.argv))
    nT = C.n
    log("%s: %d types (%d whole, %d complements), %d arrows, %d covered; %d sign bits; shapes %s; outside the shape "
        "rule: %d" % (case, nT, sum(C.whole), nT - sum(C.whole), len(C.arrows), len(C.covered), C.nb,
                      dict(Counter(s[0] for s in C.shape.values())), len(C.outside)))
    if C.outside:
        log("   shape rule FAILS at %s (no template possible; stop)" % C.outside[:10])
        return
    # ---------------------------------------------------------------- negative controls (input corruptions)
    if "--seed-wrong-D" in sys.argv:
        T = arg("--seed-wrong-D", None, int)
        assert C.D[T] is not None and C.Dsrc[T] == "rule 32.8", "control needs a covered type with a rule space"
        D0 = C.D[T]
        dD = len(D0)
        for U in sorted(set(u for r in D0 for u in r)):
            D2 = [{u: (-c if u == U else c) for u, c in r.items()} for r in D0]
            if L.qrank(D2 + D0) > dD:
                C.D[T] = D2
                log("CONTROL: D(%d) replaced by the space with the sign of the 2-cycle through %d flipped" % (T, U))
                break
        else:
            log("CONTROL: no sign flip changes D(%d); control void" % T)
    if "--seed-wrong-c3" in sys.argv:
        T, W = (int(x) for x in arg("--seed-wrong-c3").split(","))
        C.c3[(T, W)] = C.c3.get((T, W), 0) + 1
        log("CONTROL: [q^3]C'_(%d,%d) increased by 1" % (T, W))
    if "--oracle" in sys.argv:
        # EXTRA INPUT TAKEN FROM THE STORED TRUTH (34_oracle.py): D(T) at the listed types -- an experiment on what
        # minimal extra input would unstick the propagation; a run with it is NOT products-free and is labelled so.
        of = arg("--oracle")
        orc = L.jload(of)
        for Ts, rows in orc["D"].items():
            T = int(Ts)
            if C.D[T] is None:
                C.D[T] = [{int(U): Fraction(c) for U, c in r} for r in rows]
                C.Dsrc[T] = "ORACLE (stored truth)"
        log("ORACLE INPUT from %s: D(T) from the stored relations at %d types %s -- this run is NOT products-free" % (
            of, len(orc["D"]), sorted(int(t) for t in orc["D"])[:20]))
    known0 = [T for T in range(nT) if C.known(T)]
    src = Counter(C.Dsrc[T] for T in known0)
    log("known diagonal spaces at the start: %d (%s); unknown: %d (complements %d, whole %d); partial-rule types "
        "available: %d (used: %s)" % (len(known0), dict(src), nT - len(known0),
                                      sum(1 for T in range(nT) if not C.known(T) and not C.whole[T]),
                                      sum(1 for T in range(nT) if not C.known(T) and C.whole[T]), len(C.partial),
                                      C.use_partial))
    # ---------------------------------------------------------------- gauge G_0 and the slice
    t0 = time.time()
    extra = {T: rows for T, rows in C.partial.items() if not C.known(T)} if C.use_partial else {}
    if extra:
        log("partial rule used: D(T) cap Q^{whole nbrs} given at %d uncovered whole types (the gauge must preserve "
            "these subspaces; they enter the certificate's lower bound)" % len(extra))
    gens, nedges, nclasses = C.global_gauge_images(known0, extra)
    piv = {}
    for kind, info, v in gens:
        while v:
            h = v.bit_length() - 1
            if h in piv:
                v ^= piv[h]
            else:
                piv[h] = v
                break
    F = sorted(piv)
    log("gauge G_0 (sign changes preserving the %d known D's): %d edges, %d classes -> %d generators; image on the "
        "bits: dim %d; slice = %d bits set to 0 (%.0f s)" % (len(known0), nedges, nclasses, len(gens), len(F), len(F),
                                                             time.time() - t0))
    del gens, piv
    S = L.Solver(C.nb)
    for j in F:
        S.add([j], 0)
    if "--force-bit" in sys.argv:
        j, v = (int(x) for x in arg("--force-bit").split(","))
        S.add([j], v)
        log("CONTROL: bit %d %s forced to %d" % (j, C.bits[j], v))
    stats = Counter()
    nonaff = []
    done = set()            # pairs whose equations were collected on the full projection (never revisited)
    deferred = {}           # (T,W) -> e

    def projection(p):
        y0 = 0
        groups = defaultdict(int)
        for t, j in enumerate(p.inv):
            r, par = S.find(j)
            if par:
                y0 |= 1 << t
            if r != S.Z:
                groups[r] |= 1 << t
        return y0, list(groups.values())

    def process(p, capx):
        if not p.inv:
            stats["pairs without bits"] += 1
            return "nobits"
        Gp = C.local_gauge(p)
        y0, Pb = projection(p)
        if not Pb:
            stats["pairs fully pinned before enumeration"] += 1
        st, res = L.enumerate_pair(p, Gp, y0, Pb, capx, stats)
        if st == "big":
            deferred[(p.T, p.W)] = res
            return "big"
        if st == "empty":
            stats["EMPTY admissible set (inconsistent input)"] += 1
            S.inconsistent += 1
            if len(nonaff) < 10:
                nonaff.append(("empty", p.T, p.W))
            return "empty"
        eqs, affine, nadm, e = res
        stats["enumerated, affine" if affine else "enumerated, NOT affine"] += 1
        if not affine and len(nonaff) < 10:
            nonaff.append(("nonaffine", p.T, p.W, nadm, e))
        for h, rhs in eqs:
            S.add([p.inv[t] for t in range(len(p.inv)) if (h >> t) & 1], rhs)
        deferred.pop((p.T, p.W), None)
        done.add((p.T, p.W))
        return "ok"

    def pinned_count():
        return sum(1 for j in range(C.nb) if S.find(j)[0] == S.Z)

    # ---------------------------------------------------------------- round 0: every pair with known diagonal spaces
    t0 = time.time()
    npairs = 0
    waiting = set()          # pairs with an unknown diagonal space
    for T in range(nT):
        for p in C.pairs_from(T):
            npairs += 1
            if p.missing:
                waiting.add((p.T, p.W))
                continue
            process(p, e1)
        if T % 300 == 299:
            t1 = time.time()
            rk = S.eliminate_residual()
            log("   round 0: source %d / %d; pairs %d; pinned bits %d / %d; deferred %d; residual eqs %d (rank %d, "
                "elimination %.0f s); inconsistent %d; %s (%.0f s)" % (
                    T + 1, nT, npairs, pinned_count(), C.nb, len(deferred), len(S.res), rk, time.time() - t1,
                    S.inconsistent, dict(stats), time.time() - t0))
    log("round 0 done: pairs joined by 3-paths %d; waiting for unknown D's %d; deferred (enumeration > 2^%d) %d; "
        "equations %d, residual %d; pinned bits %d / %d; inconsistent %d; %s (%.0f s)" % (
            npairs, len(waiting), e1, len(deferred), S.neq, len(S.res), pinned_count(), C.nb, S.inconsistent,
            dict(stats), time.time() - t0))
    # ---------------------------------------------------------------- rounds
    rnd = 0
    zcache = {}
    history = []
    while True:
        rnd += 1
        t0 = time.time()
        S.eliminate_residual()
        # (a) deferred pairs on the current projection
        nd0 = len(deferred)
        for (T, W) in sorted(deferred, key=lambda k: deferred[k]):
            process(C.pair(T, W), cap)
        # (b) certificates
        new = {}
        cstat = Counter()
        for T in range(nT):
            if C.known(T):
                continue
            dD = C.dimD[T]
            prs = [(T, W) for W in C.N[T] if C.known(W)] + [(X, T) for X in C.N[T] if C.known(X)]
            inside, cont = [], []
            for pr in prs:
                if (T, pr) in zcache:
                    Z, m = zcache[(T, pr)]
                else:
                    p = C.pair(*pr)
                    sg = {}
                    ok = True
                    for j in p.inv:
                        v = S.pinned(j)
                        if v is None:
                            ok = False
                            break
                        sg[j] = v
                    if not ok:
                        cstat["pair skipped: bits not pinned"] += 1
                        continue
                    Z, ro = L.zspace(C, T, p, sg)
                    m = ro + dD - p.r0
                    zcache[(T, pr)] = (Z, m)
                if m < 0 or m > min(len(Z), dD) or m < dD + len(Z) - len(C.N[T]):
                    cstat["INCONSISTENT dim(D cap Z)"] += 1
                    S.inconsistent += 1
                    continue
                if Z and m == len(Z):
                    inside.extend(Z)
                if m == dD:
                    cont.append(Z)
            if C.use_partial and T in C.partial:
                inside.extend(C.partial[T])
            Lo = L.span_rows(inside) if inside else []
            if len(Lo) > dD:
                cstat["INCONSISTENT: lower bound larger than dim D"] += 1
                S.inconsistent += 1
                continue
            if len(Lo) == dD:
                new[T] = (Lo, "certificate (sum), round %d" % rnd)
                continue
            if cont:
                I = cont[0]
                for Z in cont[1:]:
                    I = L.intersect(I, Z) if I else []
                if len(I) == dD and (not Lo or L.qrank(I + Lo) == dD):
                    new[T] = (I, "certificate (intersection), round %d" % rnd)
                    continue
            cstat["not certified"] += 1
        for T, (D, why) in new.items():
            C.D[T] = D
            C.Dsrc[T] = why
        C.reset_comps()
        # (c) pairs that became usable
        nuse = 0
        for (T, W) in sorted(waiting):
            p = C.pair(T, W)
            if not p.missing:
                waiting.discard((T, W))
                nuse += 1
                process(p, cap)
        S.eliminate_residual()
        nk = sum(1 for T in range(nT) if C.known(T))
        pc = pinned_count()
        history.append((rnd, len(new), nk, pc, len(deferred), S.inconsistent))
        log("round %d: deferred processed %d (left %d); newly certified D's %d (%s); known %d / %d; pairs newly usable %d "
            "(still waiting %d); pinned bits %d / %d; residual eqs %d; inconsistent %d; certificate stats %s (%.0f s)" % (
                rnd, nd0, len(deferred), len(new), dict(Counter(w.split(",")[0] for _, w in new.values())), nk, nT,
                nuse, len(waiting), pc, C.nb, len(S.res), S.inconsistent, dict(cstat), time.time() - t0))
        if S.inconsistent:
            log("INCONSISTENCY detected (the input admits no solution in the slice)")
            break
        if not new and nd0 == len(deferred) and nuse == 0:
            break
        if rnd > 40:
            break
    # ---------------------------------------------------------------- final state
    unknownD = [T for T in range(nT) if not C.known(T)]
    unp = [j for j in range(C.nb) if S.find(j)[0] != S.Z]
    fd = S.free_dim()
    log("FINAL: known D %d / %d (unknown: %d, of them complements %d); pinned bits %d / %d; dimension of the remaining "
        "sign freedom in the slice %d; deferred pairs %d; waiting pairs %d; inconsistent %d; non-affine/empty examples %s"
        % (nT - len(unknownD), nT, len(unknownD), sum(1 for T in unknownD if not C.whole[T]), C.nb - len(unp), C.nb, fd,
           len(deferred), len(waiting), S.inconsistent, nonaff))
    log("stats %s" % dict(stats))
    complete = (not unknownD and not unp and not S.inconsistent)
    out = dict(case=case, tag=tag, complete=complete, history=history, slice=len(F), nb=C.nb,
               unknownD=unknownD, unpinned=unp[:2000], nunpinned=len(unp), free_dim=fd, inconsistent=S.inconsistent,
               Dsrc={str(T): C.Dsrc.get(T) for T in range(nT) if C.known(T)},
               D={str(T): [[[U, str(c)] for U, c in sorted(r.items())] for r in C.D[T]] for T in range(nT) if C.known(T)},
               bits="".join(str(S.pinned(j)) if S.pinned(j) is not None else "?" for j in range(C.nb)))
    # ---------------------------------------------------------------- existence: R' satisfies every degree-3 number
    if complete:
        t0 = time.time()
        bad = []
        sg = {j: S.pinned(j) for j in range(C.nb)}
        npr = 0
        for T in range(nT):
            for p in C.pairs_from(T):
                npr += 1
                rows = [dict(r) for r in p.rows]
                for j, ents in p.ent.items():
                    if sg[j]:
                        for (i, k) in ents:
                            rows[i][k] = -rows[i][k]
                if L.qrank(rows) != p.r0:
                    bad.append((T, p.W))
        out["existence_bad"] = bad[:100]
        out["existence_nbad"] = len(bad)
        log("EXISTENCE CHECK: dim A_3 of R' = [q^3]C' at %d of %d pairs (exact over Q); failures %s (%.0f s)" % (
            npr - len(bad), npr, bad[:10], time.time() - t0))
    fn = os.path.join(HERE, "34_data", "recon_%s%s.json.gz" % (case, ("_" + tag) if tag else ""))
    with gzip.open(fn, "wt") as f:
        json.dump(out, f)
    log("RESULT %s%s: complete %s; written %s" % (case, (" [" + tag + "]") if tag else "", complete, fn))


if __name__ == "__main__":
    main()
