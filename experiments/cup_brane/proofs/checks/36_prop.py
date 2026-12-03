#!/usr/bin/env python3
"""36 (front 36, end-to-end) -- VERBATIM COPY of 34_prop.py (front 34, working copy of 2026-12-03 12:40, SHA-256 prefix
6690af2e61762bef), copied 2026-12-03; only changes: imports 36_lib34 (frozen copy of 34_lib) instead of 34_lib, and data
directory 34_data -> 36_data (inputs cartan/rule, prediction files, output recon).
"""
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

    sage -python 34_prop.py CASE [--e1 12] [--cap 16] [--partial] [--bounds] [--branch K] [--resume RECON]
                            [--elim-every N] [--pred NAME] [--tag TAG] [--oracle FILE]
                            [--seed-wrong-D T] [--seed-wrong-c3 T,W] [--force-bit J,V] [--no-rule]
  --bounds: step 2' (rank interval at pairs whose diagonal spaces are unknown);
  --branch K: if the propagation stalls with a remaining sign freedom of dimension <= K, branch on it (each branch pins
              one more bit and is propagated; inconsistent branches are discarded; S cap slice = union of the leaves);
  --resume RECON: take over the certified D's and pinned bits of an earlier run of the same input (same slice).
"""
import os
import sys
import json
import gzip
import time
import hashlib
import copy
import pickle
from fractions import Fraction
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib  # noqa: E402
L = importlib.import_module("36_lib34")
log = L.log


def inputs_sig():
    """the options that change the input or the deductions of round 0 (for checkpoint compatibility)"""
    a = sys.argv
    keep = []
    for k in ("--no-rule", "--partial", "--bounds", "--seed-wrong-D", "--seed-wrong-c3", "--oracle", "--e1"):
        if k in a:
            i = a.index(k)
            keep.append(k)
            if k not in ("--no-rule", "--partial", "--bounds") and i + 1 < len(a):
                keep.append(a[i + 1])
    return [a[1]] + keep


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
        pf = os.path.join(HERE, "36_data", "pred_%s.txt" % pred)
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
        spec = arg("--seed-wrong-D").split(",")
        T = int(spec[0])
        assert C.D[T] is not None and C.Dsrc[T] == "rule 32.8", "control needs a covered type with a rule space"
        D0 = C.D[T]
        dD = len(D0)
        cand = [int(spec[1])] if len(spec) > 1 else sorted(set(u for r in D0 for u in r))
        for U in cand:
            D2 = [{u: (-c if u == U else c) for u, c in r.items()} for r in D0]
            if L.qrank(D2 + D0) > dD:
                C.D[T] = D2
                gauge_like = C.D[U] is not None and [T] in C.components(U)
                log("CONTROL: D(%d) replaced by the space with the sign of the 2-cycle through %d flipped (%s)" % (
                    T, U, "GAUGE-LIKE: {%d} is a singleton component of D(%d), so this is a sign change of the input, "
                    "not an error" % (T, U) if gauge_like else "not a gauge change: %d lies in a component of size >= 2 "
                    "of D(%d), or D(%d) is unknown" % (T, U, U)))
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
    # ---------------------------------------------------------------- engine
    if "--compress" in sys.argv:
        L.Solver.COMPRESS = True
        log("elimination above %.1e bits by RANDOM COMPRESSION (sound; pins may be missed; reported freedom is an upper "
            "bound)" % L.Solver.DENSE_LIMIT)
    E = Engine(C, S, e1, cap, bounds="--bounds" in sys.argv, elim=arg("--elim-every", 400, int))
    E.slice = len(F)
    if "--resume" in sys.argv:
        E.resume(arg("--resume"))
    elif "--load-round0" in sys.argv:
        fn = arg("--load-round0")
        with open(fn, "rb") as f:
            ck = pickle.load(f)
        assert ck["slice"] == E.slice and ck["nb"] == C.nb and ck["argv_inputs"] == inputs_sig(), "checkpoint mismatch"
        S = E.S = ck["S"]
        E.stats, E.deferred, E.waiting, E.bdone, E.bdeferred, E.nonaff = (
            ck["stats"], ck["deferred"], ck["waiting"], ck["bdone"], ck["bdeferred"], ck["nonaff"])
        log("ROUND 0 LOADED from checkpoint %s (same input and options; written by an earlier run): %d equations, "
            "residual %d, waiting %d, deferred %d" % (fn, S.neq, len(S.res), len(E.waiting), len(E.deferred)))
    else:
        E.round0()
        if "--save-round0" in sys.argv:
            fn = arg("--save-round0")
            with open(fn, "wb") as f:
                pickle.dump(dict(slice=E.slice, nb=C.nb, argv_inputs=inputs_sig(), S=E.S, stats=E.stats,
                                 deferred=E.deferred, waiting=E.waiting, bdone=E.bdone, bdeferred=E.bdeferred,
                                 nonaff=E.nonaff), f, protocol=4)
            log("round-0 checkpoint written to %s" % fn)
    E.rounds("main")
    st = E.summary("main")
    K = arg("--branch", 0, int)
    leaves = []
    if K and not st["complete"] and not E.S.inconsistent and st["free_dim"] and 0 < st["free_dim"] <= K:
        log("BRANCHING on the remaining %d-dimensional sign freedom (every branch = one more pinned bit; a branch is "
            "discarded only on an inconsistency; S cap slice = union of the surviving leaves)" % st["free_dim"])
        leaves = E.branch(0, K, "")
        alive = [lv for lv in leaves if lv["status"] != "inconsistent"]
        log("BRANCHING RESULT: %d leaves, %d inconsistent, %d complete, %d stalled" % (
            len(leaves), sum(1 for lv in leaves if lv["status"] == "inconsistent"),
            sum(1 for lv in leaves if lv["status"] == "complete"), sum(1 for lv in leaves if lv["status"] == "stalled")))
        for k, lv in enumerate(alive):
            log("   surviving leaf %d %s: %s" % (k, lv["label"], {x: lv[x] for x in ("status", "known", "unpinned",
                                                                               "free_dim", "existence_nbad")}))
            if lv["status"] == "complete":
                lv["engine"].save(case, (tag + "_" if tag else "") + "leaf%d" % k, lv["summary"])
        if len(alive) == 1 and alive[0]["status"] == "complete":
            log("UNIQUE: exactly one branch survives and it is complete -> S cap slice is a single point")
    E.save(case, tag, st)


class Engine:
    def __init__(self, C, S, e1, cap, bounds=False, elim=400):
        self.C, self.S, self.e1, self.cap, self.bounds, self.elim = C, S, e1, cap, bounds, elim
        self.stats = Counter()
        self.nonaff = []
        self.deferred = {}
        self.bdeferred = {}
        self.bdone = set()
        self.waiting = set()
        self.zcache = {}
        self.history = []
        self.D = C.D
        self.Dsrc = C.Dsrc
        self.rnd = 0
        self.slice = 0

    def activate(self):
        self.C.D, self.C.Dsrc = self.D, self.Dsrc
        self.C.reset_comps()

    def copy(self):
        e = Engine(self.C, copy.deepcopy(self.S), self.e1, self.cap, self.bounds, self.elim)
        e.stats = Counter(self.stats)
        e.nonaff = list(self.nonaff)
        e.deferred, e.bdeferred, e.bdone = dict(self.deferred), dict(self.bdeferred), set(self.bdone)
        e.waiting = set(self.waiting)
        e.zcache = dict(self.zcache)
        e.history = list(self.history)
        e.D, e.Dsrc = dict(self.D), dict(self.Dsrc)
        e.rnd, e.slice = self.rnd, self.slice
        return e

    # ------------------------------------------------------------ pair processing
    def projection(self, p):
        S = self.S
        y0 = 0
        groups = defaultdict(int)
        for t, j in enumerate(p.inv):
            r, par = S.find(j)
            if par:
                y0 |= 1 << t
            if r != S.Z:
                groups[r] |= 1 << t
        return y0, list(groups.values())

    def process(self, p, capx):
        C, S, stats = self.C, self.S, self.stats
        if not p.inv:
            stats["pairs without bits"] += 1
            return "nobits"
        Gp = C.local_gauge(p)
        y0, Pb = self.projection(p)
        if not Pb:
            stats["pairs fully pinned before enumeration"] += 1
        st, res = L.enumerate_pair(p, Gp, y0, Pb, capx, stats)
        if st == "big":
            self.deferred[(p.T, p.W)] = res
            return "big"
        if st == "empty":
            stats["EMPTY admissible set (inconsistent)"] += 1
            S.inconsistent += 1
            if len(self.nonaff) < 10:
                self.nonaff.append(("empty", p.T, p.W))
            return "empty"
        eqs, affine, nadm, e = res
        stats["enumerated, affine" if affine else "enumerated, NOT affine"] += 1
        if not affine and len(self.nonaff) < 10:
            self.nonaff.append(("nonaffine", p.T, p.W, nadm, e))
        for h, rhs in eqs:
            S.add([p.inv[t] for t in range(len(p.inv)) if (h >> t) & 1], rhs)
        self.deferred.pop((p.T, p.W), None)
        return "ok"

    def process_bounded(self, p, capx):
        """--bounds (34 §2, step 2'): pair with unknown diagonal space(s), those rows dropped; for EVERY candidate the
        rank of the remaining rows lies in [r0 - sum dim D(X), r0]; the affine hull of the bits satisfying this is a valid
        set of equations."""
        C, S, stats = self.C, self.S, self.stats
        if not p.inv:
            return
        lo = p.r0 - sum(C.dimD[X] for X in p.missing)
        Gp = C.local_gauge(p)
        y0, Pb = self.projection(p)
        st, res = L.enumerate_pair(p, Gp, y0, Pb, capx, stats, lo=lo)
        if st == "big":
            self.bdeferred[(p.T, p.W)] = res
            return
        self.bdone.add((p.T, p.W))
        self.bdeferred.pop((p.T, p.W), None)
        if st == "empty":
            stats["EMPTY admissible set (bounded pair; inconsistent)"] += 1
            S.inconsistent += 1
            return
        eqs, affine, nadm, e = res
        stats["bounded pair enumerated, affine" if affine else "bounded pair enumerated, NOT affine"] += 1
        for h, rhs in eqs:
            S.add([p.inv[t] for t in range(len(p.inv)) if (h >> t) & 1], rhs)

    def pinned_count(self):
        S = self.S
        return sum(1 for j in range(self.C.nb) if S.find(j)[0] == S.Z)

    # ------------------------------------------------------------ round 0 / resume
    def round0(self):
        C, S = self.C, self.S
        t0 = time.time()
        npairs = 0
        for T in range(C.n):
            for p in C.pairs_from(T):
                npairs += 1
                if p.missing:
                    self.waiting.add((p.T, p.W))
                    if self.bounds:
                        self.process_bounded(p, self.e1)
                    continue
                self.process(p, self.e1)
            if S.inconsistent and "--stop-on-inconsistency" in sys.argv:
                log("   round 0: INCONSISTENCY detected while processing source %d (pairs so far %d; %s); stopping" % (
                    T, npairs, dict(self.stats)))
                return
            if T % self.elim == self.elim - 1:
                t1 = time.time()
                rk = S.eliminate_residual()
                log("   round 0: source %d / %d; pairs %d; pinned bits %d / %d; deferred %d; residual eqs %d (rank %d; "
                    "core rows/cols, peeled, extra free %s; elimination %.0f s); inconsistent %d; %s (%.0f s)" % (
                        T + 1, C.n, npairs, self.pinned_count(), C.nb, len(self.deferred), len(S.res), rk,
                        getattr(S, "last_core", None), time.time() - t1, S.inconsistent, dict(self.stats),
                        time.time() - t0))
        log("round 0 done: pairs joined by 3-paths %d; waiting for unknown D's %d; deferred (enumeration > 2^%d) %d; "
            "equations %d, residual %d; pinned bits %d / %d; inconsistent %d; %s (%.0f s)" % (
                npairs, len(self.waiting), self.e1, len(self.deferred), S.neq, len(S.res), self.pinned_count(), C.nb,
                S.inconsistent, dict(self.stats), time.time() - t0))

    def resume(self, fn):
        """start from the deductions of an earlier run (its recon file: certified D's and pinned bits, both valid
        consequences of the same input in the same slice), then re-collect the equations of every pair that contains a
        bit not pinned there (they were collected in the earlier run as well)."""
        C, S = self.C, self.S
        t0 = time.time()
        rec = L.jload(fn)
        nD = 0
        for Ts, rows in rec["D"].items():
            T = int(Ts)
            if C.D[T] is None:
                C.D[T] = [{int(U): Fraction(c) for U, c in r} for r in rows]
                C.Dsrc[T] = "resumed: " + (rec["Dsrc"].get(Ts) or "?")
                nD += 1
        C.reset_comps()
        assert rec["slice"] == self.slice, "different slice"
        nb = 0
        for j, ch in enumerate(rec["bits"]):
            if ch != "?":
                S.add([j], int(ch))
                nb += 1
        unp = set(j for j, ch in enumerate(rec["bits"]) if ch == "?")
        npairs = nre = 0
        for T in range(C.n):
            for p in C.pairs_from(T):
                npairs += 1
                if p.missing:
                    self.waiting.add((p.T, p.W))
                    continue
                if any(j in unp for j in p.inv):
                    nre += 1
                    self.process(p, self.cap)
        S.eliminate_residual()
        log("RESUMED from %s: %d certified D's and %d pinned bits taken over; %d pairs re-collected (of %d); waiting %d; "
            "pinned bits now %d / %d; inconsistent %d (%.0f s)" % (fn, nD, nb, nre, npairs, len(self.waiting),
                                                                  self.pinned_count(), C.nb, S.inconsistent,
                                                                  time.time() - t0))

    # ------------------------------------------------------------ rounds
    def do_elim(self):
        """global exact elimination of the residual system, or (--local MAXEQ) the sound local pinning around the bits
        that the certificate step needs (34_lib.Solver.local_pin), followed by a sweep over all unpinned bits"""
        C, S = self.C, self.S
        if "--local" not in sys.argv:
            if "--elim-once-per-round" in sys.argv and getattr(self, "_elim_round", None) == self.rnd:
                return
            self._elim_round = self.rnd
            t0 = time.time()
            S.eliminate_residual()
            if time.time() - t0 > 60:
                log("      elimination: %.0f s; core %s; compressed eliminations so far %d" % (
                    time.time() - t0, getattr(S, "last_core", None), L.Solver.compressed_calls))
            return
        maxeq = arg("--local", 4000, int)
        t0 = time.time()
        n = 0
        k = 0
        for T in range(C.n):
            if C.known(T):
                continue
            k += 1
            seeds = set()
            for pr in [(T, W) for W in C.N[T] if C.known(W)] + [(X, T) for X in C.N[T] if C.known(X)]:
                seeds.update(C.pair(*pr).inv)
            if any(S.find(j)[0] != S.Z for j in seeds):
                n += S.local_pin(seeds, maxeq)
            if k % 100 == 0:
                log("      local pinning: %d unknown types done, %d roots newly pinned (%.0f s)" % (k, n, time.time() - t0))
        unp = [j for j in range(C.nb) if S.find(j)[0] != S.Z]
        for k in range(0, len(unp), 200):
            chunk = [j for j in unp[k:k + 200] if S.find(j)[0] != S.Z]
            if chunk:
                n += S.local_pin(chunk, maxeq)
            if k % 20000 == 0:
                log("      local sweep: %d / %d unpinned bits visited, %d roots newly pinned (%.0f s)" % (
                    k, len(unp), n, time.time() - t0))
        log("   local pinning (subsystems of <= %d equations): %d roots newly pinned; unpinned bits now %d (%.0f s)" % (
            maxeq, n, sum(1 for j in range(C.nb) if S.find(j)[0] != S.Z), time.time() - t0))

    def rounds(self, label):
        C, S = self.C, self.S
        nT = C.n
        while True:
            self.rnd += 1
            rnd = self.rnd
            t0 = time.time()
            self.do_elim()
            nd0 = len(self.deferred)
            for kk, (T, W) in enumerate(sorted(self.deferred, key=lambda k: self.deferred[k])):
                self.process(C.pair(T, W), self.cap)
                if kk % 1000 == 999:
                    log("      deferred pairs: %d / %d processed (%.0f s)" % (kk + 1, nd0, time.time() - t0))
            nb0 = 0
            if self.bounds:
                todo = sorted((self.waiting - self.bdone) | set(self.bdeferred))
                nb0 = len(todo)
                for (T, W) in todo:
                    if (T, W) in self.waiting:
                        self.process_bounded(C.pair(T, W), self.cap)
                self.do_elim()
            new = {}
            cstat = Counter()
            for T in range(nT):
                if C.known(T):
                    continue
                dD = C.dimD[T]
                prs = [(T, W) for W in C.N[T] if C.known(W)] + [(X, T) for X in C.N[T] if C.known(X)]
                inside, cont = [], []
                for pr in prs:
                    if (T, pr) in self.zcache:
                        Z, m = self.zcache[(T, pr)]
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
                        self.zcache[(T, pr)] = (Z, m)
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
                    new[T] = (Lo, "certificate (sum), round %d%s" % (rnd, (" " + label) if label != "main" else ""))
                    continue
                if cont:
                    I = cont[0]
                    for Z in cont[1:]:
                        I = L.intersect(I, Z) if I else []
                    if len(I) == dD and (not Lo or L.qrank(I + Lo) == dD):
                        new[T] = (I, "certificate (intersection), round %d%s" % (
                            rnd, (" " + label) if label != "main" else ""))
                        continue
                    if Lo and len(I) >= dD and L.qrank(I + Lo) != len(I):
                        cstat["INCONSISTENT: lower bound not inside upper bound"] += 1
                        S.inconsistent += 1
                        continue
                cstat["not certified"] += 1
            for T, (D, why) in new.items():
                C.D[T] = D
                C.Dsrc[T] = why
            C.reset_comps()
            nuse = 0
            for (T, W) in sorted(self.waiting):
                p = C.pair(T, W)
                if not p.missing:
                    self.waiting.discard((T, W))
                    self.bdone.discard((T, W))
                    self.bdeferred.pop((T, W), None)
                    nuse += 1
                    self.process(p, self.cap)
            self.do_elim()
            nk = sum(1 for T in range(nT) if C.known(T))
            pc = self.pinned_count()
            self.history.append((label, rnd, len(new), nk, pc, len(self.deferred), S.inconsistent))
            log("%sround %d: deferred processed %d (left %d); bounded pairs processed %d; newly certified D's %d (%s); "
                "known %d / %d; pairs newly usable %d (still waiting %d); pinned bits %d / %d; residual eqs %d; "
                "inconsistent %d; certificate stats %s (%.0f s)" % (
                    "" if label == "main" else "[%s] " % label, rnd, nd0, len(self.deferred), nb0, len(new),
                    dict(Counter(w.split(",")[0] for _, w in new.values())), nk, nT, nuse, len(self.waiting), pc, C.nb,
                    len(S.res), S.inconsistent, dict(cstat), time.time() - t0))
            if S.inconsistent:
                log("%sINCONSISTENCY detected" % ("" if label == "main" else "[%s] " % label))
                return
            if not new and nd0 == len(self.deferred) and nuse == 0 and not (self.bounds and nb0):
                return
            if self.rnd > 60:
                return

    # ------------------------------------------------------------ summary, branching, output
    def summary(self, label, existence=True):
        C, S = self.C, self.S
        nT = C.n
        unknownD = [T for T in range(nT) if not C.known(T)]
        unp = [j for j in range(C.nb) if S.find(j)[0] != S.Z]
        if S.inconsistent:
            fd = -1
        elif "--local" in sys.argv and len(S.res) > 50000:
            fd = None            # a global elimination of a residual this large is what --local avoids
        else:
            fd = S.free_dim()
        unp = [j for j in range(C.nb) if S.find(j)[0] != S.Z]
        complete = (not unknownD and not unp and not S.inconsistent)
        out = dict(complete=complete, unknownD=unknownD, unpinned=unp, free_dim=fd, inconsistent=S.inconsistent,
                   known=nT - len(unknownD), existence_nbad=None)
        log("%sFINAL: known D %d / %d (unknown: %d, of them complements %d); pinned bits %d / %d; dimension of the "
            "remaining sign freedom in the slice %s; deferred pairs %d; waiting pairs %d; inconsistent %d; "
            "non-affine/empty examples %s" % (
                "" if label == "main" else "[%s] " % label, nT - len(unknownD), nT, len(unknownD),
                sum(1 for T in unknownD if not C.whole[T]), C.nb - len(unp), C.nb, fd, len(self.deferred),
                len(self.waiting), S.inconsistent, self.nonaff))
        if label == "main":
            log("stats %s" % dict(self.stats))
        if complete and existence:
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
            out["existence_nbad"] = len(bad)
            out["existence_bad"] = bad[:100]
            log("%sEXISTENCE CHECK: dim A_3 of R' = [q^3]C' at %d of %d pairs (exact over Q); failures %s (%.0f s)" % (
                "" if label == "main" else "[%s] " % label, npr - len(bad), npr, bad[:10], time.time() - t0))
        return out

    def branch(self, depth, K, label):
        leaves = []
        unp = [j for j in range(self.C.nb) if self.S.find(j)[0] != self.S.Z]
        j = unp[0]
        for v in (0, 1):
            lab = label + ("," if label else "") + "b%d=%d" % (j, v)
            e = self.copy()
            e.activate()
            e.S.add([j], v)
            e.S.eliminate_residual()
            if not e.S.inconsistent:
                e.rounds(lab)
            if e.S.inconsistent:
                log("[%s] branch inconsistent (discarded)" % lab)
                leaves.append(dict(label=lab, status="inconsistent", known=None, unpinned=None, free_dim=None,
                                   existence_nbad=None))
                continue
            sm = e.summary(lab)
            if sm["complete"]:
                status = "complete" if not sm["existence_nbad"] else "complete but EXISTENCE FAILS"
                leaves.append(dict(label=lab, status=status, known=sm["known"], unpinned=0, free_dim=0,
                                   existence_nbad=sm["existence_nbad"], engine=e, summary=sm))
            elif depth + 1 < K and sm["free_dim"] and sm["free_dim"] > 0:
                leaves.extend(e.branch(depth + 1, K, lab))
            else:
                leaves.append(dict(label=lab, status="stalled", known=sm["known"], unpinned=len(sm["unpinned"]),
                                   free_dim=sm["free_dim"], existence_nbad=None))
        self.activate()
        return leaves

    def save(self, case, tag, st):
        C, S = self.C, self.S
        nT = C.n
        self.activate()
        out = dict(case=case, tag=tag, complete=st["complete"], history=self.history, slice=self.slice, nb=C.nb,
                   unknownD=st["unknownD"], unpinned=st["unpinned"][:2000], nunpinned=len(st["unpinned"]),
                   free_dim=st["free_dim"], inconsistent=S.inconsistent, existence_nbad=st.get("existence_nbad"),
                   existence_bad=st.get("existence_bad"),
                   Dsrc={str(T): C.Dsrc.get(T) for T in range(nT) if C.known(T)},
                   D={str(T): [[[U, str(c)] for U, c in sorted(r.items())] for r in C.D[T]] for T in range(nT)
                      if C.known(T)},
                   bits="".join(str(S.pinned(j)) if S.pinned(j) is not None else "?" for j in range(C.nb)))
        fn = os.path.join(HERE, "36_data", "recon_%s%s.json.gz" % (case, ("_" + tag) if tag else ""))
        with gzip.open(fn, "wt") as f:
            json.dump(out, f)
        log("RESULT %s%s: complete %s; written %s" % (case, (" [" + tag + "]") if tag else "", st["complete"], fn))


if __name__ == "__main__":
    main()
