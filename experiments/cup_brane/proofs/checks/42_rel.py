"""
42 -- the LOCAL pipeline of front 39 (39_rel.py, read and rewritten; SHA-256 printed by `python3 42_lib.py sha`) on the
WALKER engine of 42_lib, with the non-recursive complement idempotents of 42_idem.  Same three kinds of block, same
normalisation (the 2-paths are the products Z_TU Z_UV of the explicit arrow elements; whole arrows = the unique delta = 1
push-pull, complement ends = Rule SHORT with kappa = 1), same rules:
  (W) T != V whole: delta = 2 cosets D: s_T -> s_V (b of them; (H-a) min delta >= 1 checked); N = class coefficients of
      the Psi_D at the classes of the d_D (base point); coordinates x(U) = c(U) N^-1, constant over the value sets
      (rational reconstruction); R(T, V) = left kernel of X over Q;
  (D) T = V whole: as (W) plus the run-sum part p_R of the identity component (a linear form in the run sums, solved on
      >= 3 #runs + 8 points (q, g) -- walker started at g -- and consistent there); D(T) = left kernel over Q; also the
      identity-component kernel D_id(T) on the same points, compared;
  (C) T or V a complement: class coefficients of the 2-paths at the base point (T != V) or at random points (T = V),
      more points added while the rank is below b = [q^2]C'_TV (evaluation can only lower the rank); random projection
      to b + 8 columns; R = left kernel mod P, reconstructed; CERTIFIED by rank = b.
Stored per block (for a later exact certificate): kind, middles, b, the coordinate matrix X (W, D; exact rationals),
rank, certificate, the relation rows (rationals), the evaluation points (value-set seed 39 and Q; start points g).
Arrow choices (coset d per arrow) and idempotent coefficients are stored with the run.

    python3 42_rel.py CASE (--types a:b | --sample N | --list FILE) [--compare] [--Q Q] [--seed S] [--tag NAME]
           [--pred FILE] [--c2 FILE] [--idem FILE[,FILE]] [--out PATH] [--kinds W,D,C,S] [--QD Q']
           [--retry N] [--QR Q'']                                   (after R42: retries of flagged blocks)
(D_6 omega_6: --QD 8 is required for the D blocks and the C blocks with T = V -- see the comment in main, 42 §4.3.)
Output: 42_data/rel_<case>_<tag>.json.gz, or PATH (production chunks: under the production root); meta.idem holds only
the idempotents used by the stored blocks.

CHANGES AFTER R42 (2026-12-04, front-42 fixer; logs of this script that started before 2026-12-04 03:30 ran the version
of commit 8ab99be without them):
  * [repair 1] PER-BLOCK FAILURE FLAG.  A block whose guard or check fails carries rec["fail"] = the failed guards /
    checks ("; "-joined) and NO relation rows: rec["r"] = None (and rec["X"] = None when the coordinates themselves are
    not valid).  Guards: W/D -- N singular mod P at a value set, coordinates not constant over the value sets,
    coordinates not reconstructed; D -- the run-sum system not of full column rank at the start points, a run-sum
    coordinate not reconstructed; C -- the certificate rank = [q^2]C' fails, a kernel row not reconstructed (rmod is
    then kept: the certified kernel mod P).  Checks: W (H-a), D (HI), b = [q^2]C', W rank X = b, D rank = b + #runs,
    D identity-component kernel = full kernel.  In 8ab99be such blocks were stored with zeroed coordinates and wrong
    rows, marked only by a counter (R42 E1); the old counters are kept with the same text.
  * [repair 4, the small part] RETRY INSIDE THE CHUNK.  A flagged block is recomputed (only that block) up to --retry
    times (default 2) on a retry engine with --QR value sets (default max(12, Q, QD)) drawn with value-set seed 39 +
    attempt (so different from the main ones), a fresh random stream (seed + 20 + attempt), and more points (D: the
    number of start points times 1 + attempt; C with T = V: 5 (1 + attempt) extra start points and 4 + 2 attempt
    rounds).  The same arrow elements (shared choices) and idempotent coefficients (mod P, engine-independent) are used.
    A retried record carries "attempt", "eng" (Q and value-set seed of the engine its points refer to) and
    "fail_history".  If every attempt fails the block keeps its "fail" and has no rows.  --retry 0 disables retries.
  * [repair 6] rec["rank_mod"] at W and D blocks: the rank modulo P of the coordinate matrix x-bar (the mod-P solution
    of x N = c at value set 0, k x b; at D blocks with the run-sum coordinates appended, k x (b + #runs)) -- the
    hypothesis of R39 Prop. A; statistic "rank of the coordinates mod P = ...".  Not a failure flag (the rows are
    exact given X); None at flagged blocks.
  * meta: "flagged" (keys of the blocks with "fail"), "first_types_skipped" (first types lost through a KeyError --
    an idempotent not built), "retry", "QR", "stat_retry" (the statistics of the retry engines), "code_sha"
    (SHA-256 of 42_rel / 42_lib / 42_idem at run time).
  As long as no block is flagged, the main and the QD engines draw exactly the random numbers they drew in 8ab99be
  (retries have their own streams), so the output is 8ab99be's plus the new fields (tested: 42 §5.6).
"""
import os
import sys
import time
import random
import importlib
from fractions import Fraction
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("42_lib")
ID_ = importlib.import_module("42_idem")
P = L.P


def coords_const(vals_q):
    v0 = vals_q[0]
    if any(v != v0 for v in vals_q[1:]):
        return None
    out = []
    for x in v0:
        f = L.ratrec(x)
        if f is None:
            return None
        out.append(f)
    return out


def lsq_mod(rows, n):
    M = [[x % P for x in r] for r in rows]
    r = 0
    for c in range(n):
        pr = next((i for i in range(r, len(M)) if M[i][c]), None)
        if pr is None:
            return None
        M[r], M[pr] = M[pr], M[r]
        iv = pow(M[r][c], P - 2, P)
        M[r] = [(x * iv) % P for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c]:
                f = M[i][c]
                M[i] = [(x - f * y) % P for x, y in zip(M[i], M[r])]
        r += 1
    if any(M[i][n] for i in range(r, len(M))):
        return None
    return [M[i][n] for i in range(n)]


def same_rowspace_mod(A, B):
    if not A and not B:
        return True
    return L.rref_mod(A) == L.rref_mod(B)


def rank_only_mod(rows):
    """rank modulo P of a list of integer rows (Gaussian elimination, no kernel) [after R42, repair 6]"""
    M = [[int(x) % P for x in r] for r in rows if any(int(x) % P for x in r)]
    if not M:
        return 0
    ncol = len(M[0])
    r = 0
    for c in range(ncol):
        pr = next((i for i in range(r, len(M)) if M[i][c]), None)
        if pr is None:
            continue
        M[r], M[pr] = M[pr], M[r]
        iv = pow(M[r][c], P - 2, P)
        M[r] = [(x * iv) % P for x in M[r]]
        for i in range(r + 1, len(M)):
            if M[i][c]:
                f = M[i][c]
                M[i] = [(x - f * y) % P for x, y in zip(M[i], M[r])]
        r += 1
        if r == len(M):
            break
    return r


class Pipe:
    def __init__(self, C, ID, rnd):
        self.C, self.E, self.ID = C, C.E, ID
        self.rnd = rnd
        self.arr = {}
        self.stat = Counter()
        from collections import OrderedDict
        self.rcache = OrderedDict()
        self.rmax = 3_000_000          # walker points held in the cache (x (Q + 1) int64: about 120 MB at Q = 4)
        self.rsize = 0

    # ----- arrows
    def arrow(self, T, U):
        """coset d of the arrow element Z_TU (whole-whole: the unique delta = 1 coset; complement end: Rule SHORT)"""
        if (T, U) in self.arr:
            return self.arr[(T, U)]
        C, E = self.C, self.E
        s, u = C.st[T], C.st[U]
        cos = self.ID.cos(s, u)
        one = [c for c in cos if c["delta"] == 1]
        if C.whole[T] and C.whole[U]:
            ok = len(one) == 1 and cos[0]["delta"] >= 1
            self.stat["arrows WW: exactly one delta=1 coset and min delta >= 1: %s" % ok] += 1
            assert ok, ("(H-a)/(H-b) fail at a whole arrow", T, U)
            d = one[0]["d"]
        else:
            order = sorted(range(len(one)), key=lambda i: (L.short_key(one[i]), i))
            d = None
            for i in order:
                S = self.Z(E.start(), T, U, one[i]["d"])
                if E.classes(S, s):
                    d = one[i]["d"]
                    break
            self.stat["arrows with a complement end: Rule SHORT defined: %s" % (d is not None)] += 1
            assert d is not None, ("Rule SHORT undefined", T, U)
        self.arr[(T, U)] = d
        return d

    def Z(self, S, T, U, d=None):
        """walker: the arrow element Z_TU = g_T Phi_D g_U applied to S (right to left)"""
        if d is None:
            d = self.arrow(T, U)
        C, E = self.C, self.E
        S = self.ID.apply(S, U)
        S = E.pp(S, C.st[T], C.st[U], d)
        return self.ID.apply(S, T)

    def right(self, S, U, V):
        """g_U Z_UV g_V applied to S"""
        C, E = self.C, self.E
        S = self.ID.apply(S, V)
        S = E.pp(S, C.st[U], C.st[V], self.arrow(U, V))
        return self.ID.apply(S, U)

    def path(self, S, T, U, V, base=False):
        """Z_TU Z_UV applied to S (g_U once); base=True: S is the base-point start and the right part g_U Z_UV g_V
        (independent of T) is taken from an LRU cache"""
        C, E = self.C, self.E
        if base:
            key = (U, V)
            R = self.rcache.get(key)
            if R is None:
                R = self.right(E.start(), U, V)
                self.rcache[key] = R
                self.rsize += len(R[0])
                while self.rsize > self.rmax and len(self.rcache) > 1:
                    old = self.rcache.pop(next(iter(self.rcache)))
                    self.rsize -= len(old[0])
                self.stat["cache: right parts computed"] += 1
            else:
                self.rcache.move_to_end(key)
                self.stat["cache: right parts reused"] += 1
            S = R
        else:
            S = self.right(S, U, V)
        S = E.pp(S, C.st[T], C.st[U], self.arrow(T, U))
        return self.ID.apply(S, T)

    def start_at(self, g):
        E = self.E
        return (np.array([g], dtype=np.int64), np.ones((1, E.Q), dtype=np.int64))

    def classes_at(self, S, s, g):
        """final state of a walk started at the point g -> classes {rep: (Q,)} of the operator at g"""
        E = self.E
        H, V = S
        if g == E.e:
            return E.classes(S, s)
        H2 = E.mul[E.inv[g], H].astype(np.int64)
        return E.classes((H2, V), s)

    # ----- blocks of a first type
    def blocks(self, T, c2get, kinds=None, only=None, boost=0):
        """the blocks (T, V) of the first type T; kinds: only these block kinds (None: all); only: only these V
        (a retry); boost >= 1 (a retry): more start points at D blocks (x (1 + boost)) and at C blocks with T = V
        (5 (1 + boost) extra points, 4 + 2 boost rounds).  boost = 0 draws exactly the random numbers of 8ab99be."""
        C, E = self.C, self.E
        s = C.st[T]
        rep = E.rep_table(s)
        mids = defaultdict(list)
        for U in C.out[T]:
            for V in C.out[U]:
                mids[V].append(U)
        res = {}
        skipK = set(W for W, kk in self.ID.K.items() if kk > 0)
        for V in sorted(mids):
            if only is not None and V not in only:
                continue
            Us = sorted(mids[V])
            k = len(Us)
            v = C.st[V]
            rec = {"m": Us}
            if T == V and C.whole[T]:
                kind = "D"
            elif C.whole[T] and C.whole[V]:
                kind = "W"
            else:
                kind = "C"
            # filter key: "S" = a C block with T = V (2-cycles at a complement type; stored with kind "C")
            fk = "S" if (kind == "C" and T == V) else kind
            if kinds is not None and fk not in kinds:
                continue
            if T in skipK or V in skipK or any(U in skipK for U in Us):
                self.stat["blocks skipped: a type with a shifted source (K > 0) is an end or a middle"] += 1
                continue
            rec["k"] = kind
            t0 = time.time()
            fails = []               # [after R42, repair 1] failed guards / checks of this block
            if kind in ("W", "D"):
                cos = self.ID.cos(s, v)
                D2 = [c for c in cos if c["delta"] == 2]
                b = len(D2)
                if kind == "W":
                    ha = cos[0]["delta"] >= 1
                    self.stat["W: (H-a) min delta >= 1: %s" % ha] += 1
                    if not ha:
                        fails.append("W: (H-a) min delta >= 1 fails")
                else:
                    hi = all(all(c["d"][c["d"][p]] == p for p in range(len(s))) for c in D2)
                    self.stat["D: (HI) every delta=2 self coset has an involution as run-minimal representative: %s"
                              % hi] += 1
                    rec["HI"] = hi
                    if not hi:
                        fails.append("D: (HI) fails")
                runsR = L.runs(s)
                c2 = c2get(T, V)
                if c2 is not None:
                    bb = b if kind == "W" else b + len(runsR)
                    self.stat["%s: b (from cosets) = [q^2]C': %s" % (kind, bb == c2)] += 1
                    if bb != c2:
                        fails.append("%s: b (from cosets) != [q^2]C'" % kind)
                keys = [int(rep[E.gindex(c["d"], s, v)]) for c in D2]
                assert len(set(keys)) == len(keys)
                psis = [E.classes(E.pp(E.start(), s, v, c["d"]), s) for c in D2]
                Nq = [[[int(psis[i][keys[j]][q]) if keys[j] in psis[i] else 0 for j in range(b)]
                       for i in range(b)] for q in range(E.Q)]
                Xm = []
                xbar = []            # [repair 6] the coordinates mod P at value set 0 (x-bar of R39 Prop. A)
                bad = False
                g_sing = g_const = g_rec = g_rs = g_rsrec = False
                cls_base = {}
                for U in Us:
                    cb = E.classes(self.path(None, T, U, V, base=True), s)
                    cls_base[U] = cb
                    xs = []
                    for q in range(E.Q):
                        if b:
                            xq = L.solve_mod(Nq[q], [int(cb[kk][q]) if kk in cb else 0 for kk in keys])
                            if xq is None:
                                bad = True
                                g_sing = True
                                xq = [0] * b
                        else:
                            xq = []
                        xs.append(xq)
                    xbar.append([int(x) % P for x in xs[0]])
                    if any(xq != xs[0] for xq in xs[1:]):
                        g_const = True
                    xc = coords_const(xs)
                    if xc is None:
                        bad = True
                        if not g_const:
                            g_rec = True
                        xc = [Fraction(0)] * b
                    Xm.append(xc)
                if bad:
                    self.stat["%s: COORDINATES NOT CONSTANT or N singular" % kind] += 1
                if g_sing:
                    fails.append("%s: N singular mod P at a value set (guard)" % kind)
                if g_const:
                    fails.append("%s: coordinates not constant over the value sets (guard)" % kind)
                if g_rec:
                    fails.append("%s: coordinates not reconstructed as fractions" % kind)
                if kind == "D":
                    eidx = int(rep[E.e])
                    pk = E.pk(s)
                    R = len(runsR)
                    need = max(3 * R + 8, 2 * k + 8, 40)
                    ng = -(-need // E.Q) * (1 + boost)
                    pts = [E.e] + self.rnd.sample(range(E.nG), min(E.nG, ng + 2))[:ng - 1]
                    rec["pts"] = [int(g) for g in pts]
                    # e_1(R) at the points: (ng, Q) flattened
                    e1 = []
                    for (c, p0, ln) in runsR:
                        acc = np.zeros((len(pts), E.Q), dtype=np.int64)
                        for p in range(p0, p0 + ln):
                            acc = (acc + E.VAL[pk[p]][pts]) % P
                        e1.append(acc.reshape(-1))
                    Id_psi = []
                    for c in D2:
                        vals = []
                        for g in pts:
                            cl = self.classes_at(E.pp(self.start_at(g), s, v, c["d"]), s, g)
                            vals.append(cl.get(eidx, np.zeros(E.Q, dtype=np.int64)))
                        Id_psi.append(np.array(vals).reshape(-1))
                    idrows = []
                    for iu, U in enumerate(Us):
                        vals = []
                        for g in pts:
                            if g == E.e:
                                cl = cls_base[U]
                            else:
                                cl = self.classes_at(self.path(self.start_at(g), T, U, V), s, g)
                            vals.append(cl.get(eidx, np.zeros(E.Q, dtype=np.int64)))
                        IdU = np.array(vals).reshape(-1) % P
                        idrows.append(IdU)
                        Lr = IdU.copy()
                        for i in range(b):
                            Lr = (Lr - Xm[iu][i].numerator * pow(Xm[iu][i].denominator, P - 2, P) % P * Id_psi[i]) % P
                        Mrows = [[int(e1[r][j]) for r in range(R)] + [int(Lr[j])] for j in range(len(Lr))]
                        sol = lsq_mod(Mrows, R)
                        if sol is None:
                            self.stat["D: IDENTITY COMPONENT NOT A LINEAR FORM IN THE RUN SUMS (basis failure)"] += 1
                            g_rs = True
                            sol = [0] * R
                        xbar[iu] = xbar[iu] + [int(x) % P for x in sol]
                        pr = [L.ratrec(x) for x in sol]
                        if any(x is None for x in pr):
                            self.stat["D: run-sum coordinate not reconstructed"] += 1
                            g_rsrec = True
                            pr = [Fraction(0)] * R
                        Xm[iu] = Xm[iu] + pr
                    ker = L.left_kernel_frac(Xm, k)
                    rk_id, ker_id = L.rank_mod([list(map(int, r)) for r in idrows])
                    same = same_rowspace_mod(ker_id, L.frac_rows_mod(ker))
                    self.stat["D: identity components give the same D(T) as full coordinates: %s" % same] += 1
                    rec["idsame"] = same
                    rec["bfull"] = b + R
                    okr = (k - len(ker) == b + R)
                    self.stat["D: rank of the full coordinate matrix = dim B_2(T,T) (2-cycles span): %s" % okr] += 1
                    if g_rs:
                        fails.append("D: run-sum system not of full column rank at these points (guard)")
                    if g_rsrec:
                        fails.append("D: run-sum coordinate not reconstructed as a fraction")
                    if not same:
                        fails.append("D: identity components give a different D(T)")
                    if not okr:
                        fails.append("D: rank of the full coordinate matrix != b + #runs")
                    bx = b + R
                else:
                    ker = L.left_kernel_frac(Xm, k) if b else [[Fraction(int(i == j)) for j in range(k)]
                                                               for i in range(k)]
                    okr = (k - len(ker) == b)
                    self.stat["W: rank X = b: %s" % okr] += 1
                    if not okr:
                        fails.append("W: rank X != b")
                    bx = b
                rec["b"] = b
                xvalid = not (g_sing or g_const or g_rec or (kind == "D" and (g_rs or g_rsrec)))
                if not fails:
                    # [repair 6] rank of x-bar mod P (R39 Prop. A); recorded, not a flag
                    rec["rank_mod"] = rank_only_mod(xbar) if bx else 0
                    self.stat["%s: rank of the coordinates mod P (R39 Prop. A) = %s: %s" % (
                        kind, "b" if kind == "W" else "b + #runs", rec["rank_mod"] == bx)] += 1
                else:
                    rec["rank_mod"] = None
                rec["X"] = [[str(x) for x in row] for row in Xm] if xvalid else None
                rec["r"] = [[str(x) for x in row] for row in ker] if not fails else None
            else:
                c2 = c2get(T, V)
                m = (c2 if c2 is not None else k) + 8
                pts = [E.e]
                if T == V:
                    pts += self.rnd.sample(range(E.nG), 5 * (1 + boost))
                cls_rows = [[] for _ in Us]
                rk, kerm = -1, None
                rounds = 0
                rounds_max = 4 + 2 * boost
                while True:
                    for g in pts[len(cls_rows[0]):]:
                        for iu, U in enumerate(Us):
                            if g == E.e:
                                cls_rows[iu].append(E.classes(self.path(None, T, U, V, base=True), s))
                            else:
                                cls_rows[iu].append(self.classes_at(self.path(self.start_at(g), T, U, V), s, g))
                    blocks = []
                    for j in range(len(pts)):
                        Mj, _ = ID_.class_matrix([cls_rows[iu][j] for iu in range(k)])
                        blocks.append(Mj)
                    M = np.concatenate(blocks, axis=1)
                    pseed = self.rnd.randrange(2 ** 62)
                    cm = ID_.compress(M, m, random.Random(pseed))
                    rk, kerm = L.rank_mod([list(map(int, r)) for r in cm])
                    rounds += 1
                    if c2 is None or rk >= c2 or rounds >= rounds_max or rk == k:
                        break
                    pts += self.rnd.sample(range(E.nG), 4 * rounds)
                rec["pts"] = [int(g) for g in pts]
                rec["proj"] = pseed           # seed of the random projection (42_idem.compress(M, b + 8, Random(proj)))
                if c2 is not None:
                    cert = (rk == c2)
                    self.stat["C: certificate rank = [q^2]C': %s" % ("holds" if cert else ("FAILS (rank %s b)" % (
                        "<" if rk < c2 else ">")))] += 1
                else:
                    cert = None
                    self.stat["C: no [q^2]C' available (uncertified)"] += 1
                if rounds > 1:
                    self.stat["C: more points needed (rounds > 1)"] += 1
                rr = []
                okr = True
                for row in kerm:
                    fr = [L.ratrec(x) for x in row]
                    if any(f is None for f in fr):
                        okr = False
                        fr = [Fraction(0)] * len(row)
                    rr.append(fr)
                if not okr:
                    self.stat["C: kernel row not reconstructed"] += 1
                if cert is False:
                    fails.append("C: certificate rank = [q^2]C' fails (rank %d, b %d) (guard)" % (rk, c2))
                if not okr:
                    fails.append("C: kernel row not reconstructed as fractions (rmod: the kernel mod P)")
                rec["b"] = c2
                rec["rank"] = rk
                rec["cert"] = cert
                rec["r"] = [[str(x) for x in row] for row in rr] if not fails else None
                rec["rmod"] = kerm if (not okr and cert is not False) else None
                rec["_cm"] = cm
            if fails:
                rec["fail"] = "; ".join(fails)
                self.stat["%s: a guard or check failed at this attempt (block retried; see 'retry' and 'BLOCK "
                          "FLAGGED')" % kind] += 1
            rec["t"] = round(time.time() - t0, 4)
            res[V] = rec
            self.stat["blocks %s" % kind] += 1
        return res


def load_stored(case):
    for p in (os.path.join(HERE, "39_data", "rel_%s.json.gz" % case), os.path.join(HERE, "R31_data", "rel_%s.json.gz" % case),
              os.path.join(HERE, "36_data", "rel_%s.json.gz" % case)):
        if os.path.exists(p):
            return L.jload(p), p
    return None, None


def stored_block(st, T, V, Us):
    key = "%d,%d" % (T, V)
    rows = st["rel"].get(key, [])
    mids = st["mids"].get(key, [])
    if isinstance(mids, str):
        mids = eval(mids)
    if isinstance(rows, str):
        rows = eval(rows)
    if key not in st["rel"] and key not in st["mids"]:
        return None
    if mids and sorted(int(u) for u in mids) != list(Us):
        return None
    pos = {U: i for i, U in enumerate(Us)}
    out = []
    for row in rows:
        r = [Fraction(0)] * len(Us)
        for u, c in row:
            r[pos[int(u)]] = Fraction(c)
        out.append(r)
    return out


def main():
    a = sys.argv[1:]
    case = a[0]
    if "--pred" in a:
        L.print_pred(a[a.index("--pred") + 1])
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 4242
    Q = int(a[a.index("--Q") + 1]) if "--Q" in a else (8 if case != "D6_w6" else 4)
    tag = a[a.index("--tag") + 1] if "--tag" in a else "run"
    compare = "--compare" in a
    rnd = random.Random(seed)
    t0 = time.time()
    C = L.Case(case, Q=Q, seed=39)
    E = C.E
    dec, K = ID_.load_dec(case, C, recut="--recut" in a)
    ID = ID_.Idem(C, dec, K, rnd=random.Random(seed + 1))
    if "--idem" in a:
        for f in a[a.index("--idem") + 1].split(","):
            L.log("pre-built idempotents loaded from %s: %d" % (f, ID.load(f)))
    c2tab = None
    if "--c2" in a:
        d = L.jload(a[a.index("--c2") + 1])
        c2tab = {tuple(int(x) for x in kk.split(",")): v for kk, v in d["c2"].items()}
    elif C.c2 is not None:
        c2tab = C.c2

    def c2get(T, V):
        if c2tab is None:
            return None
        return c2tab.get((T, V), 0)
    if "--types" in a:
        lo, hi = (int(v) for v in a[a.index("--types") + 1].split(":"))
        types = list(range(lo, min(hi, C.n)))
    elif "--list" in a:
        types = [int(x) for x in open(a[a.index("--list") + 1]).read().split()]
    else:
        n = int(a[a.index("--sample") + 1])
        types = sorted(rnd.sample(range(C.n), n))
    st, stp = load_stored(case) if compare else (None, None)
    L.log("%s: %d first types, |G| = %d, Q = %d, set-up %.1f s; c2 %s; compare with %s" % (
        case, len(types), E.nG, Q, time.time() - t0, "available" if c2tab is not None else "NOT available", stp))
    PI = Pipe(C, ID, random.Random(seed + 2))
    stat = PI.stat
    # --kinds W,D,C,S: only these block kinds (S = C blocks with T = V).  --QD Q': the D and S blocks on an engine with Q'
    # value sets (the first Q of them are the Q value sets of the main engine: same seed 39, drawn in order).  Needed at
    # D_6 omega_6 (42 §4.3): the sum of the run sums of one colour is G-invariant, so at a fixed value set it is the same
    # at every start point g; with 6 colours and Q = 4 value sets these 6 vectors span at most 4 dimensions, so the
    # run-sum part of a 2-cycle (D: coordinates; S: the rank) is not determined -- 2 dimensions are lost.
    kinds = set(a[a.index("--kinds") + 1].split(",")) if "--kinds" in a else None
    QD = int(a[a.index("--QD") + 1]) if "--QD" in a else None
    PID = None
    if QD is not None and QD != Q:
        import copy
        CD = copy.copy(C)
        CD.E = L.Eng(C.ct, Counter(x for x in C.st[0] if x > 0), Q=QD, seed=39)
        CD.adj = CD.E.adj
        IDD = ID_.Idem(CD, dec, K, rnd=random.Random(seed + 3))
        IDD.store, IDD._cos = ID.store, ID._cos          # idempotent coefficients (mod P) and cosets do not depend on Q
        PID = Pipe(CD, IDD, random.Random(seed + 4))
        PID.arr, PID.stat = PI.arr, PI.stat               # the same arrow elements; one statistics counter
        L.log("D blocks on a second engine with Q = %d value sets" % QD)
    # [after R42, repairs 1 and 4] retry of flagged blocks on engines with other value sets and more points
    nretry = int(a[a.index("--retry") + 1]) if "--retry" in a else 2
    QR = int(a[a.index("--QR") + 1]) if "--QR" in a else max(12, Q, QD or 0)
    rstat = Counter()
    RP = {}

    def retry_pipe(att):
        if att not in RP:
            import copy
            CR = copy.copy(C)
            CR.E = L.Eng(C.ct, Counter(x for x in C.st[0] if x > 0), Q=QR, seed=39 + att)
            CR.adj = CR.E.adj
            IDR = ID_.Idem(CR, dec, K, rnd=random.Random(seed + 10 + att))
            IDR.store, IDR._cos = ID.store, ID._cos
            PR = Pipe(CR, IDR, random.Random(seed + 20 + att))
            PR.arr, PR.stat = PI.arr, rstat               # the same arrow elements; separate statistics
            RP[att] = PR
            L.log("retry engine %d built: Q = %d value sets, value-set seed %d" % (att, QR, 39 + att))
        return RP[att]
    L.log("code: %s" % {f: L.sha(os.path.join(HERE, f))[:16] for f in ("42_rel.py", "42_lib.py", "42_idem.py")})
    L.log("retries of flagged blocks: %d (Q = %d on the retry engines)" % (nretry, QR))
    out = {}
    ttype = []
    tbytype = {}
    tblock = defaultdict(list)
    skipped_first = []
    for n_, T in enumerate(types):
        t1 = time.time()
        try:
            if PID is None:
                res = PI.blocks(T, c2get, kinds=kinds)
            else:
                allk = kinds or {"W", "D", "C", "S"}
                res = PI.blocks(T, c2get, kinds=allk - {"D", "S"})
                if allk & {"D", "S"}:
                    res.update(PID.blocks(T, c2get, kinds=allk & {"D", "S"}))
            for V in sorted(res):
                if not res[V].get("fail"):
                    continue
                kind0 = res[V]["k"]
                hist = [res[V]["fail"]]
                stat["retry: blocks flagged at the first attempt, %s" % kind0] += 1
                L.log("   block %d,%d (%s) flagged at the first attempt: %s" % (T, V, kind0, res[V]["fail"]))
                for att in range(1, nretry + 1):
                    r2 = retry_pipe(att).blocks(T, c2get, kinds=None, only={V}, boost=att).get(V)
                    if r2 is None:
                        break
                    r2["attempt"] = att
                    r2["eng"] = dict(Q=QR, valueset_seed=39 + att)
                    r2["fail_history"] = list(hist)
                    res[V] = r2
                    if not r2.get("fail"):
                        stat["retry: healed at attempt %d, %s" % (att, kind0)] += 1
                        L.log("   block %d,%d healed at attempt %d" % (T, V, att))
                        break
                    hist.append(r2["fail"])
                if res[V].get("fail"):
                    stat["BLOCK FLAGGED after %d retries (no rows stored), %s" % (nretry, kind0)] += 1
                    L.log("   block %d,%d FLAGGED: %s" % (T, V, res[V]["fail"]))
        except KeyError as ex:
            stat["first type skipped (an idempotent not built: %s)" % ex] += 1
            skipped_first.append(T)
            continue
        ttype.append(time.time() - t1)
        tbytype[T] = round(ttype[-1], 3)
        for V, rec in res.items():
            kind = rec["k"]
            tblock[kind].append(rec["t"])
            Us = rec["m"]
            k = len(Us)
            if rec.get("fail"):
                # [after R42, repair 1] a flagged block has no rows: no control, no comparison, no shape statistic
                stat["%s: flagged block stored without rows" % kind] += 1
                if compare:
                    rec["eq"] = None
                rec.pop("_cm", None)
                out["%d,%d" % (T, V)] = rec
                continue
            if not compare:
                # negative control against the block's own result: one 2-path negated must change the kernel
                own = [[Fraction(x) for x in r] for r in rec["r"]]
                if 0 < len(own) < k:
                    supp = [i for i in range(k) if any(r[i] != 0 for r in own)]
                    if kind in ("W", "D"):
                        M_ = [[Fraction(x) for x in row] for row in rec["X"]]
                        supp = [i for i in supp if any(x != 0 for x in M_[i])]
                        if supp:
                            Mc = [list(r) for r in M_]
                            Mc[supp[0]] = [-x for x in Mc[supp[0]]]
                            det = L.rref_frac(L.left_kernel_frac(Mc, k)) != L.rref_frac(own)
                            stat["%s: control (one 2-path negated) changes the kernel: %s" % (kind, det)] += 1
                    elif rec.get("_cm") is not None:
                        cm = rec["_cm"]
                        supp = [i for i in supp if cm[i].any()]
                        if supp:
                            Mc = cm.copy()
                            Mc[supp[0]] = (P - Mc[supp[0]]) % P
                            _, kc = L.rank_mod([list(map(int, r)) for r in Mc])
                            det = not same_rowspace_mod(kc, L.frac_rows_mod(own))
                            stat["%s: control (one 2-path negated) changes the kernel: %s" % (kind, det)] += 1
            if compare:
                sb = stored_block(st, T, V, Us)
                if sb is None:
                    stat["%s: stored block missing or different middles" % kind] += 1
                else:
                    if rec.get("rmod"):
                        eq = same_rowspace_mod(rec["rmod"], L.frac_rows_mod(sb))
                    else:
                        eq = L.rref_frac([[Fraction(x) for x in r] for r in rec["r"]]) == L.rref_frac(sb)
                    stat["%s: = stored relations: %s" % (kind, eq)] += 1
                    rec["eq"] = eq
                    if 0 < len(sb) < k:
                        supp = [i for i in range(k) if any(r[i] != 0 for r in sb)]
                        if kind in ("W", "D"):
                            M_ = [[Fraction(x) for x in row] for row in rec["X"]]
                            supp = [i for i in supp if any(x != 0 for x in M_[i])]
                            if supp:
                                Mc = [list(r) for r in M_]
                                Mc[supp[0]] = [-x for x in Mc[supp[0]]]
                                det = L.rref_frac(L.left_kernel_frac(Mc, k)) != L.rref_frac(sb)
                                stat["%s: control (one 2-path negated) detected: %s" % (kind, det)] += 1
                        else:
                            cm = rec["_cm"]
                            supp = [i for i in supp if cm[i].any()]
                            if supp:
                                Mc = cm.copy()
                                Mc[supp[0]] = (P - Mc[supp[0]]) % P
                                _, kc = L.rank_mod([list(map(int, r)) for r in Mc])
                                det = not same_rowspace_mod(kc, L.frac_rows_mod(sb))
                                stat["%s: control (one 2-path negated) detected: %s" % (kind, det)] += 1
                    if not eq and stat["printed fails"] < 5:
                        stat["printed fails"] += 1
                        L.log("   MISMATCH", kind, T, V, Us, rec.get("r"), [[str(x) for x in r] for r in sb])
            nrel = len(rec["r"])
            if kind == "W":
                stat["shape W: #relations = k - b: %s" % (nrel == k - rec["b"])] += 1
            elif kind == "D":
                stat["shape D: #relations = k - (b + #runs): %s" % (nrel == k - rec["bfull"])] += 1
            elif rec.get("b") is not None:
                stat["shape C: #relations = k - [q^2]C': %s" % (nrel == k - rec["b"])] += 1
            rec.pop("_cm", None)
            out["%d,%d" % (T, V)] = rec
        if (n_ + 1) % 10 == 0 or n_ + 1 == len(types):
            el = time.time() - t0
            L.log("  %d / %d first types (%d blocks, %.1f s, %.3f s/type); %s" % (
                n_ + 1, len(types), len(out), el, sum(ttype) / max(1, len(ttype)),
                {k_: v_ for k_, v_ in stat.items() if v_}))
    L.log("RESULT %s (%d first types):" % (case, len(types)))
    for k_, v_ in sorted(stat.items()):
        if v_:
            L.log("   %8d  %s" % (v_, k_))
    if ttype:
        ts = sorted(ttype)
        L.log("   time per first type: median %.3f s, mean %.3f s, p90 %.3f s, max %.3f s, total %.1f s" % (
            ts[len(ts) // 2], sum(ts) / len(ts), ts[int(0.9 * len(ts))], ts[-1], sum(ts)))
    for kind, ts in sorted(tblock.items()):
        ts = sorted(ts)
        L.log("   time per %s block: median %.4f s, mean %.4f s, p90 %.4f s, max %.4f s (n = %d)" % (
            kind, ts[len(ts) // 2], sum(ts) / len(ts), ts[int(0.9 * len(ts))], ts[-1], len(ts)))
    L.log("   idempotents available: %d; arrows chosen: %d" % (len([g for g in ID.store.values() if g]), len(PI.arr)))
    # the idempotents USED by the stored blocks (complement ends and middles), not every pre-loaded one
    used = set()
    for key, rec in out.items():
        T_, V_ = (int(x) for x in key.split(","))
        for W_ in [T_, V_] + list(rec["m"]):
            if not C.whole[W_]:
                used.add(W_)
    flagged = sorted((key for key, rec in out.items() if rec.get("fail")),
                     key=lambda kk: tuple(int(x) for x in kk.split(",")))
    if rstat:
        L.log("   statistics of the retry engines:")
        for k_, v_ in sorted(rstat.items()):
            if v_:
                L.log("   %8d  retry engines: %s" % (v_, k_))
    L.log("   flagged blocks (no rows stored): %d %s; first types skipped: %d %s" % (
        len(flagged), flagged[:20], len(skipped_first), skipped_first[:20]))
    meta = dict(case=case, Q=Q, QD=(QD if PID is not None else Q), kinds=sorted(kinds) if kinds else None,
                valueset_seed=39, seed=seed, types=types,
                arrows={"%d,%d" % k_: v_ for k_, v_ in PI.arr.items()},
                idem={str(T): dict(gamma=g["gamma"], ds=g["ds"], n0=g["n0"], rank=g["rank"], cert=g["cert"])
                      for T, g in ID.store.items() if g and T in used},
                stat=dict(stat), time_per_type={str(T): t for T, t in tbytype.items()},
                flagged=flagged, first_types_skipped=skipped_first, retry=nretry, QR=QR, stat_retry=dict(rstat),
                code_sha={f: L.sha(os.path.join(HERE, f)) for f in ("42_rel.py", "42_lib.py", "42_idem.py")})
    L.log("   idempotents used by the stored blocks: %d" % len(meta["idem"]))
    outp = a[a.index("--out") + 1] if "--out" in a else os.path.join(L.DATA, "rel_%s_%s.json.gz" % (case, tag))
    L.jdump(dict(meta=meta, res=out), outp)
    L.log("wrote", outp)


if __name__ == "__main__":
    main()
