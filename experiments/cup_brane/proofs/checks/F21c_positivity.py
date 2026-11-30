#!/usr/bin/env python3
"""
F21c -- positivity of the basic algebra regraded by the type offsets (R21c_referee.md section C, repair H.1; 21 section 12.1).
Plain python3 + numpy (no Sage, no klrw).  Imports only the modular helpers of R21c_cert.py.

    python3 F21c_positivity.py STATES.json[.gz] ROWS.json [--p P] [--seed S] [--extra E] [--out OUT.json]
                               [--controls] [--top TOP.json]

STATES: a 22-brane file (projectives[*].state) or an F21c_dumpstates file, vertex order = the author's vertex indices.
ROWS:   the author's probe rows (rows[*]: footprint, spans [[v, m, rank, S]], surviving [[h, a, mult]]); one row per
        footprint is a type.  (--top TOP.json: instead read types and multiplicities from a 21_top data file.)

Conventions (21 section 1).  LEFT modules P_s = A e_s; a component P_v -> P_w is right multiplication by an element of
e_v A e_w.  A summand sits at POSITION a = degree of its generator; P_T<k> := P_T with generator in degree k.  The probe
spans (v, m, rank) say: P_T<m> occurs `rank` times in A e_{s(v)} (x in (e_t A e_v)_m embeds P_T, Lemma 9.1(a)), and a
survivor (h, a, mult) is P_T<a> in homological degree h of the minimal model; c_T := a - h (one value per type).
Hom(P_T<k>, P_T'<k'>)_d = (g_T A g_T')_{d + k - k'}.  So with M_sT(q) = sum_k m_{T,k}(s) q^k and
C_TT'(q) = dim_q g_T A g_T' (Krull-Schmidt):

    dim_q e_s A e_s'  =  sum_{T,T'} M_sT(1/q) C_TT'(q) M_s'T'(q).                                       (*)

The left side is combinatorial (basis theorem F1): (sum over colour-preserving bijections w: s -> s' of q^{deg psi_w}) /
(1-q^2)^n.  Lambda (colour-symmetric dots) is central and every e_s A e_s', g_T A g_T' is a graded free Lambda-module, so
multiplying (*) by D(q) = prod_c prod_{k<=n_c} (1 - q^{2k}) gives an identity of Laurent polynomials with non-negative
integer coefficients:  N_ss'(q) = (sum_w q^{deg w}) prod_c [n_c]!_{q^2},  X_TT'(q) := D(q) C_TT'(q)  (number of free
Lambda-generators of g_T A g_T' by degree).  If the vertex-state multiplicity matrix M has full column rank, X is the
unique solution; it is computed by evaluation at points of GF(P) and interpolation in a proved degree window, lifted to
non-negative integers (bounded by the N coefficients), and the identity is then re-checked at ALL pairs of vertex states at
fresh random points.

Positivity of the regraded basic algebra (P'_T := P_T<c_T>): Hom(P'_T, P'_T')_d = (g_T A g_T')_{d + c_T - c_T'}, so

    B' non-negatively graded with B'_0 = prod kappa  <=>  X_TT'(q) q^{c_T' - c_T}  in  delta_TT' + q Z_{>=0}[q]

(1/D = 1 + q^2 + ... has non-negative coefficients, so the lowest terms of X and C agree).  Reported: violations (pairs
with a generator in regraded degree <= 0 other than the identity), dim B'_1 = X'_1 (the arrows; compared with 21 section
2.2 for the exact cases), X'_2 (Lambda-generators in regraded degree 2) and dim B'_2 = X'_2 + (number of colours) delta_TT'
(Lambda_2 is spanned by the e_1 of each colour).  --controls: the same test with all offsets negated
(equivalently: the transposed convention), with one offset changed by +-1, and on R21c's three-vertex path algebra.
"""
import sys
import os
import json
import gzip
import time
import random
import itertools
import importlib
from collections import defaultdict, Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RC = importlib.import_module("R21c_cert")
np_mm, np_inv, inv = RC.np_mm, RC.np_inv, RC.inv


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------------------------------------------------ input
def tok(x):
    x = str(x)
    if x[0] == "W":
        return ("r", int(x[1:]))
    if x[0] == "V":
        return ("b", int(x[1:]))
    return ("b", int(x))


def load_states(path):
    raw = json.load(gzip.open(path, "rt") if path.endswith(".gz") else open(path))
    st = [tuple(tok(x) for x in pr["state"]) for pr in raw["projectives"]]
    return st, raw["cartan"]


def load_types(rows_path):
    d = json.load(open(rows_path))
    rows = list(d["rows"])
    seen = set(r["footprint"] for r in rows)
    for r in d.get("new_rows", []):
        if r["footprint"] not in seen:
            rows.append(r)
            seen.add(r["footprint"])
    reps = {}
    for r in rows:
        if r.get("spans"):
            reps.setdefault(r["footprint"], r)
    types = []
    for fp, r in reps.items():
        offs = set(a - h for (h, a, mm) in r["surviving"])
        assert len(offs) <= 1, "type %s has more than one offset" % fp
        types.append(dict(fp=fp, probe=r["probe"], spans=[(int(v), int(m), int(rk)) for (v, m, rk, *_) in r["spans"]],
                          surv=[tuple(x) for x in r["surviving"]], c=(offs.pop() if offs else None)))
    return types, d.get("label")


def load_top(path, states_path):
    """types / multiplicities / survivors from a 21_top data file (explicit idempotents, independent of the probes);
    vertex states taken from STATES (a 22-brane file with the same (k, U) vertex labels)"""
    raw = json.load(gzip.open(states_path, "rt") if states_path.endswith(".gz") else open(states_path))
    key = {}
    for i, pr in enumerate(raw["projectives"]):
        key[(int(pr["k"]), tuple(sorted(pr["U"])))] = i
    d = json.load(open(path))
    spans = defaultdict(Counter)
    for vs in d["vertex_summands"]:
        vi = key[(int(vs["k"]), tuple(sorted(vs["U"])))]
        for (T, a) in vs["summands"]:
            spans[T][(vi, a - vs["Dq"])] += 1
    types = []
    for row in d["table"]:
        T = row["type"]
        offs = set(a - h for (h, a, mm) in row["rows"])
        types.append(dict(fp="top%d" % T, probe=row["rep_state"], spans=[(vi, m, rk) for (vi, m), rk in spans[T].items()],
                          surv=[tuple(x) for x in row["rows"]], c=offs.pop() if offs else None))
    # types of the block that occur in the brane but not in the minimal model (if any) are not in "table"
    known = set(row["type"] for row in d["table"])
    for T in spans:
        if T not in known:
            types.append(dict(fp="top%d" % T, probe="?", spans=[(vi, m, rk) for (vi, m), rk in spans[T].items()],
                              surv=[], c=None))
    return types, d.get("file")


# ------------------------------------------------------------------------------------------------------------ combinatorics
def dynkin(ct):
    return RC.dynkin(ct)


class Block:
    """vertex states of one block; q-degrees of all colour-preserving bijections between them (vectorised)"""

    def __init__(self, states, ct):
        self.adj = dynkin(ct)
        s0 = states[0]
        cols = sorted(set(c for (k, c) in s0 if k == "b"))
        self.ncol = {c: sum(1 for x in s0 if x == ("b", c)) for c in cols}
        reds = [x for x in s0 if x[0] == "r"]
        labels = [("b", c, i) for c in cols for i in range(self.ncol[c])] + [("r", r[1], j) for j, r in enumerate(reds)]
        self.labels = labels
        lid = {l: i for i, l in enumerate(labels)}
        L = len(labels)
        self.L = L
        S = len(states)
        pos = np.zeros((S, L), dtype=np.int64)
        for si, s in enumerate(states):
            cnt = Counter()
            rj = 0
            for p, x in enumerate(s):
                if x[0] == "b":
                    pos[si, lid[("b", x[1], cnt[x[1]])]] = p
                    cnt[x[1]] += 1
                else:
                    assert ("r", x[1], rj) in lid and labels[lid[("r", x[1], rj)]][1] == x[1], "red strands differ"
                    pos[si, lid[("r", x[1], rj)]] = p
                    rj += 1
            assert Counter(x for x in s if x[0] == "b") == Counter(x for x in s0 if x[0] == "b"), "not one block"
        self.U = np.sign(pos[:, :, None] - pos[:, None, :]).astype(np.int64)          # S x L x L
        cd = np.zeros((L, L), dtype=np.int64)
        for i, a in enumerate(labels):
            for j, b in enumerate(labels):
                if i == j:
                    continue
                if a[0] == "r" and b[0] == "r":
                    cd[i, j] = 0
                elif a[0] == "r" or b[0] == "r":
                    rr, bb = (a, b) if a[0] == "r" else (b, a)
                    cd[i, j] = 1 if rr[1] == bb[1] else 0
                elif a[1] == b[1]:
                    cd[i, j] = -2
                else:
                    cd[i, j] = 1 if frozenset((a[1], b[1])) in self.adj else 0
        self.cd = cd
        self.C0 = int(np.triu(cd, 1).sum())            # sum_{x<y} cd[x, y]
        # label permutations: product over colours of permutations of the indices
        perms = []
        blocks = [[lid[("b", c, i)] for i in range(self.ncol[c])] for c in cols]
        for combo in itertools.product(*[itertools.permutations(b) for b in blocks]):
            w = list(range(L))
            for b, im in zip(blocks, combo):
                for x, y in zip(b, im):
                    w[x] = y
            perms.append(np.array(w))
        self.perms = perms
        self.N0 = sum(n * (n - 1) // 2 for n in self.ncol.values())
        self.F = (self.cd[None, :, :] * self.U).reshape(S, L * L)

    def degrees(self, I, J):
        """array (|I|, |J|, #bijections) of q-degrees deg psi_w, w: s_i -> s_j"""
        Fi = self.F[I]
        out = np.zeros((len(I), len(J), len(self.perms)), dtype=np.int64)
        for k, w in enumerate(self.perms):
            G = self.U[J][:, w][:, :, w].reshape(len(J), self.L * self.L)
            tot = 2 * self.C0 - Fi @ G.T            # deg = sum_{x<y} cd [cross] = (2 C0 - sum_{x!=y} cd U_s U^w_s') / 4
            assert not (tot % 4).any()
            out[:, :, k] = tot // 4
        return out

    def qfact_poly(self):
        """coefficients of prod_c [n_c]!_{q^2} (degree 2 N0)"""
        poly = np.array([1], dtype=object)
        for c, n in self.ncol.items():
            for k in range(1, n + 1):
                f = np.zeros(2 * k - 1, dtype=object)       # [k]_{q^2} = 1 + q^2 + ... + q^{2(k-1)}
                f[::2] = 1
                poly = np.convolve(poly, f)
        return [int(x) for x in poly]


def check_degrees(block, states, ct, rnd, n=200):
    """the vectorised degrees against R21c_cert.Algebra.bijections (independent code), on random pairs"""
    A = RC.Algebra(ct, 1000003, 1)
    bad = 0
    S = len(states)
    for _ in range(n):
        i, j = rnd.randrange(S), rnd.randrange(S)
        mine = sorted(block.degrees([i], [j])[0, 0].tolist())
        ref = sorted(d for d, _ in A.bijections(states[i], states[j]))
        if mine != ref:
            bad += 1
    return bad


# ------------------------------------------------------------------------------------------------------------ main computation
def powtab(q, lo, hi, P):
    """q^k mod P for k in [lo, hi] as an array indexed by k - lo"""
    out = np.zeros(hi - lo + 1, dtype=np.int64)
    qi = inv(q, P)
    v = pow(qi, -lo, P) if lo < 0 else pow(q, lo, P)
    for k in range(hi - lo + 1):
        out[k] = v
        v = v * q % P
    return out


class Cartan:
    def __init__(self, states, ct, types, P, rnd, label):
        t0 = time.time()
        self.vstates = states
        self.P = P
        self.types = types
        nT = len(types)
        # distinct states and their multiplicity rows; consistency over vertices with the same state
        vm = defaultdict(lambda: defaultdict(Counter))
        for T, ty in enumerate(types):
            for (vi, m, rk) in ty["spans"]:
                vm[vi][T][m] += rk
        sid = {}
        self.states = []
        rowdata = []
        incons = 0
        for vi, s in enumerate(states):
            row = {T: dict(c) for T, c in vm[vi].items()}
            if s not in sid:
                sid[s] = len(self.states)
                self.states.append(s)
                rowdata.append(row)
            elif rowdata[sid[s]] != row:
                incons += 1
        self.sid = sid
        self.rowdata = rowdata
        S = len(self.states)
        log("%s: %d vertices, %d distinct states, %d types; vertices whose multiplicities differ from another vertex with "
            "the same state: %d" % (label, len(states), S, nT, incons))
        assert incons == 0
        self.block = Block(self.states, ct)
        bad = check_degrees(self.block, self.states, ct, rnd)
        log("  bijection degrees: %d bijections per pair; vectorised degrees vs R21c_cert.Algebra.bijections on 200 random "
            "pairs: %d mismatches" % (len(self.block.perms), bad))
        assert bad == 0
        self.fact = self.block.qfact_poly()
        # shift range of the multiplicity polynomials
        ms = [m for row in rowdata for c in row.values() for m in c]
        self.mlo, self.mhi = min(ms), max(ms)
        # every vertex state is covered by the types?  (sum of multiplicities > 0)
        assert all(rowdata[i] for i in range(S)), "a state without types"
        self.t0 = t0

    def Mmat(self, q, rows=None):
        """M(q) and M(1/q) restricted to the given state indices (mod P)"""
        P = self.P
        rows = range(len(self.states)) if rows is None else rows
        pt = powtab(q, -max(abs(self.mlo), abs(self.mhi)), max(abs(self.mlo), abs(self.mhi)), P)
        off = max(abs(self.mlo), abs(self.mhi))
        nT = len(self.types)
        M = np.zeros((len(rows), nT), dtype=np.int64)
        Mb = np.zeros((len(rows), nT), dtype=np.int64)
        for i, si in enumerate(rows):
            for T, c in self.rowdata[si].items():
                for m, rk in c.items():
                    M[i, T] = (M[i, T] + rk * pt[m + off]) % P
                    Mb[i, T] = (Mb[i, T] + rk * pt[-m + off]) % P
        return M, Mb

    def Nmat(self, q, I, J, degs=None):
        """N_{s_i s_j}(q) mod P"""
        P = self.P
        if degs is None:
            degs = self.block.degrees(I, J)
        lo, hi = int(degs.min()), int(degs.max())
        pt = powtab(q, lo, hi, P)
        tot = pt[degs - lo].sum(axis=2) % P
        f = 0
        qk = 1
        for c in self.fact:
            f = (f + c * qk) % P
            qk = qk * q % P
        return (tot * f) % P

    def select_rows(self, q):
        """a set R of vertex states with M_R(q) invertible (pivot columns of M(q)^T)"""
        M, Mb = self.Mmat(q)
        piv = RC.pivots(M.T.copy(), self.P)
        return piv

    def solve(self, extra=4):
        P = self.P
        rnd = random.Random(17)
        nT = len(self.types)
        q0 = rnd.randrange(2, P - 1)
        R = self.select_rows(q0)
        log("  rank of the vertex-state multiplicity matrix M(q0) over GF(%d): %d of %d types (rows chosen: %d of %d "
            "states)  [%.0fs]" % (P, len(R), nT, len(R), len(self.states), time.time() - self.t0))
        if len(R) < nT:
            self.full_rank = False
            return False
        self.full_rank = True
        self.R = R
        # degree windows: reference (s_T, k_T) per type = first span entry
        ref = []
        for ty in self.types:
            vi, m, rk = ty["spans"][0]
            ref.append((self.sid_of_vertex(vi), m))
        rs = [r[0] for r in ref]
        dg = self.block.degrees(rs, rs)                         # nT x nT x nbij
        lo_N = dg.min(axis=2)
        hi_N = dg.max(axis=2) + 2 * self.block.N0
        kT = np.array([r[1] for r in ref], dtype=np.int64)
        self.lo = lo_N + kT[:, None] - kT[None, :]              # X_TT' lives in degrees [lo, lo + width]
        width = hi_N - lo_N
        W = int(width.max())
        self.W = W
        self.width = width
        # (coefficient bound: number of bijections times the largest coefficient of the q-factorial product)
        self.bound = len(self.block.perms) * max(self.fact)
        log("  degree window width W = %d (max over pairs; N_0 = %d); coefficient bound %d; evaluation points %d + %d" % (
            W, self.block.N0, self.bound, W + 1, extra))
        dgRR = self.block.degrees(R, R)
        pts, vals = [], []
        lo_min, lo_max = int(self.lo.min()), int(self.lo.max())
        while len(pts) < W + 1 + extra:
            q = rnd.randrange(2, P - 1)
            if q in pts:
                continue
            M, Mb = self.Mmat(q, R)
            try:
                Ai = np_inv(Mb, P)
                Bi = np_inv(M, P)
            except AssertionError:
                log("  point %d: M_R singular, skipped" % q)
                continue
            N = self.Nmat(q, R, R, dgRR)
            X = np_mm(np_mm(Ai, N, P), Bi.T, P)
            pt = powtab(q, -lo_max, -lo_min, P)               # q^{-lo}
            Y = (X * pt[(-self.lo) - (-lo_max)]) % P
            pts.append(q)
            vals.append(Y)
            if len(pts) % 10 == 0:
                log("    %d points  [%.0fs]" % (len(pts), time.time() - self.t0))
        V = np.array([[pow(q, d, P) for d in range(W + 1)] for q in pts[:W + 1]], dtype=np.int64)
        Vi = np_inv(V, P)
        Ys = np.stack([v.reshape(-1) for v in vals[:W + 1]])
        coef = np_mm(Vi, Ys, P)                                 # (W+1) x nT^2
        # extra points: the interpolating polynomial must reproduce them
        badx = 0
        for q, Y in zip(pts[W + 1:], vals[W + 1:]):
            pw = np.array([pow(q, d, P) for d in range(W + 1)], dtype=np.int64)
            pred = np_mm(pw[None, :], coef, P)[0]
            badx += int((pred != Y.reshape(-1) % P).sum())
        coef = coef.reshape(W + 1, nT, nT)
        # degrees beyond the per-pair width must vanish
        dd = np.arange(W + 1)[:, None, None]
        outside = int(((dd > width[None, :, :]) & (coef != 0)).sum())
        big = int((coef > self.bound).sum())
        log("  interpolation: extra-point mismatches %d; coefficients outside the window %d; coefficients above the bound "
            "%d (a negative or non-integral X would show here)  [%.0fs]" % (badx, outside, big, time.time() - self.t0))
        self.coef = coef
        self.interp_ok = (badx == 0 and outside == 0 and big == 0)
        return self.interp_ok

    def sid_of_vertex(self, vi):
        return self.sid[self.vstates[vi]]

    def X_at(self, q):
        P = self.P
        W = self.W
        nT = len(self.types)
        lo_min, lo_max = int(self.lo.min()), int(self.lo.max())
        pw = np.array([pow(q, d, P) for d in range(W + 1)], dtype=np.int64)
        Y = np_mm(pw[None, :], self.coef.reshape(W + 1, -1), P)[0].reshape(nT, nT)
        pt = powtab(q, lo_min, lo_max, P)
        return (Y * pt[self.lo - lo_min]) % P

    def verify(self, npts=3):
        """identity (*) at ALL pairs of distinct vertex states, at fresh random points"""
        P = self.P
        rnd = random.Random(4242)
        allI = list(range(len(self.states)))
        bad = 0
        tot = 0
        for _ in range(npts):
            q = rnd.randrange(2, P - 1)
            M, Mb = self.Mmat(q)
            X = self.X_at(q)
            lhs = np_mm(np_mm(Mb, X, P), M.T, P)
            # N in row blocks (memory)
            for a in range(0, len(allI), 256):
                I = allI[a:a + 256]
                N = self.Nmat(q, I, allI)
                bad += int((lhs[a:a + 256] != N).sum())
                tot += N.size
        log("  VERIFY (*) at all %d x %d pairs of vertex states, %d fresh points: %d mismatches of %d  [%.0fs]" % (
            len(allI), len(allI), npts, bad, tot, time.time() - self.t0))
        return bad == 0

    # -------------------------------------------------------------------------------------------------- positivity
    def regraded(self, offs):
        """regraded X'_TT'(q) = q^{c_T' - c_T} X_TT'(q) (P'_T = P_T<c_T>; actual degree c_T - c_T' + d <-> regraded d):
        returns (active, neg, mindeg, X0, X1, X2): active = both types have an offset; neg = a generator in regraded degree
        < 0; mindeg = lowest regraded degree with a generator (large if none); Xd = number of generators in regraded degree d"""
        nT = len(self.types)
        W = self.W
        act1 = np.array([o is not None for o in offs])
        c = np.array([0 if o is None else o for o in offs], dtype=np.int64)
        active = act1[:, None] & act1[None, :]
        j0 = (c[:, None] - c[None, :]) - self.lo            # window index of regraded degree 0
        nz = self.coef != 0
        J = np.arange(W + 1)[:, None, None]
        first = np.where(nz.any(axis=0), nz.argmax(axis=0), 10 ** 6)
        mindeg = np.where(first < 10 ** 6, first - j0, 10 ** 6)
        neg = mindeg < 0
        ii, kk = np.arange(nT)[:, None], np.arange(nT)[None, :]

        def at(d):
            idx = j0 + d
            ok = (idx >= 0) & (idx <= W)
            return np.where(ok, self.coef[np.clip(idx, 0, W), ii, kk], 0)
        return active, neg, mindeg, at(0), at(1), at(2)

    def positivity(self, offs, tag, quiet=False):
        nT = len(self.types)
        active, neg, mindeg, X0, X1, X2 = self.regraded(offs)
        eye = np.eye(nT, dtype=np.int64)
        bad0 = active & (X0 != eye)
        badn = active & neg
        viol = np.argwhere(bad0 | badn)
        idmiss = [T for T in range(nT) if active[T, T] and (X0[T, T] != 1 or neg[T, T])]
        B1 = Counter(X1[active].tolist())
        B2 = Counter(X2[active].tolist())                     # Lambda-generators in regraded degree 2
        D2 = Counter((X2 + len(self.block.ncol) * eye)[active].tolist())   # dim B'_2
        npairs = int(active.sum())
        if not quiet:
            log("  POSITIVITY [%s]: %d ordered pairs of types; violations (a Lambda-generator of g_T A g_T' in regraded "
                "degree < 0, or in degree 0 other than the identity) %d; types with End(P_T)_<=0 != kappa %d; dim B'_1 "
                "distribution %s (arrows %d); Lambda-generators in regraded degree 2: %s; dim B'_2 distribution %s" % (
                    tag, npairs, len(viol), len(idmiss), dict(sorted(B1.items())), sum(k * v for k, v in B1.items()),
                    dict(sorted(B2.items())), dict(sorted(D2.items()))))
            if len(viol):
                ex = Counter((int(min(mindeg[T, U], 0)), int(X0[T, U]), bool(T == U)) for T, U in viol)
                log("    violations by (lowest regraded degree, capped at 0; dim in degree 0; same type): %s" % dict(sorted(ex.items())))
                log("    first: %s" % [(self.types[T]["probe"], self.types[U]["probe"], int(mindeg[T, U]), int(X0[T, U]),
                                        offs[T], offs[U]) for T, U in viol[:4]])
        self.last_D2 = D2
        return viol, idmiss, B1, B2


def path_algebra_control():
    """R21c section C: quiver 1 -> 2 -> 3 (alpha, theta of degree 1) plus delta: 1 -> 3 of degree 3; fitted offsets 0, 0, 2.
    In the convention of this script (positions = generator degrees, X_TT' = dim_q of the components P_T -> P_T'), the
    resolution P_2<1> + P_3<3> -> P_1 has components P_2 -> P_1 (alpha) and P_3 -> P_1 (delta), so the Cartan matrix is
    X_21 = q, X_32 = q (theta), X_31 = q^2 + q^3 (alpha theta, delta), X_TT = 1."""
    X = {(0, 0): {0: 1}, (1, 1): {0: 1}, (2, 2): {0: 1}, (1, 0): {1: 1}, (2, 1): {1: 1}, (2, 0): {2: 1, 3: 1}}
    c = [0, 0, 2]
    viol = []
    for (T, U), dct in X.items():
        thr = c[T] - c[U]
        for deg, v in dct.items():
            d = deg - thr
            if d < 0 or (d == 0 and (T != U or v != 1)):
                viol.append((T + 1, U + 1, d, v))
    return viol


def main():
    a = sys.argv[1:]
    spath, rpath = a[0], a[1]
    P = int(a[a.index("--p") + 1]) if "--p" in a else 2147483647
    extra = int(a[a.index("--extra") + 1]) if "--extra" in a else 4
    rnd = random.Random(int(a[a.index("--seed") + 1]) if "--seed" in a else 5)
    states, ct = load_states(spath)
    if "--top" in a:
        types, label = load_top(rpath, spath)
    else:
        types, label = load_types(rpath)
    label = "%s [%s]" % (os.path.basename(rpath), os.path.basename(spath))
    log("F21c positivity: %s; prime %d; %d types (%d with survivors); offsets c_T %s" % (
        label, P, len(types), sum(1 for t in types if t["c"] is not None),
        dict(sorted(Counter(t["c"] for t in types if t["c"] is not None).items()))))
    C = Cartan(states, ct, types, P, rnd, label)
    ok = C.solve(extra=extra)
    res = dict(label=label, prime=P, ntypes=len(types), nstates=len(C.states), full_rank=C.full_rank)
    if not C.full_rank:
        log("  M has no full column rank: the Cartan matrix of the types is NOT determined by the vertex multiplicities")
        print(json.dumps(res))
        return
    vok = C.verify()
    res.update(interp_ok=ok, verify_ok=vok, W=C.W)
    offs = [t["c"] for t in types]
    viol, idmiss, B1, B2 = C.positivity(offs, "fitted offsets c_T")
    res.update(violations=int(len(viol)), id_missing=len(idmiss), B1={int(k): int(v) for k, v in B1.items()},
               X2gen={int(k): int(v) for k, v in B2.items()}, dimB2={int(k): int(v) for k, v in C.last_D2.items()},
               arrows=int(sum(k * v for k, v in B1.items())))
    # symmetry of X up to transposition (anti-involution: not assumed, reported)
    if "--controls" in a:
        vn, _, _, _ = C.positivity([None if c is None else -c for c in offs], "NEGATIVE CONTROL: all offsets negated")
        res["ctrl_negated"] = int(len(vn))
        # one offset changed: the type with the most arrows
        active, neg, mindeg, X0, X1, X2 = C.regraded(offs)
        deg_T = ((X1 > 0) & active).sum(axis=0) + ((X1 > 0) & active).sum(axis=1)
        if deg_T.max() > 0:
            T0 = int(deg_T.argmax())
            for dlt in (1, -1):
                o2 = list(offs)
                o2[T0] += dlt
                vv, _, _, _ = C.positivity(o2, "NEGATIVE CONTROL: c_T of type %s changed by %+d" % (types[T0]["probe"], dlt))
                res["ctrl_shift%+d" % dlt] = int(len(vv))
        pv = path_algebra_control()
        log("  NEGATIVE CONTROL (R21c's three-vertex path algebra, offsets 0, 0, 2): violations %s" % pv)
        res["ctrl_path_algebra"] = pv
    if "--out" in a:
        out = a[a.index("--out") + 1]
        # regraded low-degree data (degrees <= 2) of all pairs, for reuse
        active, neg, mindeg, X0, X1, X2 = C.regraded(offs)
        res["types"] = [dict(fp=t["fp"], probe=t["probe"], c=t["c"]) for t in types]
        res["regraded_B1"] = [[int(T), int(U), int(X1[T, U])] for T, U in np.argwhere(active & (X1 > 0))]
        res["regraded_X2gen"] = [[int(T), int(U), int(X2[T, U])] for T, U in np.argwhere(active & (X2 > 0))]
        res["regraded_B0_offdiag_or_neg"] = [[int(T), int(U), int(mindeg[T, U]), int(X0[T, U])]
                                             for T, U in np.argwhere(active & (neg | ((X0 > 0) & ~np.eye(len(types), dtype=bool))))]
        json.dump(res, open(out, "w"), default=int)
    log("RESULT %s" % json.dumps({k: v for k, v in res.items() if not k.startswith("regraded") and k != "types"},
                                 default=int))
    log("total %.0fs" % (time.time() - C.t0))


if __name__ == "__main__":
    main()
