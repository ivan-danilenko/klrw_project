"""
42 -- complement idempotents WITHOUT recursion (42 §2, Theorem 42.2): for a complement type T whose source state x has
no shifted summands (K(x) = 0) and c_T = 1,
    A_0 = (g_x A g_x)_0 = span{Phi_D : D: x -> x, delta(D) = 0}           (Cor. 38.7', k = 0; basis)
is semisimple, = kappa_T x prod_W Mat_{c_W}(kappa), and g_T is the unit of the 1-dimensional block kappa_T.  It is the
unique idempotent spanning
    Ann = {a in A_0 : a b = 0 for every degree-0 b: x -> y, y in Y1;  a b c = 0 for b: x -> y, c: y -> x, y in Y2}
where Y = the states of the other summands W != T of P'_x (whole: its state; complement: its source), Y1 = those y with
no shifted summand and min delta(x -> y) >= 0, Y2 = the rest (only delta = 0 push-pulls are used there).
Ann contains kappa_T (proved); dim Ann = 1 is certified by the RANK n_0 - 1 of the evaluation matrix (evaluation can
only lower the rank).  Then g_T = a / mu with a^2 = mu a.  The coefficients gamma_D of g_T = sum gamma_D Phi_D are
constants (degree 0), recovered by rational reconstruction.

As a module: Idem(C, dec, Kx).build(T) -> record (coefficients mod P and as fractions, certificates).
As a script (validation): compare with the stored idempotents of 26 (klrw json, sl_6 w3 / D_5 w5) or front 39's
formula idempotents (39_parts/<case>_G/<T>.pkl, full orbit, Q = 8, seed 39), and build all / a sample at D_6 w6:
    python3 42_idem.py CASE [--types a:b | --sample N | --list FILE] [--compare stored|39] [--seed S] [--tag NAME]
           [--resume] [--out PATH]

CHANGES AFTER R42 (2026-12-04, front-42 fixer; logs of this script that started before 2026-12-04 03:30 ran the version
of commit 8ab99be without them):
  * --out PATH: the output (and the checkpoint read by --resume) at PATH instead of 42_data/idem_<case>_<tag>.json.gz
    (the production driver puts it under its root).  Every write is atomic (42_lib.jdump, repair 2); --resume with an
    unreadable checkpoint starts afresh (logged) instead of crashing.  The final file has partial = False, n_requested
    (the number of types asked for) and code_sha; partial checkpoints every 200 types have partial = True.
  * (Y-i) RE-ASSERTED PER TYPE (R42 Q1, E7): the certificate of Theorem 42.2 is sound only if P_T is not a degree-0
    summand of any P'_y, y in Y.  For whole W, P'_y = P_W; for a complement summand W the decomposition of its source
    (42_data/decomp) must not contain T.  build() records rec["Yi"] and refuses (status "(Y-i) fails", not built) if it
    fails.  It holds at all 10 170 K = 0 types of D_6 omega_6 (42 §2.1, "no cycles").
"""
import os
import sys
import time
import json
import gzip
import pickle
import random
import importlib
from fractions import Fraction
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("42_lib")
P = L.P


def compress(M, m, rnd):
    """M: (k, n) int64 mod P.  Random projection to m columns (coefficients < 2^20), mod P (as 39_rel.compress)."""
    k, n = M.shape
    if n <= m:
        return M % P
    Rm = np.random.default_rng(rnd.randrange(2 ** 62)).integers(1, 2 ** 20, size=(n, m), dtype=np.int64)
    out = np.zeros((k, m), dtype=np.int64)
    for c0 in range(0, n, 1024):
        out = (out + (M[:, c0:c0 + 1024] @ Rm[c0:c0 + 1024]) % P) % P
    return out


def rank_kernel(M, rnd, extra=12):
    """rank mod P of the (k, n) matrix M and the RREF basis of its left kernel (rows of length k), after a random
    projection to k + extra columns (rank of the projection <= rank of M)"""
    k = M.shape[0]
    if k == 0:
        return 0, []
    Cm = compress(M, k + extra, rnd)
    return L.rank_mod([list(map(int, r)) for r in Cm])


def class_matrix(cls_list):
    """list of {key: (Q,)} -> (k, n) int64 matrix over the union of keys"""
    keys = sorted(set(kk for c in cls_list for kk in c))
    if not keys:
        return np.zeros((len(cls_list), 0), dtype=np.int64), keys
    Q = len(next(iter(next(c for c in cls_list if c).values())))
    M = np.zeros((len(cls_list), len(keys) * Q), dtype=np.int64)
    pos = {kk: i for i, kk in enumerate(keys)}
    for r, c in enumerate(cls_list):
        for kk, v in c.items():
            M[r, pos[kk] * Q:(pos[kk] + 1) * Q] = v
    return M, keys


def load_dec(case, C, recut=False):
    """{T: {W: {shift: mult}}} and K(T) for the complement types.  D6_w6: 42_data/decomp (exact, Gram series);
    other cases: front 39's decomposition from 26's combinations (all in degree 0).
    recut=True (D6_w6): the K > 0 types listed in 42_data/recut_D6_w6.json (42_recut.py) are cut at their new state x'
    instead of the source: C.st[T] := x' (MUTATES the Case), dec[T] := the decomposition of P'_x', K[T] := 0."""
    if case == "D6_w6":
        d = L.jload(os.path.join(L.DATA, "decomp_D6_w6.json.gz"))
        dec, K = {}, {}
        for T, r in d["rows"].items():
            dec[int(T)] = {int(W): {int(e): int(x) for e, x in p.items()} for W, p in r["dec"].items()}
            K[int(T)] = int(r["K"])
        if recut:
            rc = json.load(open(os.path.join(L.DATA, "recut_D6_w6.json")))
            for T, r in rc["rows"].items():
                if r["yi"]:
                    T = int(T)
                    C.st[T] = L.parse_state(r["state"])
                    dec[T] = {int(W): {0: int(p["0"])} for W, p in r["dec"].items()}
                    K[T] = 0
            L.log("recut: %d K > 0 types cut at a new state x' (42_recut.py)" % sum(1 for r in rc["rows"].values()
                                                                                   if r["yi"]))
        return dec, K
    I39 = importlib.import_module("39_idem")       # read-only import (decompose, gauss_solve)
    dec, K = {}, {}
    for T in range(C.n):
        if not C.whole[T]:
            dec[T] = {W: {0: m} for W, m in I39.decompose(C, T).items()}
            K[T] = 0
    return dec, K


class Idem:
    """complement idempotents g_T = sum_i gamma_i Phi_{D_i} (D_i: x -> x, delta 0) for K(x) = 0"""

    def __init__(self, C, dec, K, rnd=None):
        self.C, self.E = C, C.E
        self.dec, self.K = dec, K
        self.rnd = rnd or random.Random(4242)
        self.store = {}
        self._cos = {}

    def cos(self, s, t):
        """the double cosets s -> t with delta <= 2 in the order (delta, d) (slim: d, delta, Nd), preceded by nothing
        else; if min delta > 2 only the first coset (so that cos[0]['delta'] is always min delta)"""
        key = (s, t)
        if key not in self._cos:
            if len(self._cos) > 4000:
                self._cos.clear()
            slim, mn = L.cosets_low(self.E.adj, s, t, 2)
            if not slim or slim[0]["delta"] != mn:
                full = L.cosets(self.E.adj, s, t)
                slim = [dict(d=full[0]["d"], delta=full[0]["delta"], Nd=full[0]["Nd"])] + slim
            self._cos[key] = slim
        return self._cos[key]

    def load(self, path):
        """pre-built idempotents (rows with T, ds, gmod) -> store"""
        d = L.jload(path)
        n = 0
        for r in d["rows"]:
            if r.get("gmod"):
                self.store[int(r["T"])] = dict(gmod=[int(c) for c in r["gmod"]], ds=r["ds"], gamma=r["gamma"],
                                               n0=r["n0"], rank=r["rank"], cert=r["cert"], time=0.0)
                n += 1
        return n

    def apply(self, S, T):
        """walker: the factor g_T (T complement) applied to the state S (right-to-left); whole T: identity on M_x"""
        if self.C.whole[T]:
            return S
        g = self.get(T)
        if g is None:
            raise KeyError("no idempotent for type %d" % T)
        x = self.C.st[T]
        E = self.E
        return E.lin(*[(c, E.pp(S, x, x, d)) for c, d in zip(g["gmod"], g["ds"])])

    def get(self, T):
        if T not in self.store:
            self.store[T] = self.build(T)
        return self.store[T]

    def build(self, T):
        C, E = self.C, self.E
        x = C.st[T]
        t0 = time.time()
        rec = dict(T=T)
        if self.K.get(T, 0) > 0:
            rec["status"] = "K > 0 (shifted summands): not built by this construction"
            return None
        dec = self.dec[T]
        selfc = dec.get(T)
        others = {W: p for W, p in dec.items() if W != T}
        n0_pred = 1 + sum(v * v for p in others.values() for v in p.values())
        cself = self.cos(x, x)
        rec["min_delta_self"] = cself[0]["delta"]
        D0 = [c["d"] for c in cself if c["delta"] == 0]
        n0 = len(D0)
        rec["n0"] = n0
        rec["n0_pred"] = n0_pred
        ys = []
        for W in sorted(others, key=lambda W: (not C.whole[W], W)):      # whole summands first (cheapest chains)
            y = C.st[W]
            assert y != x, ("a summand with the same state", T, W)
            if y not in ys:
                ys.append(y)
        # [after R42] (Y-i), a hypothesis of the rank certificate: T is not a summand of P'_y for any y in Y.  Whole W:
        # P'_y = P_W.  Complement W (any state y = C.st[W] that is the state of a complement type): T not in its
        # decomposition.  Checked over every complement type whose state is one of the y (not only the summands).
        if not hasattr(self, "_cstate"):
            self._cstate = defaultdict(list)
            for V in self.dec:
                if not C.whole[V]:
                    self._cstate[C.st[V]].append(V)
        rec["Yi"] = all(T not in self.dec[V] for y in ys for V in self._cstate.get(y, []) if V != T)
        if not rec["Yi"]:
            rec["status"] = "(Y-i) fails: T is a summand of P'_y for some y in Y"
            rec["time"] = time.time() - t0
            self.fail = rec
            return None
        # the evaluation matrix (n0 rows; columns = class coefficients of a_i b over all chains b) is never formed:
        # each chain's block is multiplied by its own random projection (n_j x m, entries < 2^20) and accumulated
        m = n0 + 12
        acc = np.zeros((n0, m), dtype=np.int64)
        prng = np.random.default_rng(self.rnd.randrange(2 ** 62))
        nchain = 0
        y1 = y2 = 0
        rk, ker = 0, [[int(i == j) for j in range(n0)] for i in range(n0)]
        for y in ys:
            cxy = self.cos(x, y)
            Wy = [W for W in others if C.st[W] == y]
            Ky = max([0] + [self.K.get(W, 0) for W in Wy if not C.whole[W]])
            one_sided = cxy[0]["delta"] >= 0 and Ky == 0
            b_ds = [c["d"] for c in cxy if c["delta"] == 0]
            cols = []
            if one_sided:
                y1 += 1
                for d in b_ds:
                    cols.append(E.pp(E.start(), x, y, d))
            else:
                y2 += 1
                cyx = self.cos(y, x)
                c_ds = [c["d"] for c in cyx if c["delta"] == 0]
                for dc in c_ds:
                    Sc = E.pp(E.start(), y, x, dc)
                    for d in b_ds:
                        cols.append(E.pp(Sc, x, y, d))
            for Sb in cols:
                nchain += 1
                Mj, _ = class_matrix([E.classes(E.pp(Sb, x, x, d), x) for d in D0])
                nj = Mj.shape[1]
                for c0 in range(0, nj, 1024):
                    Rj = prng.integers(1, 2 ** 20, size=(min(1024, nj - c0), m), dtype=np.int64)
                    acc = (acc + (Mj[:, c0:c0 + 1024] @ Rj) % P) % P
            # early stop: the rank certificate n0 - 1 is reached (Theorem 42.2(c) allows any subsets B_y, C_y)
            rk, ker = L.rank_mod([list(map(int, r)) for r in acc])
            if rk >= n0 - 1:
                break
        rec["Y"] = dict(one_sided=y1, two_sided=y2, chains=nchain, of_states=len(ys))
        if n0 == 1:
            rk, ker = 0, [[1]]
        rec["rank"] = rk
        rec["cert"] = (rk == n0 - 1 and len(ker) == 1)
        if len(ker) != 1:
            rec["status"] = "kernel dimension %d (expected 1)" % len(ker)
            rec["time"] = time.time() - t0
            self.fail = rec
            return None
        gam = [int(v) for v in ker[0]]
        # normalise: a^2 = mu a
        S1 = E.lin(*[(c, E.pp(E.start(), x, x, d)) for c, d in zip(gam, D0) if c])
        S2 = E.lin(*[(c, E.pp(S1, x, x, d)) for c, d in zip(gam, D0) if c])
        c1, c2 = E.classes(S1, x), E.classes(S2, x)
        k0 = next(iter(c1))
        a0, b0 = c1[k0], c2.get(k0)
        mu = int(b0[0]) * pow(int(a0[0]), P - 2, P) % P if b0 is not None else 0
        prop = set(c1) == set(c2) and all(((c2[k] - mu * c1[k]) % P == 0).all() for k in c1)
        rec["a2_prop_a"] = prop
        rec["mu_nonzero"] = bool(mu)
        if not mu or not prop:
            rec["status"] = "a^2 is not a non-zero multiple of a"
            rec["time"] = time.time() - t0
            self.fail = rec
            return None
        imu = pow(mu, P - 2, P)
        gmod = [(c * imu) % P for c in gam]
        fr = [L.ratrec(c) for c in gmod]
        rec["ratrec"] = all(f is not None for f in fr)
        rec["gamma"] = [str(f) if f is not None else None for f in fr]
        rec["gmod"] = gmod
        rec["ds"] = D0
        rec["nterms"] = sum(1 for c in gmod if c)
        rec["time"] = time.time() - t0
        rec["status"] = "ok"
        return rec


def walk_json(E, s, terms):
    """walker state of a klrw json element (dots of the left state, then the word; parameters 1)"""
    dp = {}
    cnt = defaultdict(int)
    for p, a in enumerate(s):
        if a > 0:
            cnt[a] += 1
            dp["x_%d_%d" % (a, cnt[a])] = p
    parts = []
    for tm in terms:
        S = E.start()
        S = E.word(S, s, tm["word"])
        for nm, e in tm["dots"].items():
            S = E.dot(S, s, dp[nm], int(e))
        parts.append((L.fr_mod(Fraction(str(tm["coeff"]))), S))
    return E.lin(*parts)


def same_cls(a, b):
    k1 = set(k for k, v in a.items() if v.any())
    k2 = set(k for k, v in b.items() if v.any())
    return k1 == k2 and all((a[k] % P == b[k] % P).all() for k in k1)


def main():
    a = sys.argv[1:]
    case = a[0]
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 42
    cmp_ = a[a.index("--compare") + 1] if "--compare" in a else None
    Q = int(a[a.index("--Q") + 1]) if "--Q" in a else (8 if cmp_ else 4)
    rnd = random.Random(seed)
    t0 = time.time()
    C = L.Case(case, Q=Q, seed=39)
    E = C.E
    dec, K = load_dec(case, C, recut="--recut" in a)
    comps = [T for T in range(C.n) if not C.whole[T]]
    if "--types" in a:
        lo, hi = (int(v) for v in a[a.index("--types") + 1].split(":"))
        comps = [T for T in comps if lo <= T < hi]
    if "--list" in a:
        want = set(int(v) for v in open(a[a.index("--list") + 1]).read().split())
        comps = [T for T in comps if T in want]
    if "--sample" in a:
        comps = sorted(rnd.sample(comps, min(len(comps), int(a[a.index("--sample") + 1]))))
    L.log("%s: %d types, %d complements to build, |G| = %d, Q = %d, set-up %.1f s; compare with %s" % (
        case, C.n, len(comps), E.nG, Q, time.time() - t0, cmp_))
    ID = Idem(C, dec, K, rnd=random.Random(seed + 1))
    P0 = None
    if cmp_ == "stored":
        P0, wh = L.RL.load_case(case)
        assert wh == C.whole
    st = Counter()
    times = []
    out = []
    tag = a[a.index("--tag") + 1] if "--tag" in a else "run"
    # [after R42] --out PATH (also the checkpoint for --resume); default as before
    outp = a[a.index("--out") + 1] if "--out" in a else os.path.join(L.DATA, "idem_%s_%s.json.gz" % (case, tag))
    checkpoints = "--tag" in a or "--out" in a
    n_requested = len(comps)
    if "--resume" in a and checkpoints:
        if os.path.exists(outp):
            try:
                old = L.jload(outp)
                out = [r for r in old["rows"]]
                st.update(old.get("stat", {}))
            except Exception as ex:          # [after R42] an unreadable checkpoint: start afresh (it is overwritten)
                L.log("checkpoint %s UNREADABLE (%s: %s): starting afresh" % (outp, type(ex).__name__, ex))
                out = []
            done = set(int(r["T"]) for r in out)
            comps = [T for T in comps if T not in done]
            L.log("resumed from %s: %d types done, %d to do" % (outp, len(done), len(comps)))
    L.log("code: %s" % {f: L.sha(os.path.join(HERE, f))[:16] for f in ("42_idem.py", "42_lib.py")})
    for i, T in enumerate(comps):
        x = C.st[T]
        g = ID.get(T)
        if g is None:
            f = getattr(ID, "fail", {})
            st["NOT BUILT: %s" % (f.get("status") if f.get("T") == T else "K > 0")] += 1
            out.append(dict(T=T, status=f.get("status") if f.get("T") == T else "K>0"))
            continue
        times.append(g["time"])
        st["(Y-i) holds (T is not a summand of P'_y, y in Y): %s" % g.get("Yi")] += 1
        st["n0 = #(delta = 0 self cosets) = 1 + sum c^2: %s" % (g["n0"] == g["n0_pred"])] += 1
        st["min delta(x -> x) = 0: %s" % (g["min_delta_self"] == 0)] += 1
        st["rank certificate n0 - 1 (dim Ann = 1): %s" % g["cert"]] += 1
        st["a^2 = mu a, mu != 0: %s" % (g["a2_prop_a"] and g["mu_nonzero"])] += 1
        st["coefficients reconstructed as fractions: %s" % g["ratrec"]] += 1
        # g^2 = g at the base point (on M_x), g != 0
        Sg = ID.apply(E.start(), T)
        Sgg = ID.apply(Sg, T)
        cg, cgg = E.classes(Sg, x), E.classes(Sgg, x)
        st["g != 0: %s" % bool(cg)] += 1
        st["g^2 = g (base point, all value sets): %s" % same_cls(cg, cgg)] += 1
        if cmp_ == "stored":
            Ss = walk_json(E, x, P0["g_json"][T])
            st["g = stored idempotent of 26 (klrw json): %s" % same_cls(cg, E.classes(Ss, x))] += 1
        elif cmp_ == "39":
            p = os.path.join(L.SCRATCH, "39_parts", "%s_G" % case, "%d.pkl" % T)
            if os.path.exists(p):
                G39 = pickle.load(open(p, "rb"))
                b39 = {int(k): (v[:, E.e].astype(np.int64)) % P for k, v in G39.items()}
                st["g = front 39's formula idempotent (base point): %s" % same_cls(cg, b39)] += 1
            else:
                st["front 39's idempotent not on disk"] += 1
        # negative control: one coefficient changed -> not idempotent
        if i < 20:
            gm = list(g["gmod"])
            j = next(k for k, c in enumerate(gm) if c)
            gm[j] = (gm[j] + 12345) % P
            Sb = E.lin(*[(c, E.pp(E.start(), x, x, d)) for c, d in zip(gm, g["ds"])])
            Sbb = E.lin(*[(c, E.pp(Sb, x, x, d)) for c, d in zip(gm, g["ds"])])
            st["control (one coefficient + 12345): not idempotent: %s" % (not same_cls(E.classes(Sb, x),
                                                                                  E.classes(Sbb, x)))] += 1
        st["terms of g_T: %d" % g["nterms"]] += 0
        out.append(dict(T=T, n0=g["n0"], rank=g["rank"], cert=g["cert"], gamma=g["gamma"], gmod=g["gmod"],
                        ds=g["ds"], Y=g["Y"], Yi=g.get("Yi"), time=round(g["time"], 4)))
        if (i + 1) % 200 == 0 and checkpoints:
            L.jdump(dict(case=case, Q=Q, rows=out, stat=dict(st), partial=True, n_requested=n_requested), outp)
        if (i + 1) % 200 == 0 or i + 1 == len(comps):
            ts = sorted(times)
            L.log("  %d / %d; time per idempotent median %.3f s, mean %.3f s, max %.3f s; %s" % (
                i + 1, len(comps), ts[len(ts) // 2], sum(ts) / len(ts), ts[-1],
                {k: v for k, v in st.items() if v}))
    L.log("RESULT %s idempotents:" % case)
    for k, v in sorted(st.items()):
        if v:
            L.log("   %6d  %s" % (v, k))
    if times:
        ts = sorted(times)
        L.log("   time per idempotent: median %.3f s, mean %.3f s, p90 %.3f s, max %.3f s (n = %d)" % (
            ts[len(ts) // 2], sum(ts) / len(ts), ts[int(0.9 * len(ts))], ts[-1], len(ts)))
    L.jdump(dict(case=case, Q=Q, rows=out, stat=dict(st), partial=False, n_requested=n_requested, seed=seed,
                 code_sha={f: L.sha(os.path.join(HERE, f)) for f in ("42_idem.py", "42_lib.py")}), outp)
    L.log("wrote %s (%d rows)" % (outp, len(out)))


if __name__ == "__main__":
    main()
