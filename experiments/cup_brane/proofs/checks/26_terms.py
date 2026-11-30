#!/usr/bin/env python3
"""
26 -- Task 2: the terms of the minimal resolution of the cup from the Cartan matrix of the types (pure python3 + numpy;
no KLRW product, no brane).

Input: the isomorphism classes of whole states (26_whole.py run CASE -> 26_data/whole_CASE.json), optionally completed by
non-monomial classes (26_canon.py -> 26_data/canon_CASE.json: each extra type as an integral combination of state classes).
For representatives b_T = [A g_{s_T}] (balanced normalisation, Prop. 26.3) the regraded Cartan matrix is
    C'_{TU}(q) = <b_T, b_U> = G_{s_T s_U}(q)            (26_whole.py, basis theorem)
and, if the minimal resolution of L is linear (Lemma 26.6), its Ext polynomials E_U(t) = sum_h dim Ext^h(L, L_U) t^h satisfy
    C'(q) E(-q) = e_c      (c = the cover type),     i.e.   E_U(t) = [C'(-t)^{-1}]_{U c}.                    (26.6)

    python3 26_terms.py CASE [--validate]      (--validate: compare with 23's model t^codim IP(K_T) by round-5 labels, and
                                                with 21_data/types.json where available)
"""
import sys
import os
import json
import time
import importlib
from collections import defaultdict, Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
W = importlib.import_module("26_whole")
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


# ------------------------------------------------------------------------------------------------ pair series
class Pairing:
    """exact truncated series G_{ab}(q) = q^{N_a+N_b} sum_w q^{deg w} / ((1-q^2)^n R_a R_b) for lists of states"""

    def __init__(self, case):
        self.case = case
        self.Lb = W.Labels(case)

    def _pos(self, states):
        Lb = self.Lb
        pos = np.zeros((len(states), Lb.L), dtype=np.int64)
        for si, s in enumerate(states):
            cnt = Counter()
            rj = 0
            for p_, x in enumerate(s):
                if x > 0:
                    pos[si, Lb.lid[("b", x, cnt[x])]] = p_
                    cnt[x] += 1
                else:
                    pos[si, Lb.lid[("r", rj)]] = p_
                    rj += 1
        return pos

    def series(self, A, B, emax, emin=None, chunk=300):
        """returns (emin, arr) with arr[i, j, e - emin] = [q^e] G_{A_i B_j} for emin <= e <= emax"""
        Lb = self.Lb
        L = Lb.L
        n = self.case.nblack
        pa, pb = self._pos(A), self._pos(B)
        Ua = np.sign(pa[:, None, :] - pa[:, :, None]).astype(np.float64)
        Ub = np.sign(pb[:, None, :] - pb[:, :, None]).astype(np.float64)
        Fa = (Lb.cd[None] * Ua).reshape(len(A), L * L)
        Na = np.array([W.Nruns(s) for s in A], dtype=np.int64)
        Nb = np.array([W.Nruns(s) for s in B], dtype=np.int64)
        Ubw = [Ub[:, w][:, :, w].reshape(len(B), L * L) for w in Lb.perms]
        # lowest exponent
        if emin is None:
            emin = 10 ** 9
            for a0 in range(0, len(A), chunk):
                I = slice(a0, min(len(A), a0 + chunk))
                for G in Ubw:
                    dg = np.rint((2 * Lb.C0 - Fa[I] @ G.T) / 4).astype(np.int64) + Na[I, None] + Nb[None, :]
                    emin = min(emin, int(dg.min()))
        width = emax - emin + 1
        cnt = np.zeros((len(A), len(B), max(width, 1)), dtype=np.int64)
        if width <= 0:
            return emin, cnt[:, :, :0]
        for a0 in range(0, len(A), chunk):
            I = np.arange(a0, min(len(A), a0 + chunk))
            for G in Ubw:
                dg = np.rint((2 * Lb.C0 - Fa[I] @ G.T) / 4).astype(np.int64) + Na[I, None] + Nb[None, :]
                ii, jj = np.nonzero(dg <= emax)
                np.add.at(cnt, (I[ii], jj, dg[ii, jj] - emin), 1)
        # multiply by S(q^2) per pattern pair
        out = np.zeros_like(cnt)
        pa_ = [W.runlens(s) for s in A]
        pb_ = [W.runlens(s) for s in B]
        groups = defaultdict(list)
        for i in range(len(A)):
            for j in range(len(B)):
                groups[(pa_[i], pb_[j])].append((i, j))
        M = width // 2 + 1
        for (r1, r2), lst in groups.items():
            S = W.Sseries(n, r1, r2, M)
            ii = np.array([x[0] for x in lst])
            jj = np.array([x[1] for x in lst])
            src = cnt[ii, jj]
            acc = np.zeros_like(src)
            for k, sk in enumerate(S):
                if sk == 0 or 2 * k >= width:
                    continue
                acc[:, 2 * k:] += sk * src[:, :width - 2 * k]
            out[ii, jj] = acc
        return emin, out


# ------------------------------------------------------------------------------------------------ heap / cover
def heap_word(case):
    """a linear extension of the minuscule heap: from omega_k, repeatedly subtract a simple root alpha_i with
    <current, alpha_i^vee> = 1 (smallest i), until w0 omega_k is reached"""
    C = case.C
    n = len(C)
    k = case.k
    cur = [1 if i == k - 1 else 0 for i in range(n)]          # fundamental weight coordinates
    word = []
    while True:
        cand = [i for i in range(n) if cur[i] == 1]
        if not cand:
            break
        i = cand[0]
        word.append(i + 1)
        cur = [cur[j] - C[i][j] for j in range(n)]
        if all(x <= 0 for x in cur):
            break
    return word


def cover_state(case):
    w = heap_word(case)
    assert sorted(w) == sorted(c for c, m in case.ncol.items() for _ in range(m)), (w, case.ncol)
    return tuple([case.reds[0]] + w + [case.reds[1]])


# ------------------------------------------------------------------------------------------------ Ext from Cartan
def ext_from_cartan(Cp, c, hmax):
    """Cp[T, U, d] = [q^d] C'_{TU} (d = 0..hmax), Cp[:, :, 0] = I.  Returns X[U, h] = [t^h] E_U(t) from C'(q) E(-q) = e_c."""
    nT = Cp.shape[0]
    x = np.zeros((nT, hmax + 1), dtype=np.int64)
    x[c, 0] = 1
    for d in range(1, hmax + 1):
        acc = np.zeros(nT, dtype=np.int64)
        for j in range(1, d + 1):
            acc += Cp[:, :, j] @ x[:, d - j]
        x[:, d] = -acc
    sgn = np.array([(-1) ** h for h in range(hmax + 1)], dtype=np.int64)
    return x * sgn[None, :]


def load_types(case, name, canon=None):
    d = json.load(open(os.path.join(HERE, "26_data", "whole_%s.json" % name)))
    reps = [case.parse(c["member"]) for c in d["classes"]]
    return d, reps


def main():
    a = sys.argv[1:]
    name = a[0]
    case = W.Case(name)
    N = len(heap_word(case))
    hmax = 2 * N + 2
    d, reps = load_types(case, name)
    # types as integral combinations of state classes: whole ones = single states; extra (non-monomial) ones from
    # 26_data/canon_CASE.json (26_canon.py)
    combos = [{s: 1} for s in reps]
    cpath = os.path.join(HERE, "26_data", "canon_%s.json" % name)
    if os.path.exists(cpath) and "--nocanon" not in a:
        cn = json.load(open(cpath))
        for x in cn["new"]:
            combos.append({case.parse(st): int(co) for st, co in x["combination"]})
    nT = len(combos)
    states = sorted(set(s for cb in combos for s in cb), key=lambda s: (s not in set(reps), s))
    sidx = {s: i for i, s in enumerate(states)}
    log("%s: %d types (%d whole-state classes + %d non-monomial), %d states involved, dim G/P = %d, hmax %d" % (
        name, nT, len(reps), nT - len(reps), len(states), N, hmax))
    PR = Pairing(case)
    emin, arr = PR.series(states, states, hmax)
    log("Gram matrix of the states up to q^%d: lowest exponent %d" % (hmax, emin))
    assert emin >= 0
    Gs = np.zeros((len(states), len(states), hmax + 1), dtype=np.int64)
    Gs[:, :, emin:] = arr[:, :, :hmax + 1 - emin]
    Cm = np.zeros((len(states), nT), dtype=np.int64)
    for T, cb in enumerate(combos):
        for s, co in cb.items():
            Cm[sidx[s], T] += co
    Cmf = Cm.astype(np.float64)
    Cp = np.zeros((nT, nT, hmax + 1), dtype=np.int64)
    for dd in range(hmax + 1):
        Cp[:, :, dd] = np.rint(Cmf.T @ Gs[:, :, dd].astype(np.float64) @ Cmf).astype(np.int64)
    I0 = Cp[:, :, 0]
    log("positivity in the balanced normalisation: C'_0 = identity: %s; symmetric: %s; negative coefficients: %d; arrows "
        "(q^1 entries, ordered pairs) %d, all <= 1: %s" % ((I0 == np.eye(nT, dtype=np.int64)).all(),
                                                           (Cp == Cp.transpose(1, 0, 2)).all(), int((Cp < 0).sum()),
                                                           int((Cp[:, :, 1] > 0).sum()), int(Cp[:, :, 1].max()) <= 1))
    cs = cover_state(case)
    e2, ca = PR.series([cs], reps, 0)
    hit = [j for j in range(len(reps)) if e2 <= 0 and ca[0, j, -e2] > 0]
    log("cover state %s: whole: %s; its class: %s" % (case.fmt(cs), W.g0(case, cs)[0] == 1, hit))
    assert len(hit) == 1
    c = hit[0]
    X = ext_from_cartan(Cp, c, hmax)
    neg = int((X < 0).sum())
    top = int((X[:, hmax - 1:] != 0).sum())
    tot = X.sum(axis=0)
    log("Ext polynomials from (26.6): negative coefficients %d; non-zero beyond h = 2N: %d; types with E_U = 0: %d" % (
        neg, top, int((X.sum(axis=1) == 0).sum())))
    log("terms by h: %s; total summands %d" % ([int(x) for x in tot[:2 * N + 1]], int(tot.sum())))
    out = dict(case=name, ntypes=nT, cover=case.fmt(cs), cover_type=c, hmax=hmax,
               types=[dict(member=(case.fmt(reps[T]) if T < len(reps) else None),
                           combination=[[case.fmt(s), co] for s, co in combos[T].items()], ext=[int(x) for x in X[T]])
                      for T in range(nT)],
               terms_by_h=[int(x) for x in tot])
    json.dump(out, open(os.path.join(HERE, "26_data", "terms_%s.json" % name), "w"))
    if "--validate" in a:
        validate(case, name, reps, X)
    if "--controls" in a:
        # (a) wrong cover: the type with the most arrows other than c
        deg = (Cp[:, :, 1] > 0).sum(axis=1)
        c2 = int(np.argsort(-deg)[0] if np.argsort(-deg)[0] != c else np.argsort(-deg)[1])
        Xa = ext_from_cartan(Cp, c2, hmax)
        # (b) no sign alternation: E(q) = C'(q)^{-1} e_c read without (-1)^h
        Xb = ext_from_cartan(Cp, c, hmax) * np.array([(-1) ** h for h in range(hmax + 1)])[None, :]
        # (c) one type (the one with most arrows) moved by one degree: C'_{TU} -> q^{+-1} C'_{TU}
        T = int(np.argsort(-deg)[0])
        Cc = Cp.copy()
        sh = np.zeros_like(Cc)
        sh[T, :, 1:] = Cc[T, :, :-1]
        sh[:, T, 1:] = Cc[:, T, :-1]
        sh[T, T] = Cc[T, T]
        Cc[T, :] = sh[T, :]
        Cc[:, T] = sh[:, T]
        Xc = ext_from_cartan(Cc, c, hmax)
        log("CONTROLS: (a) cover replaced by type %d: negative coefficients %d; (b) without the sign (-1)^h: negative %d; "
            "(c) type %d shifted by q: C'_0 = I still: %s, negative coefficients %d, changed types %d" % (
                c2, int((Xa < 0).sum()), int((Xb < 0).sum()), T, (Cc[:, :, 0] == np.eye(nT)).all(), int((Xc < 0).sum()),
                int((Xc != X).any(axis=1).sum())))
    return X


def validate(case, name, reps, X):
    CH = importlib.import_module("23_chars")
    ct = (case.t, case.n + (1 if case.t == "A" else 0))
    comps = {c["name"]: c for c in CH.components(ct)}
    wb = json.load(open(os.path.join(HERE, "23_data", "wholebig_%s.json" % name)))
    lab = {}
    for kind in ("ordinary", "divided"):
        for nm, lst in wb[kind].items():
            for x in lst:
                lab[case.parse(x)] = nm
    bad = 0
    used = set()
    for T, s in enumerate(reps):
        nm = lab[s]
        used.add(nm)
        cc = comps[nm]
        model = [0] * X.shape[1]
        for dd, k in enumerate(cc["ip"]):
            model[cc["codim"] + 2 * dd] += k
        if list(X[T]) != model:
            bad += 1
            if bad <= 5:
                log("   MISMATCH %s %s: computed %s, model %s" % (nm, case.fmt(s), list(X[T]), model))
    log("VALIDATION (type by type, round-5 labels; model t^codim IP(K_T) = the KLRW Ext data of 23 section 0): %d of %d "
        "types differ; labels used %d" % (bad, len(reps), len(used)))
    tj = json.load(open(os.path.join(HERE, "21_data", "types.json")))
    if name in tj:
        mine = Counter()
        for T in range(len(reps)):
            mine[tuple(int(x) for x in X[T])] += 1
        theirs = Counter()
        for ty in tj[name]["types"]:
            v = [0] * X.shape[1]
            for i, k in enumerate(ty["ext"]):
                v[ty["shift_t"] + 2 * i] += k
            theirs[tuple(v)] += 1
        log("VALIDATION against 21_data/types.json (exact KLRW, multisets of Ext polynomials): equal: %s" % (mine == theirs))


if __name__ == "__main__":
    main()
