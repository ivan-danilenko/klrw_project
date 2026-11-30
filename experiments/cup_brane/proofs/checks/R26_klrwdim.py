#!/usr/bin/env python3
"""
R26 -- referee: graded dimensions of g_s A g_t computed in the KLRW algebra (klrw, read-only, through alg.py) with the
divided-power idempotents g = r_c^{-1} x_i psi_i of the runs (length <= 2), compared with the combinatorial G_st of the
referee's R26_gst.py.  Tests Lemma 26.1 / Definition 26.1 including the position of A g_s inside A e_s:
    literal reading of 26 (Def. 26.1, Lemma 26.1):   dim (g_s A g_t)_e = [q^e] G_st
    balanced reading (offsets o_s = N_s, 26 section 4): dim (g_s A g_t)_e = [q^{e - N_s + N_t}] G_st.
Rank of span{ g_s b g_t : b in the basis (dot monomial at s) x (bubble-sort reduced word of a bijection) of (e_s A e_t)_e },
parameters specialised to fixed random non-zero rationals (the factor r^{-1} applied after evaluation).

    sage -python R26_klrwdim.py CASE --emin a --emax b [--sample N] [--seed S]
"""
import sys
import os
import time
import random
import itertools
import importlib
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
R = importlib.import_module("R26_gst")
from alg import Alg  # noqa: E402
from sage.all import QQ, matrix  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


CT = {"A3_w2": ["A", 3], "D4_w1": ["D", 4], "A4_w2": ["A", 4]}


class KL:
    def __init__(self, case, seed=1):
        self.case = case
        seq = case.fmt(R.block_states(case)[0])
        self.A = Alg(CT[case.name], seq, base=QQ)
        self.K = self.A.K
        D = self.A.D
        self.names = [str(g) for g in D.gens()]
        self.isdot = [nm.startswith("x_") for nm in self.names]
        rnd = random.Random(seed)
        self.val = {}
        for nm in self.names:
            if not nm.startswith("x_"):
                self.val[nm] = QQ(rnd.choice([2, 3, 5, 7, -2, -3])) / rnd.choice([1, 2, 3])
        self._g = {}

    def ev(self, z):
        """element -> dict (braid, dot exponent tuple) -> rational, parameters evaluated"""
        out = defaultdict(lambda: QQ(0))
        for b, poly in z:
            for exp, c in poly.dict().items():
                dexp = []
                v = QQ(c)
                for nm, e, isd in zip(self.names, exp, self.isdot):
                    if isd:
                        dexp.append(e)
                    elif e:
                        v *= self.val[nm] ** e
                if v:
                    out[(b, tuple(dexp))] += v
        return {k: v for k, v in out.items() if v}

    def g(self, s):
        """(element, scalar): g_s = scalar * element, element = prod over runs of x_i psi_i"""
        if s in self._g:
            return self._g[s]
        A = self.A
        seq = self.case.fmt(s)
        el = A.e(seq)
        sc = QQ(1)
        i = 0
        while i < len(s):
            j = i
            while s[i] > 0 and j + 1 < len(s) and s[j + 1] == s[i]:
                j += 1
            k = j - i + 1
            if k == 2:
                el = el * (A.dot(seq, i + 1) * A.x(seq, i + 1))
                sc /= self.val["r_%d" % s[i]]
            elif k > 2:
                raise NotImplementedError("runs of length > 2")
            i = j + 1
        self._g[s] = (el, sc)
        return el, sc

    def basis(self, s, t, e):
        """basis elements of (e_s A e_t)_e: dot monomial at s times a reduced word of a bijection"""
        A = self.A
        case = self.case
        seq = case.fmt(s)
        out = []
        blackpos = [p for p, x in enumerate(s) if x > 0]
        for w, word, dg in bijection_words(case, s, t):
            rem = e - dg
            if rem < 0 or rem % 2:
                continue
            k = rem // 2
            br = A.word(seq, tuple(word))
            for mono in itertools.combinations_with_replacement(blackpos, k):
                el = A.e(seq)
                for p in mono:
                    el = el * A.dot(seq, p + 1)
                out.append(el * br)
        return out

    def dim_gAg(self, s, t, e):
        gs, cs = self.g(s)
        gt, ct = self.g(t)
        rows = []
        for b in self.basis(s, t, e):
            rows.append(self.ev(gs * b * gt))
        if not rows:
            return 0
        keys = sorted(set(k for r in rows for k in r), key=str)
        if not keys:
            return 0
        kid = {k: i for i, k in enumerate(keys)}
        M = matrix(QQ, len(rows), len(keys), sparse=True)
        for i, r in enumerate(rows):
            for k, v in r.items():
                M[i, kid[k]] = v
        return M.rank()


def bijection_words(case, s, t):
    """(bijection, bubble-sort reduced word (1-based crossing positions, first letter first), deg psi_w)"""
    pos_t = defaultdict(list)
    for p, x in enumerate(t):
        if x > 0:
            pos_t[x].append(p)
    src = defaultdict(list)
    for p, x in enumerate(s):
        if x > 0:
            src[x].append(p)
    rs = [p for p, x in enumerate(s) if x < 0]
    rt = [p for p, x in enumerate(t) if x < 0]
    cols = sorted(src)
    for combo in itertools.product(*[itertools.permutations(pos_t[c]) for c in cols]):
        w = {}
        for c, im in zip(cols, combo):
            for a, b in zip(src[c], im):
                w[a] = b
        for a, b in zip(rs, rt):
            w[a] = b
        cur = list(range(len(s)))            # source strand at each current position
        word = []
        changed = True
        while changed:
            changed = False
            for i in range(len(s) - 1):
                if w[cur[i]] > w[cur[i + 1]]:
                    cur[i], cur[i + 1] = cur[i + 1], cur[i]
                    word.append(i + 1)
                    changed = True
        dg = sum(case.d(s[a], s[b]) for a in range(len(s)) for b in range(a + 1, len(s)) if w[a] > w[b])
        assert len(word) == sum(1 for a in range(len(s)) for b in range(a + 1, len(s)) if w[a] > w[b])
        yield w, word, dg


def main():
    a = sys.argv[1:]
    name = a[0]
    emin = int(a[a.index("--emin") + 1]) if "--emin" in a else -2
    emax = int(a[a.index("--emax") + 1]) if "--emax" in a else 2
    nsample = int(a[a.index("--sample") + 1]) if "--sample" in a else None
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 1
    case = R.Case(name)
    KLw = KL(case, seed=seed)
    log("%s: parameters %s" % (name, KLw.val))
    block = R.block_states(case)
    D = R.Deg(case)
    X = D.self_degrees(block)
    whole = []
    for i, s in enumerate(block):
        if R.q0_from_degs(case, s, s, list(X[i]))[0] == 1:
            whole.append(s)
    # one whole state per Foata class (whole states of a commutation class are isomorphic without shift)
    fo = {}
    for s in whole:
        fo.setdefault(R.foata(case, s), s)
    reps = [fo[k] for k in sorted(fo)]
    log("whole states %d, Foata classes %d; with a run: %d" % (len(whole), len(reps), sum(1 for s in reps if R.N_of(s))))
    # idempotency check
    badg = 0
    for s in reps:
        if R.N_of(s):
            gs, cs = KLw.g(s)
            z1 = KLw.ev(gs * gs)
            z2 = KLw.ev(gs)
            z1 = {k: v * cs for k, v in z1.items()}     # cs^2 * (gs gs) == cs * gs  <=>  cs * (gs gs) == gs
            if {k: v for k, v in z1.items() if v} != z2:
                badg += 1
    log("idempotency g^2 = g of r^{-1} x_i psi_i (all run states among the representatives): failures %d" % badg)
    pairs = [(s, t) for s in reps for t in reps]
    if nsample and nsample < len(pairs):
        random.Random(seed).shuffle(pairs)
        pairs = pairs[:nsample]
    stats = Counter()
    nmis_lit = nmis_bal = 0
    first = []
    for pi, (s, t) in enumerate(pairs):
        degs = R.brute_degs(case, s, t)
        Gs = R.G_series_from_degs(case, s, t, degs, emax + 6)
        Ns, Nt = R.N_of(s), R.N_of(t)
        for e in range(emin, emax + 1):
            dk = KLw.dim_gAg(s, t, e)
            lit = Gs.get(e, 0)
            bal = Gs.get(e - Ns + Nt, 0)
            stats[(Ns - Nt != 0, dk == lit, dk == bal)] += 1
            if dk != bal:
                nmis_bal += 1
                if len(first) < 5:
                    first.append(("bal", case.fmt(s), case.fmt(t), e, dk, bal))
            if dk != lit:
                nmis_lit += 1
        if (pi + 1) % 200 == 0:
            log("  %d / %d pairs; stats %s" % (pi + 1, len(pairs), dict(stats)))
    log("RESULT %s: %d pairs x element degrees %d..%d; (N_s != N_t, klrw = literal, klrw = balanced) counts: %s" % (
        name, len(pairs), emin, emax, dict(stats)))
    log("mismatches with the balanced reading: %d; with the literal reading: %d; first balanced mismatches %s" % (
        nmis_bal, nmis_lit, first))


if __name__ == "__main__":
    main()
