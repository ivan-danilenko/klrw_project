"""
39 -- the graded Cartan matrix C' of the types modulo q^3, from the states alone (26 Lemma 26.1; no KLRW product), for
EVERY pair of types; the arrows {[q^1]C' = 1}; b = [q^2]C' at every pair; the checks (F1) low part ([q^0]C' = delta, no
negative powers), [q^1]C' <= 1 ((F5), first half), (F4) connectivity of the arrow quiver.

Copied (SHA-256 of the sources at the time of copying):
  * 26_whole.py 8159cbce631142e05ec1d8dc2275d521c26fe426e7edc563434e74fa498cfcbe: cartan, minuscule_weights, CASES,
    runs, pmul, pinv, Rpoly, Sseries, Nruns, runlens, Labels (the state-pair degree of a bijection by sign matrices);
  * 26_terms.py af02049f0577843fee82a308746dcfbdcc1ec4ab84066c6a28ba75c6462acb5b: Pairing.series (G_{ab}(q) =
    q^{N_a+N_b} sum_w q^{deg w} / ((1-q^2)^n R_a R_b)), rewritten so that the multiplication by S(q^2) is vectorised
    by run-pattern classes (the original loops over all pairs in Python).
C'_{TV} = sum_{s,t} M[s,T] M[t,V] G_{st} with M the states x types matrix of 26's combinations (whole: its state;
complement: the integer combination of states of 26_thresh).

Output: 39_data/cartan_<case>.json.gz in 34's / 36's format (ntypes, whole, arrows, c2, checks, connected).

    python3 39_cartan.py CASE [--emax 2]
"""
import os
import sys
import time
import json
import gzip
import itertools
from collections import Counter, defaultdict, deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = time.time()


def log(*a):
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print("[%7.1fs]" % (time.time() - T0), *a, "{%.2f GB}" % (r / 2 ** 30), flush=True)


# ------------------------------------------------------------------------------------------------ copied from 26_whole
def cartan(t, n):
    C = [[0] * n for _ in range(n)]
    for i in range(n):
        C[i][i] = 2
    if t == "A":
        E = [(i, i + 1) for i in range(1, n)]
    elif t == "D":
        E = [(i, i + 1) for i in range(1, n - 1)] + [(n - 2, n)]
    else:
        raise ValueError(t)
    for a, b in E:
        C[a - 1][b - 1] = C[b - 1][a - 1] = -1
    return C, set(frozenset(e) for e in E)


def minuscule_weights(C, k):
    n = len(C)
    out = {tuple([0] * n)}
    fr = [tuple([0] * n)]
    while fr:
        new = []
        for b in fr:
            for i in range(n):
                pair = (1 if i == k - 1 else 0) - sum(b[j] * C[j][i] for j in range(n))
                if pair > 0:
                    nb = tuple(b[j] + (1 if j == i else 0) for j in range(n))
                    if nb not in out:
                        out.add(nb)
                        new.append(nb)
        fr = new
    return sorted(out)


CASES = {"A3_w2": ("A", 3, 2, 2), "A4_w2": ("A", 4, 2, 3), "A5_w2": ("A", 5, 2, 4), "D4_w1": ("D", 4, 1, 1),
         "D5_w1": ("D", 5, 1, 1), "D6_w1": ("D", 6, 1, 1), "A5_w3": ("A", 5, 3, 3), "A6_w3": ("A", 6, 3, 4),
         "D5_w5": ("D", 5, 5, 4)}


class Case:
    def __init__(self, name):
        t, n, k, ks = CASES[name]
        self.name, self.t, self.n, self.k, self.ks = name, t, n, k, ks
        self.C, self.adj = cartan(t, n)
        W1 = minuscule_weights(self.C, k)
        self.content = max(W1, key=sum)
        self.ncol = {c + 1: m for c, m in enumerate(self.content) if m}
        self.nblack = sum(self.content)
        self.reds = (-k, -ks)

    def d(self, a, b):
        if a < 0 and b < 0:
            return 0
        if a < 0 or b < 0:
            r, c = (a, b) if a < 0 else (b, a)
            return 1 if c == -r else 0
        if a == b:
            return -2
        return 1 if frozenset((a, b)) in self.adj else 0


def runs(s):
    out, i = [], 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i] and s[i] > 0:
            j += 1
        out.append((s[i], j - i + 1))
        i = j + 1
    return out


def pmul(a, b, M):
    out = [0] * (M + 1)
    for i, x in enumerate(a[:M + 1]):
        if x:
            for j, y in enumerate(b[:M + 1 - i]):
                out[i + j] += x * y
    return out


def pinv(a, M):
    assert a[0] == 1
    out = [0] * (M + 1)
    out[0] = 1
    for m in range(1, M + 1):
        out[m] = -sum(a[j] * out[m - j] for j in range(1, min(m, len(a) - 1) + 1))
    return out


def Rpoly(kk):
    p = [1]
    for j in range(1, kk + 1):
        p = pmul(p, [1] * j, 10 ** 6)[:len(p) + j - 1]
    return p


_SER = {}


def Sseries(n, rs1, rs2, M):
    key = (n, rs1, rs2, M)
    if key not in _SER:
        den = [1]
        for _ in range(n):
            den = pmul(den, [1, -1], M)
        for kk in rs1 + rs2:
            den = pmul(den, Rpoly(kk), M)
        _SER[key] = pinv(den + [0] * (M + 1 - len(den)), M)
    return _SER[key]


def Nruns(s):
    return sum(k * (k - 1) // 2 for (_, k) in runs(s))


def runlens(s):
    return tuple(sorted(k for (x, k) in runs(s) if k > 1))


class Labels:
    def __init__(self, case):
        self.case = case
        cols = sorted(case.ncol)
        self.labels = [("b", c, i) for c in cols for i in range(case.ncol[c])] + [("r", 0), ("r", 1)]
        self.lid = {l: i for i, l in enumerate(self.labels)}
        self.L = len(self.labels)
        tok = [l[1] if l[0] == "b" else case.reds[l[1]] for l in self.labels]
        self.cd = np.array([[0 if i == j else case.d(tok[i], tok[j]) for j in range(self.L)] for i in range(self.L)],
                           dtype=np.int64)
        perms = []
        blocks = [[self.lid[("b", c, i)] for i in range(case.ncol[c])] for c in cols]
        for combo in itertools.product(*[itertools.permutations(b) for b in blocks]):
            w = list(range(self.L))
            for b, im in zip(blocks, combo):
                for x, y in zip(b, im):
                    w[x] = y
            perms.append(np.array(w))
        self.perms = perms
        self.C0 = int(np.triu(self.cd, 1).sum())


# ------------------------------------------------------------------------------------------------ Pairing (26_terms)
class Pairing:
    def __init__(self, case):
        self.case = case
        self.Lb = Labels(case)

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

    def series(self, A, B, emin, emax, chunk=200, dtype=np.int32):
        """arr[i, j, e - emin] = [q^e] G_{A_i B_j} for emin <= e <= emax; also the lowest exponent seen"""
        Lb = self.Lb
        L = Lb.L
        n = self.case.nblack
        pa = self._pos(A)
        Ua = np.sign(pa[:, None, :] - pa[:, :, None]).astype(np.float32)
        Fa = (Lb.cd[None].astype(np.float32) * Ua).reshape(len(A), L * L)
        Na = np.array([Nruns(s) for s in A], dtype=np.int64)
        if getattr(self, "_Bkey", None) != id(B):
            pb = self._pos(B)
            Ub = np.sign(pb[:, None, :] - pb[:, :, None]).astype(np.float32)
            self._Nb = np.array([Nruns(s) for s in B], dtype=np.int64)
            self._UbwT = [np.ascontiguousarray(Ub[:, w][:, :, w].reshape(len(B), L * L).T) for w in Lb.perms]
            self._Bkey = id(B)
        Nb = self._Nb
        UbwT = self._UbwT
        width = emax - emin + 1
        cnt = np.zeros((len(A), len(B), width), dtype=dtype)
        lowest = 10 ** 9
        for a0 in range(0, len(A), chunk):
            I = np.arange(a0, min(len(A), a0 + chunk))
            for GT in UbwT:
                dg = np.rint((2 * Lb.C0 - Fa[I] @ GT) / 4).astype(np.int64) + Na[I, None] + Nb[None, :]
                lowest = min(lowest, int(dg.min()))
                ii, jj = np.nonzero(dg <= emax)
                np.add.at(cnt, (I[ii], jj, dg[ii, jj] - emin), 1)
        # multiply by S(q^2) per run-pattern class (vectorised)
        out = np.zeros_like(cnt)
        pa_ = [runlens(s) for s in A]
        pb_ = [runlens(s) for s in B]
        ga, gb = defaultdict(list), defaultdict(list)
        for i, r in enumerate(pa_):
            ga[r].append(i)
        for j, r in enumerate(pb_):
            gb[r].append(j)
        M = width // 2 + 1
        for r1, ii in ga.items():
            for r2, jj in gb.items():
                S = Sseries(n, r1, r2, M)
                ix = np.ix_(ii, jj)
                src = cnt[ix]
                acc = np.zeros_like(src)
                for k, sk in enumerate(S):
                    if sk == 0 or 2 * k >= width:
                        continue
                    acc[:, :, 2 * k:] += sk * src[:, :, :width - 2 * k]
                out[ix] = acc
        return out, lowest


def parse(text):
    return tuple(-int(x[1:]) if x[0] == "W" else int(x) for x in text.replace("V", "").split())


def main():
    name = sys.argv[1]
    if "--pred" in sys.argv:
        import hashlib
        pf = sys.argv[sys.argv.index("--pred") + 1]
        data = open(pf, "rb").read()
        print("# PREDICTION FILE %s SHA-256 %s" % (pf, hashlib.sha256(data).hexdigest()))
        for line in data.decode().splitlines():
            print("   | " + line)
    emax = int(sys.argv[sys.argv.index("--emax") + 1]) if "--emax" in sys.argv else 2
    case = Case(name)
    tl = json.load(open(os.path.join(HERE, "26_data", "terms_%s.json" % name)))
    types = tl["types"]
    nT = len(types)
    whole = [bool(t["member"]) for t in types]
    combos = [[(parse(s), int(c)) for s, c in t["combination"]] for t in types]
    states = sorted(set(s for cb in combos for s, _ in cb))
    sidx = {s: i for i, s in enumerate(states)}
    log("%s: %d types (%d whole, %d complements), %d distinct states in the combinations, |G| = %d, emax %d" % (
        name, nT, sum(whole), nT - sum(whole), len(states), len(Labels(case).perms), emax))
    PR = Pairing(case)
    emin = -2       # window includes q^-2, q^-1 to detect negative powers
    width = emax - emin + 1
    # M (states x types), dense float64 (exact: small integers)
    M = np.zeros((len(states), nT), dtype=np.float32)
    for T, cb in enumerate(combos):
        for s, c in cb:
            M[sidx[s], T] += c
    Cq = np.zeros((width, nT, nT), dtype=np.float32)
    lowest = 10 ** 9
    CH = 1000
    for a0 in range(0, len(states), CH):
        A = states[a0:a0 + CH]
        G, low = PR.series(A, states, emin, emax)
        lowest = min(lowest, low)
        for e in range(width):
            # C'_e += M[A]^T G_e M
            Cq[e] += M[a0:a0 + CH].T @ (G[:, :, e].astype(np.float32) @ M)
        log("   states %d / %d (lowest state-pair exponent so far %d)" % (min(a0 + CH, len(states)), len(states),
                                                                          lowest))
    bad = Counter()
    nT_eye = None
    arrows, c2d = [], {}
    for e in range(width):
        Ce = np.rint(Cq[e]).astype(np.int32)
        assert np.abs(Cq[e] - Ce).max() < 1e-3
        Cq[e] = 0
        ex = emin + e
        if not (Ce == Ce.T).all():
            bad["not symmetric (q^%d)" % ex] += 1
        if ex < 0:
            if Ce.any():
                bad["negative power q^%d" % ex] += int(np.count_nonzero(Ce))
        elif ex == 0:
            dg = np.diagonal(Ce)
            off = int(np.count_nonzero(Ce)) - int(np.count_nonzero(dg))
            if off or not (dg == 1).all():
                bad["[q^0] != delta"] += 1
        elif ex == 1:
            if ((Ce != 0) & (Ce != 1)).any():
                bad["[q^1] not in {0, 1}"] += int(np.count_nonzero((Ce != 0) & (Ce != 1)))
            arrows = [(int(a_), int(b_)) for a_, b_ in zip(*np.nonzero(Ce == 1))]
        elif ex == 2:
            ii, jj = np.nonzero(Ce)
            for a_, b_ in zip(ii.tolist(), jj.tolist()):
                c2d["%d,%d" % (a_, b_)] = int(Ce[a_, b_])
        del Ce
    # (F4)
    nb = defaultdict(list)
    for (a, b) in arrows:
        nb[a].append(b)
    cov = tl["cover_type"]
    seen = {cov}
    dq = deque([cov])
    while dq:
        u = dq.popleft()
        for v in nb[u]:
            if v not in seen:
                seen.add(v)
                dq.append(v)
    out = dict(case=name, ntypes=nT, whole=whole, arrows=arrows, c2=c2d, checks=dict(bad), connected=(len(seen) == nT),
               lowest_state_pair_exponent=lowest)
    p = os.path.join(HERE, "39_data", "cartan_%s.json.gz" % name)
    with gzip.open(p, "wt") as f:
        json.dump(out, f)
    log("RESULT %s: %d types; arrows %d; sum [q^2]C' %d over %d pairs; checks failed %s; (F4) connected: %s (%d of %d "
        "reached from the cover); lowest state-pair exponent %d" % (
            name, nT, len(arrows), sum(c2d.values()), len(c2d), dict(bad), len(seen) == nT, len(seen), nT, lowest))
    # comparison with the stored arrow lists (26 / 34 / 36), read-only
    for src in ("26_data/arrows_%s.json.gz", "34_data/cartan_%s.json.gz", "36_data/cartan_%s.json.gz"):
        q = os.path.join(HERE, src % name)
        if os.path.exists(q):
            d = json.load(gzip.open(q, "rt"))
            other = sorted(tuple(x) for x in d["arrows"])
            log("   arrows = %s: %s" % (src % name, other == sorted(arrows)))
            if "c2" in d:
                log("   [q^2]C' = %s at every pair: %s" % (src % name, d["c2"] == c2d))
    log("wrote", p)


if __name__ == "__main__":
    main()
