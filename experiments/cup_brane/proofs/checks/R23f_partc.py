"""
R23f -- independent checks of 23 section 21 (Part C: "117 sl_6 omega_3 types have no whole state").

    python3 R23f_partc.py

Own code (numpy), no import of 26_* or 23_*:
  (1) the whole-state criterion of 26 (Def. 26.1 / Lemma 26.4: g_s = prod over runs of the divided power of NH_k, runs of
      ANY length; s whole iff deg psi_w + 2 N_s > 0 for every colour-preserving self-bijection w outside the run group),
      evaluated on ALL 831600 states of the sl_6 omega_3 block;
  (2) commutation normal forms (Anisimov-Knuth lexicographic) and isomorphism classes of whole states by 26's Prop. 26.3
      (Ag_s = Ag_t iff min_w (deg psi_w + N_s + N_t) <= 0), bucketed by the invariants f(s, r) = min_w(...) for reference
      states r; the number of classes is compared with 1003 (so 1120 - classes types without a whole state);
  (3) against front 21's brane data (no use of 26 / 23 data): at every brane vertex state, the decomposition of Ae_s into
      types (21_data/r8_types_A5_w3.json 'spans'); a vertex state is whole of type T iff Ae_s = P_T^{F_s(1)}; compare with
      (1) and check that no type of 23's / 26's list of 117 (23_data/map26_A5_w3.json) has a whole vertex state; and that
      26's whole member of each class (map26 'members') is whole by (1) and, where its class contains a vertex state,
      has the type assigned by map26.
"""
import os
import json
import gzip
import itertools
from collections import Counter, defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RED = 9          # letter code of W3
BLACK = [1, 2, 3, 4, 5]


def dlet(x, y):
    if x == RED and y == RED:
        return 0
    if x == RED or y == RED:
        c = y if x == RED else x
        return 1 if c == 3 else 0
    if x == y:
        return -2
    return 1 if abs(x - y) == 1 else 0


def commutes(x, y):
    if x == y:
        return x == RED
    if x == RED or y == RED:
        c = y if x == RED else x
        return c != 3
    return abs(x - y) >= 2


def lexnf(word):
    rem = list(word)
    out = []
    while rem:
        best = None
        for i, x in enumerate(rem):
            if all(commutes(x, y) for y in rem[:i]):
                if best is None or x < rem[best]:
                    best = i
        out.append(rem.pop(best))
    return tuple(out)


def parse(s):
    return tuple(RED if t.startswith("W") else int(t) for t in s.split())


def gen_states():
    """all arrangements of the multiset {1, 2^2, 3^3, 4^2, 5, W^2} (831600)"""
    counts = {1: 1, 2: 2, 3: 3, 4: 2, 5: 1, RED: 2}
    out = []
    cur = []

    def rec():
        if len(cur) == 11:
            out.append(tuple(cur))
            return
        for x in counts:
            if counts[x]:
                counts[x] -= 1
                cur.append(x)
                rec()
                cur.pop()
                counts[x] += 1
    rec()
    return np.array(out, dtype=np.int8)


PAIRS = [(i, j) for i in range(11) for j in range(i + 1, 11)]
DT = np.zeros((10, 10), dtype=np.int8)
for x in range(10):
    for y in range(10):
        DT[x, y] = dlet(x, y) if (x in BLACK + [RED] and y in BLACK + [RED]) else 0
COMBOS = [(a, b, c) for a in itertools.permutations(range(2)) for b in itertools.permutations(range(3))
          for c in itertools.permutations(range(2))]


def occ(L, col, n):
    """positions of the occurrences of colour col (n of them), per state, in increasing order"""
    m = (L == col)
    idx = np.argsort(~m, axis=1, kind="stable")[:, :n]
    return idx


def runsN(L):
    blk = (L != RED)
    e1 = (L[:, :-1] == L[:, 1:]) & blk[:, :-1]
    e2 = e1[:, :-1] & e1[:, 1:]
    return e1.sum(1).astype(np.int16) + e2.sum(1).astype(np.int16)


def targets(Ls, Lt, combo):
    """bijection s -> t: k-th occurrence of colour c in s -> pi_c(k)-th occurrence in t; returns target positions"""
    n = Ls.shape[0]
    tgt = np.tile(np.arange(11, dtype=np.int8), (n, 1))
    for col, cnt, pi in ((2, 2, combo[0]), (3, 3, combo[1]), (4, 2, combo[2]), (1, 1, (0,)), (5, 1, (0,)), (RED, 2, (0, 1))):
        os_ = occ(Ls, col, cnt)
        ot = occ(Lt, col, cnt)
        for k in range(cnt):
            tgt[np.arange(n), os_[:, k]] = ot[:, pi[k]]
    return tgt


def degree(Ls, tgt):
    deg = np.zeros(Ls.shape[0], dtype=np.int16)
    for (i, j) in PAIRS:
        inv = tgt[:, i] > tgt[:, j]
        deg += inv * DT[Ls[:, i], Ls[:, j]]
    return deg


def in_run_group(Ls, tgt):
    """w in S_s: every strand stays inside its run (positions between i and w(i) carry the same black letter)"""
    ok = np.ones(Ls.shape[0], dtype=bool)
    ar = np.arange(Ls.shape[0])
    for i in range(11):
        t = tgt[:, i].astype(np.int64)
        same = (t == i)
        lo = np.minimum(t, i)
        hi = np.maximum(t, i)
        good = same.copy()
        # contiguous equal letters between lo and hi (runs have length <= 3, so |t - i| <= 2)
        d1 = (hi - lo == 1) & (Ls[ar, lo] == Ls[ar, np.minimum(lo + 1, 10)])
        d2 = (hi - lo == 2) & (Ls[ar, lo] == Ls[ar, np.minimum(lo + 1, 10)]) & (Ls[ar, lo] == Ls[ar, np.minimum(lo + 2, 10)])
        good |= d1 | d2
        ok &= good
    return ok


def whole_mask(L):
    N = runsN(L)
    whole = np.ones(L.shape[0], dtype=bool)
    for combo in COMBOS:
        tgt = targets(L, L, combo)
        deg = degree(L, tgt)
        inS = in_run_group(L, tgt)
        whole &= inS | (deg + 2 * N > 0)
    return whole


def minval(Ls, Lt):
    Ns, Nt = runsN(Ls), runsN(Lt)
    best = None
    for combo in COMBOS:
        tgt = targets(Ls, Lt, combo)
        v = degree(Ls, tgt) + Ns + Nt
        best = v if best is None else np.minimum(best, v)
    return best


def Fs1(word):
    """product of run factorials"""
    out = 1
    i = 0
    while i < len(word):
        j = i
        while j + 1 < len(word) and word[j + 1] == word[i] and word[i] != RED:
            j += 1
        k = j - i + 1
        out *= [1, 1, 2, 6][k]
        i = j + 1
    return out


def main():
    L = gen_states()
    print("states of the block: %d" % L.shape[0])
    wm = whole_mask(L)
    W = L[wm]
    print("(1) whole states (own criterion, runs of any length): %d" % W.shape[0])
    nfs = sorted(set(lexnf(tuple(int(x) for x in w)) for w in W))
    print("(2) commutation normal forms of whole states: %d" % len(nfs))
    A = np.array(nfs, dtype=np.int8)
    rng = np.random.default_rng(3)
    refs = A[rng.choice(len(A), 40, replace=False)]
    inv = np.zeros((len(A), len(refs)), dtype=np.int16)
    for r_, R in enumerate(refs):
        inv[:, r_] = minval(A, np.tile(R, (len(A), 1)))
    buckets = defaultdict(list)
    for i in range(len(A)):
        buckets[tuple(inv[i])].append(i)
    # union-find inside buckets by Prop. 26.3
    par = list(range(len(A)))

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    ntest = 0
    for b in buckets.values():
        if len(b) < 2:
            continue
        pairs = [(i, j) for i, j in itertools.combinations(b, 2)]
        I = np.array([p[0] for p in pairs])
        J = np.array([p[1] for p in pairs])
        mv = minval(A[I], A[J])
        ntest += len(pairs)
        for (i, j), v in zip(pairs, mv):
            if v <= 0:
                par[f(i)] = f(j)
    classes = len(set(f(i) for i in range(len(A))))
    print("    buckets %d (40 reference states), pairs tested %d; isomorphism classes of whole states: %d "
          "(23 / 26 claim 1003; Webster's count of simples 1120)" % (len(buckets), ntest, classes))
    # (3) front 21's brane vertex states
    r8 = json.load(open(os.path.join(HERE, "21_data", "r8_types_A5_w3.json")))
    raw = json.load(gzip.open(os.path.join(HERE, "22_data", "brane_A5_w3.json.gz"), "rt"))
    vst = []
    for pr in raw["projectives"]:
        w = tuple(RED if str(x).startswith("W") else int(str(x).lstrip("V")) for x in pr["state"])
        vst.append(w)
    dec = defaultdict(Counter)
    for r in r8["rows"]:
        for v, m, rk in r["spans"]:
            dec[v][r["tid"]] += rk
    M = json.load(open(os.path.join(HERE, "23_data", "map26_A5_w3.json")))
    nowhole = set(M["U_to_tid"][u] for u in M["U_to_tid"] if M["members"][int(u)] is None)
    print("    map26: %d types without a whole state" % len(nowhole))
    VL = np.array(vst, dtype=np.int8)
    vw = whole_mask(VL)
    agree = Counter()
    whole_types = set()
    nf2type = {}
    for v, w in enumerate(vst):
        d = dec[v]
        single = (len(d) == 1 and sum(d.values()) == Fs1(w))
        agree[(bool(vw[v]), single)] += 1
        if single:
            t = next(iter(d))
            whole_types.add(t)
            nf = lexnf(w)
            if nf in nf2type and nf2type[nf] != t:
                print("    !! normal form with two types", nf)
            nf2type[nf] = t
    print("(3) brane vertices %d: (own whole criterion, 21's decomposition = one type with multiplicity F_s(1)): %s" % (
        len(vst), dict(agree)))
    print("    types with a whole vertex state: %d; of them in map26's list of 117: %d" % (
        len(whole_types), len(whole_types & nowhole)))
    mem_ok = Counter()
    for u, tid in M["U_to_tid"].items():
        s = M["members"][int(u)]
        if s is None:
            continue
        w = parse(s)
        ok_whole = bool(whole_mask(np.array([w], dtype=np.int8))[0])
        nf = lexnf(w)
        if nf in nf2type:
            mem_ok[(ok_whole, "vertex class", nf2type[nf] == tid)] += 1
        else:
            mem_ok[(ok_whole, "no vertex in class")] += 1
    print("    26's whole members (whole by my criterion, does a brane vertex share the commutation class, same type as "
          "map26): %s" % dict(mem_ok))


if __name__ == "__main__":
    main()
