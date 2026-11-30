"""
24 (round 3, after R24b) -- chamber types of the cup from the VERTEX-STATE supports of the types computed in 21 (round 8
data, 21_koszul_route.md section 13), with an EXHAUSTIVE treatment of all generic stabilities.

Input: the cup brane (22_data/brane_CASE.json.gz: the states of its vertices) and 21's per-type data
(`spans` = [vertex, shift, multiplicity]: P_T<m> is a summand of A e_{s(v)}, i.e. e_{s(v)} L_T != 0).
For a type T let S_T = the vertex states carrying T, closed under the invertible crossings (black-black of different,
non-adjacent colours; red-black of different colours), so S_T is a subset of supp(L_T).  A state is xi-unsteady iff a
non-empty prefix of its left black word has xi < 0 or a non-empty suffix of its right black word has xi > 0 (24 Lemma 24.12).
So T is "vertex-steady for xi" iff  xi . d > 0  for every d in D_T := {prefix weights} u {-(suffix weights)} of S_T.
V_xi := {T vertex-steady for xi}  contains  Irr T^xi  (fewer states are tested than supp(L_T)).

Computations (exact integer / rational arithmetic):
 (1) Irr T^+-candidates (no black strand left of W_L on S_T) and Irr T^- candidates; their numbers.
 (2) Union: T is vertex-steady for SOME generic xi  <=>  {xi : xi.d >= 1 for all d in D_T} is non-empty (exact LP,
     sage Polyhedron over QQ).
 (3) Every Weyl chamber C_w = {xi : xi.w(alpha_i) > 0}, w in W (all |W| of them, by BFS on simple reflections).  In the
     coordinates eta_i = xi.w(alpha_i) > 0 one has xi.d = c_w(d).eta with c_w(d) = the simple-root coordinates of w^{-1}d.
     Per (T, w):  (a) all c_w(d) >= 0 (d in D_T)  =>  T in V_xi for EVERY generic xi in C_w;
                  (b) the LP {eta >= 1, c_w(d).eta >= 1} is empty  =>  T in V_xi for NO xi in C_w (quick sufficient test
                      first: some c_w(d) <= 0 componentwise);
                  (c) otherwise V_xi is not constant on C_w (reported).
     If (c) never occurs, V_xi is constant on every Weyl chamber, and the following is exhaustive over all generic xi:
     |V_{C_w}| = |W/W_P| for all w?; number of distinct V_{C_w}; the cup in all of them; their union (= (2)?); the multiset
     of Ext polynomials of V_{C_w} = that of the Irr T^+ candidates (= the Schubert multiset, 21 s13.5 / R24) for all w?
 (4) Cross-check by random generic xi (numpy, integer): V_xi equals V_{C_w} of its chamber.

Why this is useful (24 s6.4, round 3): Irr T^xi is a subset of V_xi, and |Irr T^xi| >= |W/W_P| in characteristic 0
(24 Lemma 24.15).  So |V_xi| = |W/W_P| forces Irr T^xi = V_xi; the vertex-state data are characteristic-0 data
(21 s11.5 / R21c s B.4, s12.2, s13.6: exact Q-ranks of the trace forms at every vertex state).

PREDICTION (recorded 2026-11-30 03:20 in 24's RESUME NOTES, before the first run on A5_w3): A5_w3 (sl_6 omega_3):
every Weyl chamber keeps exactly 20 types, no case (c), 720 distinct sets, union 883 = C(sl_6, omega_3) of 24 s7.
Validation cases with known answers: A3_w2 33 (R24b, all 180 states), D4_w1 113 (R24b, all 5040 states);
A5_w2 (sl_6 omega_2): 473 = C(sl_6, omega_2) of 24 s7 (and 24_extraA.py's model count).

    sage -python 24_vertexchambers.py A3_w2 | D4_w1 | A5_w2 | A5_w3   [--samples N]
"""
import gzip
import json
import os
import random
import sys
import time
from collections import Counter, deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
from sage.all import QQ, Polyhedron  # noqa: E402

CASES = {  # brane, types file, |W/W_P|, |W|, C(g, omega) of 24 s7
    "A3_w2": ("22_data/brane_A3_w2.json.gz", "21_data/r8/A3_w2/types.jsonl", 6, 24, 33),
    "D4_w1": ("22_data/brane_D4_w1_stored.json.gz", "21_data/r8/D4_w1/types.jsonl", 8, 192, 113),
    "A5_w2": ("22_data/brane_A5_w2.json.gz", "21_data/r8/A5_w2/types.jsonl", 15, 720, 473),
    "A5_w3": ("22_data/brane_A5_w3.json.gz", "21_data/r8_types_A5_w3.json", 20, 720, 883),
}
T0 = time.time()


def log(*a):
    print("[%5.0fs] " % (time.time() - T0) + " ".join(str(x) for x in a), flush=True)


def edges(t, n):
    if t == "A":
        E = [(i, i + 1) for i in range(1, n)]
    else:
        E = [(i, i + 1) for i in range(1, n - 1)] + [(n - 2, n)]
    return set(frozenset(e) for e in E)


def cartan(t, n):
    E = edges(t, n)
    return [[2 if i == j else (-1 if frozenset((i, j)) in E else 0) for j in range(1, n + 1)] for i in range(1, n + 1)]


def tok(x):
    return x if x.startswith("W") else int(x[1:])


def closure(s, adj):
    """all states reachable from s by invertible crossings of neighbours (isomorphic idempotents)"""
    def free(a, b):
        ra, rb = isinstance(a, str), isinstance(b, str)
        if ra and rb:
            return False
        if ra or rb:
            r, c = (a, b) if ra else (b, a)
            return int(r[1:]) != c
        return a != b and frozenset((a, b)) not in adj
    seen, todo = {s}, [s]
    while todo:
        x = todo.pop()
        for i in range(len(x) - 1):
            if free(x[i], x[i + 1]):
                y = x[:i] + (x[i + 1], x[i]) + x[i + 2:]
                if y not in seen:
                    seen.add(y)
                    todo.append(y)
    return seen


def dirs_of(s, n):
    """D(s): prefix weights of the left black word, negated suffix weights of the right black word"""
    reds = [i for i, x in enumerate(s) if isinstance(x, str)]
    L, R = s[:reds[0]], s[reds[-1] + 1:]
    out = []
    v = [0] * n
    for c in L:
        v[c - 1] += 1
        out.append(tuple(v))
    v = [0] * n
    for c in reversed(R):
        v[c - 1] += 1
        out.append(tuple(-x for x in v))
    return out


def ext_key(surv):
    h0 = min(x[0] for x in surv)
    return (h0, tuple(sorted((h - h0, m) for (h, a, m) in surv)))


def lp_nonempty(rows):
    """exists eta with r.eta >= 1 for all r in rows (exact)"""
    return not Polyhedron(ieqs=[[-1] + list(r) for r in rows], base_ring=QQ).is_empty()


def main():
    case = sys.argv[1]
    nsamp = int(sys.argv[sys.argv.index("--samples") + 1]) if "--samples" in sys.argv else 2000
    bfile, tfile, WP, WORD, Cpred = CASES[case]
    raw = json.load(gzip.open(os.path.join(HERE, bfile), "rt"))
    t, n = raw["case"][0], int(raw["case"][1])
    adj = edges(t, n)
    A = cartan(t, n)
    st = [tuple(tok(x) for x in p["state"]) for p in raw["projectives"]]
    del raw
    tp = os.path.join(HERE, tfile)
    rows = json.load(open(tp))["rows"] if tp.endswith(".json") else [json.loads(l) for l in open(tp)]
    log("%s (%s_%d): %d vertices, %d distinct vertex states, %d types" % (case, t, n, len(st), len(set(st)), len(rows)))
    clo = {}
    for s in set(st):
        clo[s] = closure(s, adj)
    D, supp = {}, {}
    alld = set()
    for r in rows:
        S = set()
        for (v, m, rk) in r["spans"]:
            S |= clo[st[v]]
        supp[r["tid"]] = S
        ds = set()
        for s in S:
            ds.update(dirs_of(s, n))
        D[r["tid"]] = sorted(ds)
        alld.update(ds)
    tids = [r["tid"] for r in rows]
    ext = {r["tid"]: ext_key(r["surviving"]) for r in rows}
    log("support states per type (vertex states closed under invertible crossings): min %d, max %d, total distinct %d; "
        "distinct steadiness vectors %d" % (min(len(x) for x in supp.values()), max(len(x) for x in supp.values()),
                                           len(set().union(*supp.values())), len(alld)))
    # (1) T^+ / T^- candidates
    plus = [T for T in tids if all(isinstance(s[0], str) for s in supp[T])]
    minus = [T for T in tids if all(isinstance(s[-1], str) for s in supp[T])]
    cup = [T for T in plus if T in minus]
    log("(1) types with no black strand left of W_L on S_T: %d; right of W_R: %d; both: %s  (|W/W_P| = %d)" % (
        len(plus), len(minus), cup, WP))
    schub = Counter(ext[T] for T in plus)
    log("    Ext multiset of the T^- candidates = that of the T^+ candidates: %s" % (Counter(ext[T] for T in minus) == schub))
    # (2) union by exact LP
    union = [T for T in tids if lp_nonempty(D[T])]
    log("(2) types vertex-steady for some generic xi (exact LP): %d of %d; extra: %d   [C(g, omega) of 24 s7: %d]" % (
        len(union), len(tids), len(tids) - len(union), Cpred))
    # (3) Weyl chambers
    def refl(j, d):
        d = list(d)
        d[j] = d[j] - sum(d[i] * A[i][j] for i in range(n))
        return tuple(d)
    I = np.eye(n, dtype=np.int64)
    # BFS over W: matrices M_w (columns = w(alpha_i)) and their inverses
    key = lambda M: tuple(M.flatten())
    start = (I.copy(), I.copy())
    seen = {key(I): start}
    q = deque([start])
    while q:
        M, Mi = q.popleft()
        for j in range(n):
            S = np.array([refl(j, tuple(I[:, i])) for i in range(n)], dtype=np.int64).T   # matrix of s_j
            M2, Mi2 = S @ M, Mi @ S          # (s_j w), (s_j w)^{-1} = w^{-1} s_j
            k = key(M2)
            if k not in seen:
                seen[k] = (M2, Mi2)
                q.append((M2, Mi2))
    Ws = list(seen.values())
    assert len(Ws) == WORD, (len(Ws), WORD)
    for M, Mi in Ws[:50]:
        assert (M @ Mi == I).all()
    log("(3) |W| = %d chamber representatives by BFS" % len(Ws))
    dl = sorted(alld)
    Dm = np.array(dl, dtype=np.int64)                     # rows = vectors d
    idx = {d: i for i, d in enumerate(dl)}
    Tidx = {T: np.array([idx[d] for d in D[T]], dtype=np.int64) for T in tids}
    quot, bad_c, nlp = {}, [], 0
    for w, (M, Mi) in enumerate(Ws):
        C = Dm @ Mi.T                                   # row k = simple-root coordinates of w^{-1} d_k
        pos = (C >= 0).all(axis=1)
        neg = (C <= 0).all(axis=1)
        keep = []
        for T in tids:
            ii = Tidx[T]
            if pos[ii].all():
                keep.append(T)
            elif neg[ii].any():
                continue
            else:
                nlp += 1
                rowsT = [tuple(int(x) for x in C[k]) for k in ii] + [tuple(int(i == j) for j in range(n)) for i in range(n)]
                if lp_nonempty(rowsT):
                    bad_c.append((w, T))
        quot[w] = frozenset(keep)
    sizes = Counter(len(v) for v in quot.values())
    distinct = set(quot.values())
    U3 = set().union(*distinct)
    log("    LPs needed for mixed (type, chamber) pairs: %d; case (c) (V not constant on a Weyl chamber): %d %s" % (
        nlp, len(bad_c), bad_c[:5]))
    log("    |V_{C_w}| over the %d chambers: %s; equal to |W/W_P| = %d in every chamber: %s" % (
        len(Ws), dict(sizes), WP, set(sizes) == {WP}))
    log("    distinct V_{C_w}: %d (|W| = %d); cup %s in all: %s" % (len(distinct), WORD, cup,
                                                                  all(set(cup) <= q_ for q_ in distinct)))
    log("    union over chambers: %d; = LP union (2): %s" % (len(U3), U3 == set(union)))
    sch_ok = sum(Counter(ext[T] for T in q_) == schub for q_ in distinct)
    log("    chambers whose Ext multiset = the T^+ (Schubert) multiset: %d of %d distinct sets" % (sch_ok, len(distinct)))
    # (3') settled chambers: no case-(c) type and exactly |W/W_P| case-(a) types.  There V_xi = V_{C_w} for EVERY generic
    # xi in C_w, |V_xi| = |W/W_P|, so (with Irr T^xi in V_xi and |Irr T^xi| >= |W/W_P| in char 0) Irr T^xi = V_{C_w}.
    cw_c = Counter(w for (w, T) in bad_c)
    settled = [w for w in quot if cw_c[w] == 0 and len(quot[w]) == WP]
    Uset = set().union(*[quot[w] for w in settled]) if settled else set()
    log("(3') settled chambers (no case (c), |V| = %d): %d of %d; Ext multiset = Schubert in all settled: %s; union of "
        "their V (a LOWER bound for the chamber types): %d; chambers with case (c): %d (number of (c)-types per such "
        "chamber: %s)" % (WP, len(settled), len(Ws), all(Counter(ext[T] for T in quot[w]) == schub for w in settled),
                          len(Uset), len(cw_c), dict(Counter(cw_c.values()))))
    log("    upper bound for |V_xi| on the unsettled chambers (|(a)| + |(c)|): %s" % dict(Counter(
        len(quot[w]) + cw_c[w] for w in quot if w not in settled)))
    # w0 pairing sanity: the identity chamber should give the T^- set (xi in C_+ gives T^-), its opposite T^+
    w_id = [w for w, (M, Mi) in enumerate(Ws) if (M == I).all()][0]
    log("    chamber C_+ (xi_i > 0) keeps the T^- candidates: %s" % (quot[w_id] == frozenset(minus)))
    negI = [w for w, (M, Mi) in enumerate(Ws) if all(((M[:, i] <= 0).all()) for i in range(n))]
    log("    chamber -C_+ keeps the T^+ candidates: %s" % (len(negI) == 1 and quot[negI[0]] == frozenset(plus)))
    # (4) random cross-check
    rng = random.Random(24)
    Dt = Dm.T
    tlist = tids
    mism, gen = 0, 0
    allroots_ok = 0
    while gen < nsamp:
        xi = np.array([rng.randint(-10 ** 6, 10 ** 6) for _ in range(n)], dtype=np.int64)
        val = Dm @ xi
        if (val == 0).any():
            continue
        # its Weyl chamber: the w with w^{-1}-coordinates of xi... find w with xi . w(alpha_i) > 0 for all i
        cw = None
        for w, (M, Mi) in enumerate(Ws):
            if ((xi @ M) > 0).all():
                cw = w
                break
        if cw is None:
            continue
        gen += 1
        posv = val > 0
        V = frozenset(T for T in tlist if posv[Tidx[T]].all())
        if V != quot[cw]:
            mism += 1
    log("(4) %d random generic xi: V_xi = V of its Weyl chamber in all but %d" % (gen, mism))
    log("SUMMARY %s: types %d; T+/T- candidates %d/%d; union (some xi) %d [24 s7: %d]; all chambers |V| = %d: %s; "
        "constant on Weyl chambers: %s; distinct %d; random mismatches %d" % (
            case, len(tids), len(plus), len(minus), len(union), Cpred, WP, set(sizes) == {WP}, not bad_c,
            len(distinct), mism))


if __name__ == "__main__":
    main()
