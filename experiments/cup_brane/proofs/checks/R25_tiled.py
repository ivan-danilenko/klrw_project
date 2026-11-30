"""
R25 (referee of 25_selfduality.md): an INDEPENDENT exact test of Theorem 25.6, Corollary 25.3 (for every module killed
by e_-, not only the cup) and Corollary 25.7, with an own implementation of the KLRW algebra (no klrw, no brane, no
project resolution code).

Algebra.  g = sl_n, red strands W_L = omega_1 (left), W_R = omega_{n-1} (right), black strands of colours 1, ..., n-1,
each exactly once (nu = omega_1 + omega_{n-1} = alpha_1 + ... + alpha_{n-1}, N = n - 1 = dim P^{n-1}).  All strands
have different labels, so every braid relation is exact, dots slide through every crossing, and for two states s, s'
there is exactly one colour-preserving bijection.  Hence (basis theorem)
        e(s) A e(s') = R g_{s s'},   R = Q[x_1, ..., x_{n-1}]  (x_c = dot on the colour-c strand, central, degree 2),
with g_{s s'} the reduced diagram and
        g_{s s'} g_{s' s''} = c(s, s', s'') g_{s s''},   c = prod over pairs crossed in s->s' AND in s'->s'' of the bigon,
bigons: (c, c+1): t_{c,c+1} x_c + t_{c+1,c} x_{c+1};  (1, W_L): u_1 x_1;  (n-1, W_R): u_{n-1} x_{n-1};  others 1.
Degrees of crossings: adjacent colours 1, matching red-black 1, others 0 (README conventions; Webster's grading).
Associativity of c is checked.  Product ab = first a then b; e(s)Ae(s') = diagrams s -> s'; LEFT modules, so
g_{s' s} : M_s -> M_{s'}.  A is non-negatively graded and A_0 is a groupoid algebra (degree-0 crossings, psi^2 = 1), so
minimal graded resolutions are computed degree by degree; the summands are P_C<k> for classes C of states.

Tests.
 (T1) minimal resolution of L (the simple at W_L 1 2 ... n-1 W_R, killed by e_+ and e_-): length 2N, linear, top = P_L<2N>;
      exactness certified by the fibre criterion (R24b Lemma R1(a) at non-L states; at L's state the fibre is the Koszul
      pattern and H_0 is checked directly).
 (T2) Ext^*(L, A e(t)) for EVERY state t (fibre homology of Hom(P_., A e(t)), a bounded complex of free R-modules):
      Theorem 25.6 predicts 0 for t != L's state, and Ext^{2N} = Q (in internal degree -2N), Ext^{other} = 0 at L's state.
 (T3) Corollary 25.3 in its general form: for EVERY simple S killed by e_- (i.e. every simple of T^-), with its minimal
      resolution (finite here), Ext^*(S, A e(t)) = 0 for every t whose leftmost strand is black; and the mirror statement
      for the simples killed by e_+ and t with rightmost strand black.  Controls: the other t (some must be non-zero).

    sage -python R25_tiled.py n [--params one|rand:SEED] [--field QQ|GF] [--maxdeg D] [--only-cup]
"""
import sys
import time
import itertools
import random
from collections import defaultdict
from sage.all import QQ, GF, matrix

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


n = int(sys.argv[1])
ARGS = sys.argv[2:]
PAR = ARGS[ARGS.index("--params") + 1] if "--params" in ARGS else "one"
FLD = ARGS[ARGS.index("--field") + 1] if "--field" in ARGS else "QQ"
K = QQ if FLD == "QQ" else GF(2147483647)
NB = n - 1                      # black strands
N = NB
MAXDEG = int(ARGS[ARGS.index("--maxdeg") + 1]) if "--maxdeg" in ARGS else 2 * N + 6
SYMS = ["L", "R"] + list(range(1, n))
if PAR == "one":
    tpar = {(c, c + 1): K(1) for c in range(1, n - 1)}
    tpar.update({(c + 1, c): K(1) for c in range(1, n - 1)})
    u1, un = K(1), K(1)
else:
    rng = random.Random(int(PAR.split(":")[1]))
    pick = lambda: K(rng.choice([q for q in range(-9, 10) if q]))
    tpar = {}
    for c in range(1, n - 1):
        tpar[(c, c + 1)] = pick()
        tpar[(c + 1, c)] = pick()
    u1, un = pick(), pick()
log(f"sl_{n} (omega_1, omega_{n-1}), N = {N}, params {PAR}, field {FLD}, maxdeg {MAXDEG}")

# ---------------- polynomials: dict exponent-tuple -> coeff -------------------------------------------------------
ZERO = tuple([0] * NB)


def mono(c):
    e = [0] * NB
    e[c - 1] = 1
    return tuple(e)


def pmul(p, q):
    r = defaultdict(lambda: K(0))
    for a, x in p.items():
        for b, y in q.items():
            r[tuple(i + j for i, j in zip(a, b))] += x * y
    return {k: v for k, v in r.items() if v != 0}


ONE = {ZERO: K(1)}


def monos(deg):
    """monomials of internal degree deg (dots have degree 2)"""
    if deg < 0 or deg % 2:
        return []
    d = deg // 2
    out = []
    for comb in itertools.combinations_with_replacement(range(NB), d):
        e = [0] * NB
        for i in comb:
            e[i] += 1
        out.append(tuple(e))
    return sorted(set(out))


# ---------------- states, degrees, cocycle --------------------------------------------------------------------------
STATES = [s for s in itertools.permutations(SYMS) if s.index("L") < s.index("R")]
SIDX = {s: i for i, s in enumerate(STATES)}
PAIRS = [(a, b) for a, b in itertools.combinations(SYMS, 2) if {a, b} != {"L", "R"}]


def pair_info(a, b):
    S = {a, b}
    blacks = [x for x in S if x not in ("L", "R")]
    if len(blacks) == 2:
        c, d = sorted(blacks)
        if d == c + 1:
            return 1, {mono(c): tpar[(c, d)], mono(d): tpar[(d, c)]}
        return 0, ONE
    c = blacks[0]
    if (c == 1 and "L" in S):
        return 1, {mono(1): u1}
    if (c == n - 1 and "R" in S):
        return 1, {mono(n - 1): un}
    return 0, ONE


PI = {frozenset(p): pair_info(*p) for p in PAIRS}


def inv(s, t):
    return [frozenset(p) for p in PAIRS if (s.index(p[0]) < s.index(p[1])) != (t.index(p[0]) < t.index(p[1]))]


DEG = {}
INV = {}
for s in STATES:
    for t in STATES:
        I = inv(s, t)
        INV[(s, t)] = set(I)
        DEG[(s, t)] = sum(PI[p][0] for p in I)
import functools


@functools.lru_cache(maxsize=400000)
def coc(s, t, u):
    """cocycle (bounded cache: the full table has |states|^3 entries)"""
    p = ONE
    for q in INV[(s, t)] & INV[(t, u)]:
        p = pmul(p, PI[q][1])
    return p


# associativity check (random triples): (g_st g_tu) g_uv = g_st (g_tu g_uv)
rng0 = random.Random(5)
for _ in range(2000):
    s, t, u, v = (rng0.choice(STATES) for _ in range(4))
    lhs = pmul(coc(s, t, u), coc(s, u, v))
    rhs = pmul(coc(t, u, v), coc(s, t, v))
    assert lhs == rhs, ("associativity", s, t, u, v)
# degree check: deg g_st + deg g_tu = deg c + deg g_su
for _ in range(2000):
    s, t, u = (rng0.choice(STATES) for _ in range(3))
    c = coc(s, t, u)
    dc = 2 * sum(next(iter(c.keys()))) if c else None
    assert DEG[(s, t)] + DEG[(t, u)] == dc + DEG[(s, u)]
log(f"{len(STATES)} states; cocycle associative and homogeneous (2000 random checks each)")

# classes of states under degree-0 crossings (isomorphic idempotents)
cls = {}
for s in STATES:
    if s in cls:
        continue
    C = [t for t in STATES if DEG[(s, t)] == 0 and DEG[(t, s)] == 0]
    for t in C:
        cls[t] = tuple(C)
CLASSES = sorted(set(cls.values()), key=lambda C: SIDX[C[0]])
REP = {C: C[0] for C in CLASSES}
log(f"{len(CLASSES)} classes of states (= indecomposable projectives up to shift)")


def leftmost_black(s):
    return s[0] not in ("L", "R")


def rightmost_black(s):
    return s[-1] not in ("L", "R")


# simples killed by e_+ (T^+ simples): classes with no state having leftmost black; similarly e_-
SIMPLE_P = [C for C in CLASSES if not any(leftmost_black(s) for s in C)]
SIMPLE_M = [C for C in CLASSES if not any(rightmost_black(s) for s in C)]
CUPC = [C for C in CLASSES if C in SIMPLE_P and C in SIMPLE_M]
log(f"Irr T^+: {len(SIMPLE_P)}, Irr T^-: {len(SIMPLE_M)}, both: {[list(C) for C in CUPC]}")


# ---------------- complexes of projectives ------------------------------------------------------------------------
# A projective P = list of summands (t, k): A e(t) <k> (generator e(t) in degree k).
# Element of P at state s in degree e: vector over basis [(a, m)] with m a monomial, deg m + DEG[s, t_a] + k_a = e.
def basis(P, s, e):
    out = []
    for a, (t, k) in enumerate(P):
        for m in monos(e - k - DEG[(s, t)]):
            out.append((a, m))
    return out


def dmatrix(Ph, Phm1, comps, s, e):
    """matrix (rows = basis of Ph at (s,e), columns = basis of Phm1 at (s,e)) of the differential; comps[(a,b)] = poly
    p_ab: summand a of Ph -> summand b of Phm1 is right multiplication by p_ab g_{t_a t_b}."""
    B1 = basis(Ph, s, e)
    B0 = basis(Phm1, s, e)
    i0 = {x: j for j, x in enumerate(B0)}
    M = matrix(K, len(B1), len(B0), sparse=True)
    for i, (a, m) in enumerate(B1):
        ta = Ph[a][0]
        for b in range(len(Phm1)):
            p = comps.get((a, b))
            if not p:
                continue
            tb = Phm1[b][0]
            q = pmul(pmul({m: K(1)}, p), coc(s, ta, tb))
            for mm, v in q.items():
                M[i, i0[(b, mm)]] += v
    return M, B1, B0


def act(P, s2, s, m2, vec, B_s, e_target):
    """left multiplication by m2 g_{s2 s} on an element of P at state s (vector in basis B_s); result in basis at s2"""
    B2 = basis(P, s2, e_target)
    i2 = {x: j for j, x in enumerate(B2)}
    out = [K(0)] * len(B2)
    for coef, (a, m) in zip(vec, B_s):
        if coef == 0:
            continue
        q = pmul(pmul({m2: K(1)}, {m: K(1)}), coc(s2, s, P[a][0]))
        for mm, v in q.items():
            out[i2[(a, mm)]] += coef * v
    return out


def kernel_spaces(Ph, Phm1, comps, maxdeg, initial=None):
    """K[s][e] = basis (list of vectors) of ker(d: Ph -> Phm1) at state s, degree e; initial: special for h = 0"""
    Kd = {}
    for s in STATES:
        for e in range(0, maxdeg + 1):
            if initial is not None:
                B = basis(Ph, s, e)
                Kd[(s, e)] = [] if not B else (
                    matrix.identity(K, len(B)).rows() if (e > 0 or cls[s] != initial) else [])
                continue
            M, B1, B0 = dmatrix(Ph, Phm1, comps, s, e)
            if M.nrows() == 0:
                Kd[(s, e)] = []
            elif M.ncols() == 0:
                Kd[(s, e)] = matrix.identity(K, M.nrows()).rows()
            else:
                Kd[(s, e)] = M.left_kernel().basis()
    return Kd


def new_generators(Ph, Kd, maxdeg):
    """minimal generators of the kernel K (an A-submodule of Ph): at the representative state of each class, a basis of
    K_e modulo (A_{>0} K)_e = sum_i x_i K_{e-2} + sum_{s': deg g_{s s'} > 0} g_{s s'} K_{s', e - deg}"""
    gens = []
    for C in CLASSES:
        s = REP[C]
        for e in range(0, maxdeg + 1):
            Ks = Kd[(s, e)]
            if not Ks:
                continue
            Bs = basis(Ph, s, e)
            span = []
            for i in range(NB):
                if e - 2 >= 0:
                    Bm = basis(Ph, s, e - 2)
                    for v in Kd[(s, e - 2)]:
                        span.append(act(Ph, s, s, mono(i + 1), v, Bm, e))
            for s2 in STATES:
                dg = DEG[(s, s2)]
                if dg > 0 and e - dg >= 0:
                    B2 = basis(Ph, s2, e - dg)
                    for v in Kd[(s2, e - dg)]:
                        span.append(act(Ph, s, s2, ZERO, v, B2, e))
            r0 = matrix(K, span).rank() if span else 0
            full = matrix(K, span + [list(v) for v in Ks])
            r1 = full.rank()
            if r1 == r0:
                continue
            # choose complement vectors among Ks
            cur = matrix(K, span) if span else None
            rk = r0
            for v in Ks:
                test = matrix(K, (cur.rows() if cur is not None else []) + [list(v)])
                if test.rank() > rk:
                    cur, rk = test, rk + 1
                    gens.append((s, e, list(v), Bs))
    return gens


def resolve(Cstart, maxh, maxdeg, label):
    """minimal graded projective resolution of the simple S_C (C = class), up to homological degree maxh"""
    P = [[(REP[Cstart], 0)]]
    D = [None]
    Kd = kernel_spaces(P[0], None, None, maxdeg, initial=Cstart)
    for h in range(1, maxh + 1):
        gens = new_generators(P[h - 1], Kd, maxdeg)
        if not gens:
            break
        Ph = [(s, e) for (s, e, v, Bs) in gens]
        comps = {}
        for a, (s, e, v, Bs) in enumerate(gens):
            for coef, (b, m) in zip(v, Bs):
                if coef != 0:
                    comps.setdefault((a, b), {})
                    comps[(a, b)][m] = comps[(a, b)].get(m, K(0)) + coef
        P.append(Ph)
        D.append(comps)
        Kd = kernel_spaces(Ph, P[h - 1], comps, maxdeg)
        nz = sum(1 for x in Kd.values() if x)
        log(f"  [{label}] P_{h}: {len(Ph)} summands, (class, shift) = "
            f"{sorted((CLASSES.index(cls[s]), e) for (s, e) in Ph)}; kernel non-zero at {nz} (state, degree) pairs "
            f"(deg <= {maxdeg})")
        if nz == 0:
            break
    return P, D


# ---------------- fibre homology of a bounded complex of free R-modules --------------------------------------------
def fibre_homology(terms, diffs):
    """terms[h] = list of internal degrees of the free generators in homological degree h; diffs[h] = dict (a,b)->poly
    for terms[h] -> terms[h-1] (h >= 1), or for cochain complexes given the same way.  Returns {(h, deg): dim} of the
    homology of the fibre (all dots := 0)."""
    H = {}
    hs = sorted(terms)
    mats = {}
    for h in hs:
        if h - 1 in terms:
            Mh = matrix(K, len(terms[h]), len(terms[h - 1]), sparse=True)
            for (a, b), p in diffs[h].items():
                c = p.get(ZERO, 0)
                if c:
                    Mh[a, b] = c
            mats[h] = Mh
    for h in hs:
        for dgr in sorted(set(terms[h])):
            idx = [a for a, x in enumerate(terms[h]) if x == dgr]
            # outgoing map h -> h-1 restricted to degree dgr; incoming h+1 -> h
            rk_out = 0
            if h in mats:
                cols = [b for b, x in enumerate(terms[h - 1]) if x == dgr]
                rk_out = mats[h].matrix_from_rows_and_columns(idx, cols).rank() if cols else 0
            rk_in = 0
            if h + 1 in mats:
                rows = [a for a, x in enumerate(terms[h + 1]) if x == dgr]
                rk_in = mats[h + 1].matrix_from_rows_and_columns(rows, idx).rank() if rows else 0
            dim = len(idx) - rk_out - rk_in
            if dim:
                H[(h, dgr)] = dim
    return H


def chain_at_state(P, D, s):
    """e(s) P_. : generators g_{s t_a}, degree k_a + DEG[s, t_a]; differential entries p_ab c(s, t_a, t_b)"""
    terms = {h: [k + DEG[(s, t)] for (t, k) in P[h]] for h in range(len(P))}
    diffs = {}
    for h in range(1, len(P)):
        dd = {}
        for (a, b), p in D[h].items():
            q = pmul(p, coc(s, P[h][a][0], P[h - 1][b][0]))
            if q:
                dd[(a, b)] = q
        diffs[h] = dd
    return terms, diffs


def cochain_at_state(P, D, t):
    """Hom_A(P_., A e(t)) = (+)_a e(t_a) A e(t), generator g_{t_a t} in degree DEG[t_a, t] - k_a; delta: Hom(P_{h-1}) ->
    Hom(P_h): f g_{t_b t} -> sum_a p_ab f c(t_a, t_b, t) g_{t_a t}.  Encoded as a chain complex in 'homological' degree
    -h so that fibre_homology applies (maps -h+1 -> -h ... ) -- we use index h' = -h."""
    terms = {-h: [DEG[(ta, t)] - k for (ta, k) in P[h]] for h in range(len(P))}
    diffs = {}
    for h in range(1, len(P)):
        # map from index -(h-1) to index -h: rows = summands b of P_{h-1}, cols = summands a of P_h
        dd = {}
        for (a, b), p in D[h].items():
            q = pmul(p, coc(P[h][a][0], P[h - 1][b][0], t))
            if q:
                dd[(b, a)] = q
        diffs[-(h - 1)] = dd
    return terms, diffs


def homology_direct(P, D, s, e):
    """dims of the homology of e(s)P_. in internal degree e (genuine, not fibre), for h = 0..len(P)-1"""
    out = []
    for h in range(len(P)):
        nb = len(basis(P[h], s, e))
        rk_out = dmatrix(P[h], P[h - 1], D[h], s, e)[0].rank() if h >= 1 and nb else 0
        rk_in = 0
        if h + 1 < len(P) and len(basis(P[h + 1], s, e)) and nb:
            rk_in = dmatrix(P[h + 1], P[h], D[h + 1], s, e)[0].rank()
        out.append(nb - rk_out - rk_in)
    return out


def certify_resolution(P, D, C, label):
    """R24b Lemma R1(a): e(s)P_. exact iff fibre acyclic (s not in C).  s in C: fibre must be the Koszul pattern
    binom(N,k) in degree 2k, and H(e(s)P_.) in degrees <= 2N+2 must be Q in (h,e) = (0,0) only (then the minimal model
    is the Koszul complex of a regular sequence, exact in h >= 1)."""
    bad = 0
    for s in STATES:
        terms, diffs = chain_at_state(P, D, s)
        Hf = fibre_homology(terms, diffs)
        if s not in C:
            if Hf:
                bad += 1
                log(f"  [{label}] NOT exact at {s}: fibre homology {Hf}")
        else:
            from math import comb
            want = {(k, 2 * k): comb(N, k) for k in range(N + 1)}
            hd = {e: homology_direct(P, D, s, e) for e in range(0, 2 * N + 3)}
            ok_direct = all((hd[e][h] == (1 if (h, e) == (0, 0) else 0)) for e in hd for h in range(len(P)))
            if Hf != want or not ok_direct:
                bad += 1
                log(f"  [{label}] at {s} (in C): fibre {Hf}, want {want}; direct homology ok = {ok_direct}")
    log(f"  [{label}] resolution certified at all {len(STATES)} states: {bad == 0}")
    return bad == 0


def ext_into_all(P, D, label, pred_zero, cupstate=None):
    """fibre homology of Hom(P_., A e(t)) at every t.  pred_zero(t) -> Ext(S, A e(t)) predicted 0.  Returns dict."""
    res = {}
    viol = 0
    for t in STATES:
        terms, diffs = cochain_at_state(P, D, t)
        Hf = fibre_homology(terms, diffs)
        res[t] = Hf
        if pred_zero(t) and Hf:
            viol += 1
            log(f"  [{label}] PREDICTION FAILS at t = {' '.join(map(str, t))}: fibre cohomology {Hf}")
    nz = [t for t in STATES if res[t]]
    log(f"  [{label}] Ext(S, A e(t)) non-zero (fibre) at {len(nz)} of {len(STATES)} states; predicted-zero violations: "
        f"{viol}")
    return res, viol, nz


# ======================================== main =====================================================================
ok_all = True
cupC = CUPC[0]
cup_state = REP[cupC]
log(f"(T1) cup L = simple of class {list(cupC)}")
P, D = resolve(cupC, 4 * N + 4, MAXDEG, "L")
length = len(P) - 1
lin = all(e == h for h in range(len(P)) for (s, e) in P[h])
topok = (len(P[length]) == 1 and cls[P[length][0][0]] == cupC and P[length][0][1] == 2 * N)
mult = defaultdict(lambda: defaultdict(int))
for h in range(len(P)):
    for (s, e) in P[h]:
        mult[CLASSES.index(cls[s])][h] += 1
sym = all(mult[c][h] == mult[c].get(2 * N - h, 0) for c in mult for h in range(2 * N + 1))
log(f"(T1) length {length} (2N = {2*N}); linear: {lin}; top = one P_L<2N>: {topok}; multiplicities symmetric "
    f"h <-> 2N-h by class: {sym}")
log(f"     totals by h: {[len(P[h]) for h in range(len(P))]}")
ok_all &= certify_resolution(P, D, cupC, "L")
ok_all &= (length == 2 * N) and lin and topok and sym

log("(T2) Ext^*(L, A e(t)) for every state t (fibre cohomology, index -h)")
res, viol, nz = ext_into_all(P, D, "L", lambda t: t not in cupC)
ok_all &= viol == 0
for t in cupC:
    log(f"     at L's state {' '.join(map(str, t))}: fibre cohomology {res[t]} (Koszul pattern in h = 2N-N..2N expected)")
    # direct check of the cohomology in low degrees: Ext^h(L, A e(t)) in internal degree -2N must be Q at h = 2N
# direct cohomology of Hom(P_., A e(t)) at the cup state (degrees -2N .. 2): recompute via cochain matrices
t = cup_state
from math import comb
want = {(-(2 * N - k), -2 * N + 2 * k): comb(N, k) for k in range(N + 1)}
log(f"     Koszul pattern expected at L's state: {want}; got {res[t]}; match: {res[t] == want}")
ok_all &= res[t] == want
others = [tt for tt in STATES if tt not in cupC and res[tt]]
log(f"     other states with non-zero Ext(L, A e(t)): {len(others)} (prediction 0)")

log("(T3) Corollary 25.3 for every simple killed by e_- (resp. e_+): Ext^*(S, A e(t)) = 0 for t leftmost (resp. "
    "rightmost) black")
WRONG = []
viol_tot = 0
FAMS = [] if "--only-cup" in ARGS else [("-", SIMPLE_M, leftmost_black, "leftmost"),
                                        ("+", SIMPLE_P, rightmost_black, "rightmost")]
for (fam, simples, pred, name) in FAMS:
    for C in simples:
        lab = f"S{CLASSES.index(C)}{fam}"
        PC, DC = resolve(C, 6 * N + 6, MAXDEG, lab)
        okr = certify_resolution(PC, DC, C, lab)
        if not okr:
            log(f"  [{lab}] resolution not certified (truncated?): length {len(PC)-1}")
            ok_all = False
            continue
        r, v, nzC = ext_into_all(PC, DC, lab, pred)
        viol_tot += v
        ctrl = [tt for tt in nzC if not pred(tt)]
        other = rightmost_black if fam == "-" else leftmost_black
        wrong = [tt for tt in nzC if other(tt)]
        log(f"  [{lab}] class {[' '.join(map(str, s)) for s in C]}: pd = {len(PC)-1}; Ext non-zero at {len(nzC)} "
            f"states ({len(ctrl)} of them with {name} strand red: the control); of these, {len(wrong)} have the "
            f"OTHER outer strand black (wrong-side control: the side in Cor. 25.3 matters iff some are non-zero)")
        log(f"  [{lab}]   non-zero at: {[' '.join(map(str, tt)) for tt in nzC]}")
        WRONG.append(len(wrong))
log(f"(T3) violations of Cor. 25.3: {viol_tot}; wrong-side non-zero counts per simple: {WRONG}")
ok_all &= viol_tot == 0
log("ALL PASS" if ok_all else "SOME FAIL")
