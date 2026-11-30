"""
R24b (referee of 24, round 2) -- an independent test of the self-duality (SD) of the cup's resolution (24 Lemma 24.21,
Conjecture 24.22), by a FIBRE criterion instead of Singular.

    sage -python R24b_sdfiber.py A3_w2 [--states all|N] [--seed S] [--neg]
    sage -python R24b_sdfiber.py D4_w1 --states 20 --seed 1

Input (data only, no code of 24 reused): 23_data/closed_A3_w2.json (sl_4 w2; the explicit minimal resolution of 23 s16.1) or
23_data/kosz_D4_w1.json (D_4 w1; the explicit complex of 23 s18), at parameters 1 over QQ.

Method.  P_h = sum T g_a (left modules), component a -> b (h(b) = h(a)-1) = right multiplication by x_ab in g_a T g_b.
  (SD) concerns Q := Hom_T(P_., T), a complex of RIGHT modules; via the flip anti-involution * (implemented here from its
  definition: reverse the braid word, dots carried to the other end; tested below on random products, independently of the
  data) it is the complex of left modules Q_{H-h(a)} = T *(g_a), components = right multiplication by *(x_ab).
  At a state s, e_s Q is a bounded complex of f.g. graded free modules over S_s = QQ[dots at the left end, state s] (klrw normal
  form: dots at the left; e_s T e_t is S_s-free on the basis braids s -> t).  Let F_s := e_s Q (x)_{S_s} QQ (all left dots := 0):
  a complex of finite-dimensional spaces, basis = dot-free basis braids, components computed in klrw and reduced by dropping
  every term that carries a dot.
  Criterion (proved in R24b s2.3): (a) H(F_s) = 0  <=>  e_s Q exact (bounded free complex over a graded polynomial ring);
  (b) if H_j(F_s) = 0 for j > n := rank S_s, then H_q(e_s Q) = 0 for q >= 1 (Kunneth spectral sequence
  Tor_p(H_q(e_sQ), QQ) => H_{p+q}(F_s), corner term (n, q_max), using that H(Q) is finite-dimensional: it is killed by the
  positive part of the central symmetric dots, which acts on Ext(L, -) through L).  (c) If moreover H(F_s) has graded dims
  binom(n, k) in degree (d0 + 2k), then H_0(e_s Q) = QQ (one generator, n linear relations).
  The same is run on the ORIGINAL complex (fibres of e_s T g_a, right multiplication by x_ab) as a control of the machinery.
Negative controls: --neg doubles one component (d^2 must fail somewhere); always: H without the top map.
"""
import os
import sys
import json
import time
import random
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from alg import Alg  # noqa: E402
from sage.all import QQ, matrix, binomial  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


CASES = {
    "A3_w2": (["A", 3], "W2 2 1 3 2 W2", "23_data/closed_A3_w2.json", {2: [2]}),
    "D4_w1": (["D", 4], "W1 1 1 2 2 3 4 W1", "23_data/kosz_D4_w1.json", {1: [1]}),
    "A4_w2": (["A", 4], "W2 1 2 2 3 3 4 W3", "23_data/kosz_A4_w2.json", {2: [2], 3: [3]}),
}
case = sys.argv[1]
CT, SEQ, FILE, REDLAB = CASES[case]
ARGS = sys.argv[2:]
NEG = "--neg" in ARGS


def opt(name, default):
    return ARGS[ARGS.index(name) + 1] if name in ARGS else default


A = Alg(CT, SEQ, base=QQ)
K, D = A.K, A.D
GN = [str(g) for g in D.gens()]
GEN = dict(zip(GN, D.gens()))
DOTI = [i for i, n in enumerate(GN) if n.startswith("x_")]
NDOTS = len(DOTI)

# ---------------------------------------------------------------- Cartan data for my own degree function
from sage.combinat.root_system.cartan_type import CartanType  # noqa: E402
CM = CartanType(CT).cartan_matrix()
IDX = {i: k for k, i in enumerate(CartanType(CT).index_set())}


def tok(v):
    s = str(v)
    return ("W", int(s[1:])) if s[0] == "W" else ("B", int(s[1:] if s[0] == "V" else s))


def cross_deg(a, b):
    (ka, ca), (kb, cb) = a, b
    if ka == "W" and kb == "W":
        raise ValueError("red-red crossing")
    if ka == "W" or kb == "W":
        red, blk = (ca, cb) if ka == "W" else (cb, ca)
        return 1 if red == blk else 0      # minuscule fundamental red labels: <omega_k, alpha_c^vee> = delta
    return -int(CM[IDX[ca], IDX[cb]])


def braid_deg(b):
    st = [tok(v) for v in b.left_state()]
    d = 0
    for i in b.word():
        d += cross_deg(st[i - 1], st[i])
        st[i - 1], st[i] = st[i], st[i - 1]
    assert tuple(st) == tuple(tok(v) for v in b.right_state())
    return d


def seq(st):
    return " ".join(str(v) for v in st).replace("V", "")


# ---------------------------------------------------------------- elements (parameters := 1)
def elem(terms):
    z = None
    for t in terms:
        b = K.KLRWBraid._element_constructor_(A.state(t["right_state"].replace("V", "")), tuple(t["word"]))
        p = QQ(t["coeff"]) * D.one()
        for n, e in t["dots"].items():
            p *= GEN[n] ** int(e)
        y = K.term(b, p)
        z = y if z is None else z + y
    return z


def at1(poly):
    """poly in params and dots -> {dot exponent tuple: coeff} with params := 1"""
    out = defaultdict(lambda: QQ(0))
    for ex, c in poly.dict().items():
        out[tuple(ex[i] for i in DOTI)] += QQ(c)
    return {k: v for k, v in out.items() if v}


def star(z):
    """flip anti-involution: x^m . b (b: s -> t, word w)  |->  b^rev (t -> s) . x^m (dots at s, now the right end)"""
    out = None
    for b, poly in z:
        s, t, w = b.left_state(), b.right_state(), tuple(b.word())
        rb = A.word(seq(t), tuple(reversed(w))) if w else A.e(seq(t))
        y = rb * K.term(K.KLRWBraid._element_constructor_(s, ()), poly)
        out = y if out is None else out + y
    return out


def iszero(z):
    if z is None:
        return True
    for b, poly in z:
        if at1(poly):
            return False
    return True


def sub(x, y):
    return y * (-1) if x is None else (x if y is None else x - y)


def term_degs(z):
    ds = set()
    for b, poly in z:
        for ex, c in poly.dict().items():
            if c:
                ds.add(braid_deg(b) + 2 * sum(ex[i] for i in DOTI))
    return ds


# ---------------------------------------------------------------- 1. test * on random products (independent of the data)
def random_elem(rng, nst):
    sts = ALLSTATES
    s = rng.choice(sts)
    t = rng.choice(sts)
    bs = list(K.KLRWBraid.braids_by_states(A.state(s), A.state(t)))
    b = rng.choice(bs)
    p = D.one()
    for i in DOTI:
        if rng.random() < 0.3:
            p *= D.gens()[i]
    return K.term(b, p), t


def star_test(rng, n=300):
    bad_inv = bad_anti = 0
    for _ in range(n):
        x, t = random_elem(rng, None)
        if not iszero(sub(star(star(x)), x)):
            bad_inv += 1
        s2 = rng.choice(ALLSTATES)
        bs = list(K.KLRWBraid.braids_by_states(A.state(t), A.state(s2)))
        y = K.term(rng.choice(bs), GEN[GN[rng.choice(DOTI)]] if rng.random() < 0.5 else D.one())
        if not iszero(sub(star(x * y), star(y) * star(x))):
            bad_anti += 1
    log("* test on %d random pairs of basis elements (with dots): ** = id fails %d, *(xy) = *(y)*(x) fails %d" % (
        n, bad_inv, bad_anti))
    return bad_inv == 0 and bad_anti == 0


# ---------------------------------------------------------------- load the complex
d = json.load(open(os.path.join(HERE, FILE)))
SUM = {s["id"]: s for s in d["summands"]}
H = max(s["h"] for s in SUM.values())
G = {a: elem(SUM[a]["idempotent"]) for a in SUM}
SST = {a: SUM[a]["state"].replace("V", "") for a in SUM}
X = defaultdict(dict)
for c in d["differential"]:
    X[c["src"]][c["tgt"]] = elem(c["element"])
if NEG:
    a0 = sorted(X)[3]
    b0 = sorted(X[a0])[0]
    X[a0][b0] = X[a0][b0] * 2
    log("NEGATIVE CONTROL: component %d -> %d doubled" % (a0, b0))
toks = SEQ.split()
import itertools  # noqa: E402
ALLSTATES = sorted(set(" ".join(p) for p in itertools.permutations(toks)
                       if [q for q in p if q.startswith("W")] == [q for q in toks if q.startswith("W")]))
log("%s: %d summands, %d components, H = %d, %d states" % (case, len(SUM), sum(len(v) for v in X.values()), H,
                                                         len(ALLSTATES)))

rng = random.Random(int(opt("--seed", "7")))
ok_star = star_test(rng, int(opt("--startest", "300")))

# degrees of components and shifts
degX = {}
for a in X:
    for b, x in X[a].items():
        ds = term_degs(x)
        assert len(ds) == 1, ("inhomogeneous component", a, b, ds)
        degX[(a, b)] = ds.pop()
for a in G:
    ds = term_degs(G[a])
    assert ds == {0}, ("idempotent not of degree 0", a, ds)
log("all components homogeneous; component degrees: %s" % dict(Counter(degX.values())))
# shifts sigma_a of P_a = T g_a <sigma_a> so that right mult by x_ab is degree 0: sigma_a = sigma_b + deg(x_ab)
sig = {min(a for a in SUM if SUM[a]["h"] == 0): 0}
changed = True
while changed:
    changed = False
    for a in X:
        for b in X[a]:
            if b in sig and a not in sig:
                sig[a] = sig[b] + degX[(a, b)]; changed = True
            if a in sig and b not in sig:
                sig[b] = sig[a] - degX[(a, b)]; changed = True
incons = [(a, b) for a in X for b in X[a] if sig[a] != sig[b] + degX[(a, b)]]
log("shifts: consistent = %s; (sigma_a - h(a)) values: %s" % (not incons, dict(Counter(sig[a] - SUM[a]["h"] for a in SUM))))

# * of the data
t1 = time.time()
SG = {a: star(G[a]) for a in G}
SX = {a: {b: star(x) for b, x in X[a].items()} for a in X}
log("* applied to %d idempotents and %d components (%.1fs)" % (len(SG), sum(len(v) for v in SX.values()), time.time() - t1))


# ---------------------------------------------------------------- fibre complexes at a state
def fibre_coords(z, basis_index):
    """class of z in e_s T e_t (x) QQ: drop dotted terms, params := 1"""
    v = defaultdict(lambda: QQ(0))
    if z is None:
        return v
    for b, poly in z:
        c = at1(poly).get(tuple([0] * NDOTS))
        if c:
            v[basis_index[b]] += c
    return v


def fibre(s, dual):
    """returns dict hom_degree -> (list of (summand, braid, internal degree), projector rows, ...) and homology dims"""
    sS = A.state(s)
    hd = (lambda a: H - SUM[a]["h"]) if dual else (lambda a: SUM[a]["h"])
    # basis of fibre of e_s T e_{s_a}: dot-free basis braids s -> s_a
    B = {}
    for a in SUM:
        bs = list(K.KLRWBraid.braids_by_states(sS, A.state(SST[a])))
        B[a] = bs
    BI = {a: {b: i for i, b in enumerate(B[a])} for a in SUM}
    # internal degree of basis element beta in summand a:  deg(beta) + shift;  dual: tau_a = -sigma_a (then right mult by
    # *(x_ab): T*(g_b)<tau_b> -> T*(g_a)<tau_a> is degree 0 iff tau_b = tau_a + deg(x_ab), i.e. tau = -sigma)
    shift = (lambda a: -sig[a]) if dual else (lambda a: sig[a])
    byh = defaultdict(list)
    for a in sorted(SUM):
        byh[hd(a)].append(a)
    # coordinates: per hom degree, list of (a, i)
    pos = {h: {} for h in byh}
    deg = {h: [] for h in byh}
    for h in byh:
        for a in byh[h]:
            for i, b in enumerate(B[a]):
                pos[h][(a, i)] = len(deg[h])
                deg[h].append(braid_deg(b) + shift(a))
    # projector rows and differential rows (row vectors, right multiplication)
    Prow = {h: [] for h in byh}
    for h in byh:
        n = len(deg[h])
        for a in byh[h]:
            g = SG[a] if dual else G[a]
            for i, b in enumerate(B[a]):
                v = fibre_coords(K.term(b, D.one()) * g, BI[a])
                row = [QQ(0)] * n
                for j, c in v.items():
                    row[pos[h][(a, j)]] = c
                Prow[h].append(row)
    Drow = {}
    for h in byh:
        if h - 1 not in byh:
            continue
        n1 = len(deg[h - 1])
        rows = []
        for a in byh[h]:
            for i, b in enumerate(B[a]):
                row = [QQ(0)] * n1
                bt = K.term(b, D.one())
                # dual: summand a (hom deg H-h(a)) -> summand c with H-h(c) = H-h(a)-1, i.e. original component c -> a
                if dual:
                    targets = [(c, SX[c][a]) for c in X if a in X[c]]
                else:
                    targets = [(c, X[a][c]) for c in X.get(a, {})]
                for c, x in targets:
                    v = fibre_coords(bt * x, BI[c])
                    for j, cc in v.items():
                        row[pos[h - 1][(c, j)]] += cc
                rows.append(row)
        Drow[h] = rows
    return byh, deg, Prow, Drow


def homology(byh, deg, Prow, Drow, omit=None):
    """graded homology dims of the fibre complex; omit = hom degree h whose outgoing map is set to 0 (control)"""
    hs = sorted(byh)
    out = {}
    d2bad = 0
    for h in hs:
        P = matrix(QQ, Prow[h]) if Prow[h] else None
        # restrict to image of the projector, split by internal degree
        degs = sorted(set(deg[h]))
        tot = Counter()
        for dd in degs:
            idx = [i for i, x in enumerate(deg[h]) if x == dd]
            Psub = matrix(QQ, [[Prow[h][i][j] for j in idx] for i in idx])
            r_im = Psub.rank()
            # outgoing D_h restricted (rows of P*D), degree dd -> target same degree
            r_out = 0
            if h in Drow and omit != h:
                tgt = [j for j, x in enumerate(deg[h - 1]) if x == dd]
                Dsub = matrix(QQ, [[Drow[h][i][j] for j in tgt] for i in idx]) if tgt else None
                if Dsub is not None:
                    r_out = (Psub * Dsub).rank()
            # incoming from h+1
            r_in = 0
            if (h + 1) in Drow and omit != h + 1:
                src = [i for i, x in enumerate(deg[h + 1]) if x == dd]
                if src:
                    Psrc = matrix(QQ, [[Prow[h + 1][i][j] for j in src] for i in src])
                    Din = matrix(QQ, [[Drow[h + 1][i][j] for j in idx] for i in src])
                    r_in = (Psrc * Din).rank()
                    if h in Drow:
                        tgt = [j for j, x in enumerate(deg[h - 1]) if x == dd]
                        if tgt:
                            DD = Psrc * Din * matrix(QQ, [[Drow[h][i][j] for j in tgt] for i in idx])
                            if DD != 0:
                                d2bad += 1
            hdim = r_im - r_out - r_in
            if hdim:
                tot[dd] = hdim
        out[h] = dict(tot)
    return out, d2bad


# ---------------------------------------------------------------- run
CUP = {"A3_w2": ["W2 2 1 3 2 W2", "W2 2 3 1 2 W2"], "D4_w1": ["W1 1 2 3 4 2 1 W1", "W1 1 2 4 3 2 1 W1"],
       "A4_w2": ["W2 2 1 3 2 4 3 W3", "W2 2 1 3 4 2 3 W3", "W2 2 3 1 2 4 3 W3", "W2 2 3 1 4 2 3 W3",
                 "W2 2 3 4 1 2 3 W3"]}[case]
which = opt("--states", "all")
if which == "all":
    states = ALLSTATES
else:
    others = [s for s in ALLSTATES if s not in CUP]
    states = ([] if "--nocup" in ARGS else CUP) + random.Random(int(opt("--seed", "7"))).sample(others, int(which))
log("states to test: %d (%s)" % (len(states), "all" if which == "all" else "cup states + random sample"))
summary = {True: Counter(), False: Counter()}
for k, s in enumerate(states):
    t1 = time.time()
    res = []
    for dual in (False, True):
        byh, deg, Prow, Drow = fibre(s, dual)
        hom, d2bad = homology(byh, deg, Prow, Drow)
        nz = {h: v for h, v in hom.items() if v}
        top = max(byh)
        ctrl, _ = homology(byh, deg, Prow, Drow, omit=top)
        ctrl_nz = sum(sum(v.values()) for h, v in ctrl.items()) > sum(sum(v.values()) for h, v in hom.items())
        tag = "dual" if dual else "orig"
        if s in CUP or nz or d2bad:
            log("  %s %-24s H(F_s) by hom degree {h: {internal degree: dim}} = %s; d^2 bad blocks %d; control %s" % (
                tag, s, nz, d2bad, ctrl_nz))
        summary[dual]["acyclic" if not nz else ("cup" if s in CUP else "NOT acyclic")] += 1
        summary[dual]["d2 bad" if d2bad else "d2 ok"] += 1
        summary[dual]["control ok" if ctrl_nz else "control FAILED"] += 1
        res.append("%s:%s,d2%s,ctrl%s" % (tag, "acyclic" if not nz else "H", "ok" if not d2bad else "BAD",
                                          "ok" if ctrl_nz else "FAIL"))
    if k % 20 == 0 or len(states) < 200:
        log("  state %d/%d %-24s %s (%.1fs)" % (k + 1, len(states), s, " ".join(res), time.time() - t1))
log("RESULT %s original complex: %s" % (case, dict(summary[False])))
log("RESULT %s dual complex   : %s" % (case, dict(summary[True])))
log("* anti-involution test passed: %s" % ok_star)
