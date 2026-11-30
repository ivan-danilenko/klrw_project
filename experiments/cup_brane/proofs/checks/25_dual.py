"""
25 -- self-duality test on the WHOLE BRANES of 22 (format 22-brane-v1): is the *-dual of the brane again a resolution of
the cup L, shifted by 2N?  (Conjecture 24.22; 25_selfduality.md Part 1.)

    sage -python 25_dual.py 22_data/brane_A3_w2.json.gz [--states all|cup|N] [--seed S] [--params one|rand:SEED]
                            [--field QQ|GFp] [--sub all|env:k|drop:k|upto:L] [--neg] [--tag TAG] [--nocup] [--between N]

Method = the FIBRE CRITERION of the referee R24b (R24b_referee.md s2.3, Lemma R1; code R24b_sdfiber.py, whose
functions star / braid_deg / at1 / fibre are copied here with the input changed from 23's minimal complexes to the
brane files).  The brane P (left modules, P_h = sum T e(s_a), component a -> b = right multiplication by x_ab in
e(s_a) T e(s_b)) is dualised as it is: Q := Hom_T(P, T) turned into left modules by the flip anti-involution * (reverse
the braid word, dots carried to the other end), Q_{H - h(a)} = T e(s_a), component b -> a = right multiplication by
*(x_ab).  At a state s, e_s Q is a bounded complex of f.g. graded free modules over S_s = k[dots at the left end, state
s]; its fibre F_s = e_s Q (x)_{S_s} k (left dots := 0) has basis the dot-free klrw basis braids s -> s_a, components =
klrw products with dotted terms dropped.  Lemma R1: (a) H(F_s) = 0 <=> e_s Q exact; (b) if H(Q) is finite-dimensional
(true when P resolves L: Ext(L, -) is killed by the central symmetric dots) and H_j(F_s) = 0 for j > n = #dots, then
H_q(e_sQ) = 0 for q >= 1; (c) if moreover H_k(F_s) = binom(n, k) in internal degree d0 + 2k, then H_0(e_s Q) = k<d0>.
The same test on P itself is the control (and, at all states, a proof that P resolves L).

Options: --params one (all r, t, u := 1) or rand:SEED (random non-zero integers in [-9, 9] \\ {0}, the same value for
every occurrence of a parameter); --field GFp (default; p = 2^31 - 1; a mod-p rank is <= the rational rank, so "acyclic
mod p" and the cup pattern mod p imply the same over Q, by the Euler characteristic in each internal degree) or QQ;
--sub env:k (only the projectives and internal differential of envelope S_k: the dual of ONE envelope), drop:k (the brane
without envelope k: negative control), upto:L (only envelopes with |J_k| <= L); --neg doubles one component (d^2 must
fail).  --states all | cup (only the cup states) | N (cup states + N random others; --nocup: without the cup states);
--between N adds N random states with all black strands between the red strands.  --only dual|orig|both (default
both) restricts the test to the dual or the original complex.  --cupmax M tests only the first M cup states.
Output: log lines and 25_data/dual_<tag>.json (per state: graded fibre homology of the original and of the dual).
"""
import os
import sys
import gzip
import json
import time
import random
import itertools
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from alg import Alg  # noqa: E402
from sage.all import QQ, GF, matrix  # noqa: E402
from sage.combinat.root_system.cartan_type import CartanType  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


ARGS = sys.argv[2:]


def opt(name, default):
    return ARGS[ARGS.index(name) + 1] if name in ARGS else default


PATH = sys.argv[1]
raw = json.load(gzip.open(PATH, "rt") if PATH.endswith(".gz") else open(PATH))
assert raw["format"] == "22-brane-v1"
CT = raw["cartan"] if isinstance(raw["cartan"], list) else raw["case"][:2]
CT = [raw["case"][0], raw["case"][1]]
PROJ = raw["projectives"]
SEQ0 = " ".join(PROJ[0]["state"]).replace("V", "")
A = Alg(CT, SEQ0, base=QQ)
K, D = A.K, A.D
GN = [str(g) for g in D.gens()]
GEN = dict(zip(GN, D.gens()))
DOTI = [i for i, n in enumerate(GN) if n.startswith("x_")]
PARI = [i for i, n in enumerate(GN) if not n.startswith("x_")]
NDOTS = len(DOTI)
FIELD = opt("--field", "GFp")
F = QQ if FIELD == "QQ" else GF(2 ** 31 - 1)
PARAMS = opt("--params", "one")
if PARAMS == "one":
    PVAL = {i: QQ(1) for i in PARI}
else:
    prng = random.Random(int(PARAMS.split(":")[1]))
    PVAL = {i: QQ(prng.choice([v for v in range(-9, 10) if v])) for i in PARI}
log("case %s, brane %s: %d projectives, %d differential entries; dots %d; parameters %s %s; field %s" % (
    raw["case"], os.path.basename(PATH), len(PROJ), len(raw["differential"]), NDOTS, PARAMS,
    {GN[i]: int(v) for i, v in PVAL.items()} if PARAMS != "one" else "", FIELD))

# ---------------------------------------------------------------- Cartan data, degrees (copied from R24b_sdfiber.py)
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
        return 1 if red == blk else 0
    return -int(CM[IDX[ca], IDX[cb]])


def braid_deg(b):
    st = [tok(v) for v in b.left_state()]
    d = 0
    for i in b.word():
        d += cross_deg(st[i - 1], st[i])
        st[i - 1], st[i] = st[i], st[i - 1]
    return d


def seq(st):
    return " ".join(str(v) for v in st).replace("V", "")


def atv(poly):
    """poly in params and dots -> {dot exponent tuple: coeff in F} with params := PVAL"""
    out = defaultdict(lambda: QQ(0))
    for ex, c in poly.dict().items():
        v = QQ(c)
        for i in PARI:
            if ex[i]:
                v *= PVAL[i] ** ex[i]
        out[tuple(ex[i] for i in DOTI)] += v
    return {k: F(v) for k, v in out.items() if F(v)}


def star(z):
    """flip anti-involution: x^m . b (b: s -> t, word w)  |->  b^rev (t -> s) . x^m   (R24b_sdfiber.star)"""
    out = None
    for b, poly in z:
        s, t, w = b.left_state(), b.right_state(), tuple(b.word())
        rb = A.word(seq(t), tuple(reversed(w))) if w else A.e(seq(t))
        y = rb * K.term(K.KLRWBraid._element_constructor_(s, ()), poly)
        out = y if out is None else out + y
    return out


def term_degs(z):
    ds = set()
    for b, poly in z:
        for ex, c in poly.dict().items():
            if c:
                ds.add(braid_deg(b) + 2 * sum(ex[i] for i in DOTI))
    return ds


# ---------------------------------------------------------------- the brane as a complex
ST = {p["id"]: " ".join(p["state"]).replace("V", "") for p in PROJ}
HD = {p["id"]: p["h"] for p in PROJ}
ENV = {p["id"]: p["k"] for p in PROJ}
LEVEL = {int(k): v for k, v in raw["levels"].items()}
SUB = opt("--sub", "all")
if SUB == "all":
    keep = set(ST)
elif SUB.startswith("env:"):
    keep = {a for a in ST if ENV[a] == int(SUB[4:])}
elif SUB.startswith("drop:"):
    keep = {a for a in ST if ENV[a] != int(SUB[5:])}
elif SUB.startswith("upto:"):
    keep = {a for a in ST if LEVEL[ENV[a]] <= int(SUB[5:])}
else:
    raise SystemExit("bad --sub")


def elem(src, tgt, terms):
    z = None
    tst = A.state(ST[tgt])
    for word, mono, cf in terms:
        b = K.KLRWBraid._element_constructor_(tst, tuple(word))
        assert seq(b.left_state()) == ST[src]
        p = QQ(cf) * D.one()
        for n, e in mono.items():
            p *= GEN[n] ** int(e)
        y = K.term(b, p)
        z = y if z is None else z + y
    return z


t1 = time.time()
X = defaultdict(dict)
for s_, t_, terms in raw["differential"]:
    if s_ in keep and t_ in keep:
        X[s_][t_] = elem(s_, t_, terms)
NEG = "--neg" in ARGS
if NEG:
    a0 = sorted(X)[len(X) // 3]
    b0 = sorted(X[a0])[0]
    X[a0][b0] = X[a0][b0] * 2
    log("NEGATIVE CONTROL: component %d -> %d doubled" % (a0, b0))
ids = sorted(keep)
H = max(HD[a] for a in ids)
Hmin = min(HD[a] for a in ids)
log("sub %s: %d projectives (h from %d to %d), %d components; built in %.1fs" % (
    SUB, len(ids), Hmin, H, sum(len(v) for v in X.values()), time.time() - t1))

degX = {}
for a in X:
    for b, x in X[a].items():
        ds = term_degs(x)
        assert len(ds) == 1, ("inhomogeneous component", a, b, ds)
        degX[(a, b)] = ds.pop()
# shifts sigma_a (P_a = T e(s_a)<sigma_a>, right multiplication by x_ab of degree 0): sigma_a = sigma_b + deg(x_ab)
root = min(ids, key=lambda a: (HD[a], a))
sig = {root: 0}
changed = True
while changed:
    changed = False
    for a in X:
        for b in X[a]:
            if b in sig and a not in sig:
                sig[a] = sig[b] + degX[(a, b)]
                changed = True
            if a in sig and b not in sig:
                sig[b] = sig[a] - degX[(a, b)]
                changed = True
missing = [a for a in ids if a not in sig]
incons = [(a, b) for a in X for b in X[a] if sig[a] != sig[b] + degX[(a, b)]]
log("shifts: root %d (h=%d) at 0; consistent %s; unreached %d; (sigma - h) values %s" % (
    root, HD[root], not incons, len(missing), dict(Counter(sig[a] - HD[a] for a in sig))))
assert not incons and not missing

t1 = time.time()
SX = {}
_nst = 0
for a in X:
    SX[a] = {}
    for b, x in X[a].items():
        SX[a][b] = star(x)
        _nst += 1
        if _nst % 2000 == 0:
            try:
                K.product_on_basis.clear_cache()
                K.right_base_action._act_on_bases_.clear_cache()
            except Exception:
                pass
            log("  * applied to %d components" % _nst)
log("* applied to %d components (%.1fs)" % (sum(len(v) for v in SX.values()), time.time() - t1))
INC = defaultdict(list)          # dual: summand b -> summand a for every original component a -> b
for a in SX:
    for b, y in SX[a].items():
        INC[b].append((a, y))


def clear_caches():
    try:
        K.product_on_basis.clear_cache()
        K.right_base_action._act_on_bases_.clear_cache()
    except Exception:
        pass


# ---------------------------------------------------------------- fibre complexes
ZERO = tuple([0] * NDOTS)
_PC = [0]


def fibre(s, dual):
    sS = A.state(s)
    hd = (lambda a: H - HD[a]) if dual else (lambda a: HD[a] - Hmin)
    shift = (lambda a: -sig[a]) if dual else (lambda a: sig[a])
    B, BI = {}, {}
    for a in ids:
        bs = list(K.KLRWBraid.braids_by_states(sS, A.state(ST[a])))
        B[a] = bs
        BI[a] = {b: i for i, b in enumerate(bs)}
    byh = defaultdict(list)
    for a in ids:
        byh[hd(a)].append(a)
    pos = {h: {} for h in byh}
    deg = {h: [] for h in byh}
    for h in byh:
        for a in byh[h]:
            for i, b in enumerate(B[a]):
                pos[h][(a, i)] = len(deg[h])
                deg[h].append(braid_deg(b) + shift(a))
    Drow = {}
    for h in byh:
        if h - 1 not in byh:
            continue
        rows = []
        for a in byh[h]:
            targets = INC.get(a, []) if dual else list(X.get(a, {}).items())
            for i, b in enumerate(B[a]):
                row = {}
                if targets:
                    bt = K.term(b, D.one())
                    _PC[0] += 1
                    if _PC[0] % 3000 == 0:
                        clear_caches()
                    for c, x in targets:
                        z = bt * x
                        for bb, poly in z:
                            v = atv(poly).get(ZERO)
                            if v:
                                j = pos[h - 1][(c, BI[c][bb])]
                                row[j] = row.get(j, F(0)) + v
                rows.append(row)
        Drow[h] = rows
    return byh, deg, Drow


def homology(byh, deg, Drow, omit=None):
    hs = sorted(byh)
    out = {}
    d2bad = 0
    for h in hs:
        tot = Counter()
        for dd in sorted(set(deg[h])):
            idx = [i for i, x in enumerate(deg[h]) if x == dd]
            r_out = 0
            if h in Drow and omit != h:
                tgt = [j for j, x in enumerate(deg[h - 1]) if x == dd]
                if tgt:
                    tj = {j: k for k, j in enumerate(tgt)}
                    M = matrix(F, len(idx), len(tgt), sparse=True)
                    for r, i in enumerate(idx):
                        for j, v in Drow[h][i].items():
                            if j in tj:
                                M[r, tj[j]] = v
                            elif v:
                                raise AssertionError("component not of degree 0")
                    r_out = M.rank()
            r_in = 0
            if (h + 1) in Drow and omit != h + 1:
                src = [i for i, x in enumerate(deg[h + 1]) if x == dd]
                if src:
                    ij = {i: k for k, i in enumerate(idx)}
                    Din = matrix(F, len(src), len(idx), sparse=True)
                    for r, i in enumerate(src):
                        for j, v in Drow[h + 1][i].items():
                            Din[r, ij[j]] = v
                    r_in = Din.rank()
                    if h in Drow:
                        tgt = [j for j, x in enumerate(deg[h - 1]) if x == dd]
                        if tgt:
                            tj = {j: k for k, j in enumerate(tgt)}
                            M = matrix(F, len(idx), len(tgt), sparse=True)
                            for r, i in enumerate(idx):
                                for j, v in Drow[h][i].items():
                                    M[r, tj[j]] = v
                            if (Din * M) != 0:
                                d2bad += 1
            hdim = len(idx) - r_out - r_in
            if hdim:
                tot[dd] = hdim
        out[h] = dict(tot)
    return out, d2bad


# ---------------------------------------------------------------- states
toks = SEQ0.split()
reds = [q for q in toks if q.startswith("W")]
blacks = sorted(q for q in toks if not q.startswith("W"))
elements = raw["elements"]
less = set(tuple(x) for x in raw["less"])
names = [e[0] for e in elements]
col = {e[0]: e[1] for e in elements}
CUP = set()
for perm in itertools.permutations(names):
    ok = all(not ((perm[j], perm[i]) in less) for i in range(len(perm)) for j in range(i + 1, len(perm)))
    if ok:
        CUP.add(" ".join([reds[0]] + [str(col[p]) for p in perm] + [reds[1]]))
CUP = sorted(CUP)
log("cup states (W_L w W_R, w a linear extension of P): %d" % len(CUP))
which = opt("--states", "cup")
rng = random.Random(int(opt("--seed", "7")))


def random_state(between=False):
    while True:
        b = blacks[:]
        rng.shuffle(b)
        if between:
            st = [reds[0]] + b + [reds[1]]
        else:
            i, j = sorted(rng.sample(range(len(b) + 2), 2))
            st = b[:i] + [reds[0]] + b[i:j - 1] + [reds[1]] + b[j - 1:]
        s = " ".join(st)
        if s not in CUP:
            return s


if which == "all":
    states = sorted(set(" ".join(p) for p in itertools.permutations(toks)
                        if [q for q in p if q.startswith("W")] == reds))
elif which == "cup":
    states = list(CUP)[:int(opt("--cupmax", "100000"))]
else:
    states = [] if "--nocup" in ARGS else list(CUP)
    seen = set(states)
    want = len(states) + int(which)
    while len(states) < want:
        s = random_state()
        if s not in seen:
            seen.add(s)
            states.append(s)
nb = int(opt("--between", "0"))
seen = set(states)
k0 = len(states)
while len(states) < k0 + nb:
    s = random_state(between=True)
    if s not in seen:
        seen.add(s)
        states.append(s)
log("states to test: %d (%s)" % (len(states), which))

ONLY = opt("--only", "both")
DUALS = {"both": (False, True), "dual": (True,), "orig": (False,)}[ONLY]
TAG = opt("--tag", os.path.basename(PATH).replace("brane_", "").replace(".json.gz", "") + "_" + SUB.replace(":", "")
          + "_" + PARAMS.replace(":", ""))
OUT = os.path.join(HERE, "25_data", "dual_%s.json" % TAG)
results = {}
summary = {True: Counter(), False: Counter()}
for k, s in enumerate(states):
    t1 = time.time()
    res = {}
    for dual in DUALS:
        byh, deg, Drow = fibre(s, dual)
        hom, d2bad = homology(byh, deg, Drow)
        nz = {h: v for h, v in hom.items() if v}
        top = max(byh)
        ctrl, _ = homology(byh, deg, Drow, omit=top)
        ctrl_nz = sum(sum(v.values()) for v in ctrl.values()) > sum(sum(v.values()) for v in hom.values())
        tag = "dual" if dual else "orig"
        cls = "acyclic" if not nz else ("cup" if s in CUP else "NOT_acyclic")
        summary[dual][cls] += 1
        summary[dual]["d2 bad" if d2bad else "d2 ok"] += 1
        summary[dual]["control ok" if ctrl_nz else "control FAILED"] += 1
        res[tag] = {"H": {str(h): {str(d): v for d, v in hv.items()} for h, hv in nz.items()}, "d2bad": d2bad,
                    "control": ctrl_nz}
        if nz or d2bad or not ctrl_nz:
            log("  %s %-30s H(F_s) {fibre hom degree: {internal degree: dim}} = %s; d2 bad %d; control %s" % (
                tag, s, nz, d2bad, ctrl_nz))
    results[s] = res
    clear_caches()
    log("  state %d/%d %-30s orig:%s dual:%s (%.1fs)" % (
        k + 1, len(states), s, ("acyclic" if not res["orig"]["H"] else "H") if "orig" in res else "-",
        ("acyclic" if not res["dual"]["H"] else "H") if "dual" in res else "-",
        time.time() - t1))
    if k % 5 == 4 or k == len(states) - 1:
        json.dump({"file": os.path.basename(PATH), "sub": SUB, "params": PARAMS, "field": FIELD, "N_dots": NDOTS,
                   "H": H, "Hmin": Hmin, "cup_states": CUP, "results": results,
                   "summary": {"orig": dict(summary[False]), "dual": dict(summary[True])}}, open(OUT, "w"), indent=0)
log("RESULT original complex: %s" % dict(summary[False]))
log("RESULT dual complex    : %s" % dict(summary[True]))
log("written %s" % OUT)
