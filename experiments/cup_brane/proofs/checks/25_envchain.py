"""
25 -- chain-level test of envelope duality and of the duality of the gluing maps (25_selfduality.md s1.4):
is  tau(*(x))  an entry of the brane again, for every entry x of the brane?

    sage -python 25_envchain.py 22_data/brane_A3_w2.json.gz

* = the flip anti-involution (reverse the braid word, dots to the other end; R24b_sdfiber.star);
tau = theta o mu: mu the mirror (reflection in a vertical line: positions j -> n+1-j, crossing letters i -> n-i, dots on
the mirrored strands, a sign -1 for every crossing of two black strands of one colour), theta = -w_0 on colours.
tau* is an anti-automorphism of the algebra at parameters 1 (24 Thm 24.13(d) and the README conventions).
For an entry x : P_a -> P_b (right multiplication, x in e(s_a) T e(s_b)), tau*(x) lies in e(tau s_b) T e(tau s_a).
Vertex matching: a projective a of envelope k is sent to the projective a' with state tau(s_a) in envelope k' = w_0 k
(J' = w_0 J; wt(J') = wt(P) - theta(wt(J))).  Reported:
  (i) the vertex matching is a bijection on every envelope, reversing the cube degree (|U'| = N - |U|);
 (ii) for every ENVELOPE entry x : a -> b,  tau*(x) = c_ab * (entry b' -> a' of the brane), c_ab a non-zero scalar, and
      the scalars are a vertex gauge: c_ab = g_b / g_a (checked by propagation), i.e. D(S_J) = tau(S_{J'}) as complexes;
(iii) for every GLUING entry x : a -> b (k != m), whether the brane has an entry b' -> a' and whether tau*(x) is a scalar
      multiple of it (the gluing maps need not agree: they are determined only up to homotopy).
All at parameters 1, over Q.
"""
import os
import sys
import gzip
import json
import time
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from alg import Alg  # noqa: E402
from sage.all import QQ  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


PATH = sys.argv[1]
raw = json.load(gzip.open(PATH, "rt"))
typ, rank = raw["case"][0], raw["case"][1]
PROJ = raw["projectives"]
ST = {p["id"]: " ".join(p["state"]).replace("V", "") for p in PROJ}
ENV = {p["id"]: p["k"] for p in PROJ}
HD = {p["id"]: p["h"] for p in PROJ}
UU = {p["id"]: tuple(p["U"]) for p in PROJ}
A = Alg([typ, rank], ST[0], base=QQ)
K, D = A.K, A.D
GN = [str(g) for g in D.gens()]
DOTI = [i for i, n in enumerate(GN) if n.startswith("x_")]
n = len(ST[0].split())


def theta(c):
    c = int(c)
    if typ == "A":
        return rank + 1 - c
    if typ == "D":
        return c if rank % 2 == 0 or c < rank - 1 else (2 * rank - 1 - c)
    if typ == "E" and rank == 6:
        return {1: 6, 6: 1, 3: 5, 5: 3}.get(c, c)
    return c


def tau_state(s):
    return " ".join(("W%d" % theta(t[1:])) if t.startswith("W") else str(theta(t)) for t in reversed(s.split()))


col = {e[0]: e[1] for e in raw["elements"]}
ideals = {int(k): v for k, v in raw["ideals"].items()}
wtP = Counter(col[p] for p in col)
kdual = {}
for k, J in ideals.items():
    target = wtP - Counter({theta(c): m for c, m in Counter(col[p] for p in J).items()})
    kdual[k] = [m for m, J2 in ideals.items() if Counter(col[p] for p in J2) == target][0]
log("case %s: %d projectives; J -> w_0 J: %s" % (raw["case"], len(PROJ), kdual))

# (i) vertex matching
bystate = defaultdict(dict)
for a in ST:
    bystate[ENV[a]][ST[a]] = a
match = {}
okm = True
for a in ST:
    k2 = kdual[ENV[a]]
    b = bystate[k2].get(tau_state(ST[a]))
    if b is None:
        okm = False
        continue
    match[a] = b
Nn = len(raw["elements"])
degrev = all(len(UU[a]) + len(UU[match[a]]) == Nn for a in match)
log("(i) vertex matching a -> a' (state tau(s_a) in envelope w_0 k): defined at %d of %d, injective %s, |U| + |U'| = N "
    "always: %s" % (len(match), len(ST), len(set(match.values())) == len(match), degrev))


def mono_at1(poly):
    out = defaultdict(lambda: QQ(0))
    for ex, c in poly.dict().items():
        out[tuple(ex[i] for i in DOTI)] += QQ(c)
    return {k: v for k, v in out.items() if v}


def elem(src, tgt, terms):
    z = None
    tst = A.state(ST[tgt])
    for word, mono, cf in terms:
        b = K.KLRWBraid._element_constructor_(tst, tuple(word))
        p = QQ(cf) * D.one()
        for nm, e in mono.items():
            if nm.startswith("x_"):
                p *= D(nm) ** int(e)
        y = K.term(b, p)
        z = y if z is None else z + y
    return z


def seq(st):
    return " ".join(str(v) for v in st).replace("V", "")


def star(z):
    out = None
    for b, poly in z:
        s, t, w = b.left_state(), b.right_state(), tuple(b.word())
        rb = A.word(seq(t), tuple(reversed(w))) if w else A.e(seq(t))
        y = rb * K.term(K.KLRWBraid._element_constructor_(s, ()), poly)
        out = y if out is None else out + y
    return out


def dotvar(state_str, pos):
    """klrw dot variable of the strand at 0-based position pos of the state"""
    st = A.state(state_str)
    return D.dot_variable(st[pos], st.index_among_same_color(pos)).monomial


def mu_tau(z):
    """tau = theta o mirror, on an element given in klrw normal form (dots at the left state)"""
    out = None
    for b, poly in z:
        s = seq(b.left_state())
        toks = s.split()
        w = tuple(b.word())
        # sign: crossings of two black strands of one colour
        cur = toks[:]
        sign = 1
        for i in w:
            x1, x2 = cur[i - 1], cur[i]
            if x1 == x2 and not x1.startswith("W"):
                sign = -sign
            cur[i - 1], cur[i] = cur[i], cur[i - 1]
        s2 = tau_state(s)
        w2 = tuple(n - i for i in w)
        br = A.word(s2, w2) if w2 else A.e(s2)
        # dots: strand at position j of s carries the dots of variable (colour, index); mirrored to position n-1-j
        for ex, c in poly.dict().items():
            m = D.one() * QQ(c) * sign
            for idx in DOTI:
                e = ex[idx]
                if not e:
                    continue
                # find the position in s of this dot variable
                nm = GN[idx]
                pos = [j for j in range(n) if not toks[j].startswith("W") and str(dotvar(s, j)) == nm]
                assert len(pos) == 1, (nm, s)
                m *= dotvar(s2, n - 1 - pos[0]) ** e
            y = K.term(K.KLRWBraid._element_constructor_(A.state(s2), ()), m) * br
            out = y if out is None else out + y
    return out


def as_dict(z):
    out = {}
    if z is None:
        return out
    for b, poly in z:
        for de, c in mono_at1(poly).items():
            out[(b, de)] = out.get((b, de), QQ(0)) + c
    return {k: v for k, v in out.items() if v}


def ratio(x, y):
    """scalar c with x = c y, or None"""
    if not x or not y or set(x) != set(y):
        return None
    cs = set(x[k] / y[k] for k in x)
    return cs.pop() if len(cs) == 1 else None


E = {}
for s_, t_, terms in raw["differential"]:
    E[(s_, t_)] = as_dict(elem(s_, t_, terms))
log("brane entries: %d" % len(E))
t1 = time.time()
env_ok = env_bad = env_missing = 0
glue = Counter()
gauge_edges = []
for (a, b), x in E.items():
    if a not in match or b not in match:
        continue
    y = None
    # rebuild x as a klrw element at parameters 1 (dots only) and apply tau *
    z = None
    for (br, de), c in x.items():
        p = D.one() * c
        for i, e in zip(DOTI, de):
            if e:
                p *= D.gens()[i] ** e
        term = K.term(br, p)
        z = term if z is None else z + term
    y = as_dict(mu_tau(star(z)))
    a2, b2 = match[b], match[a]
    tgt = E.get((a2, b2))
    if ENV[a] == ENV[b]:
        if tgt is None:
            env_missing += 1
            continue
        c = ratio(y, tgt)
        if c is None:
            env_bad += 1
            if env_bad <= 3:
                log("  (ii) mismatch: entry %d -> %d (env %d), tau* vs entry %d -> %d" % (a, b, ENV[a], a2, b2))
        else:
            env_ok += 1
            gauge_edges.append((a, b, c))
    else:
        if tgt is None:
            glue["no partner entry"] += 1
        else:
            c = ratio(y, tgt)
            glue["scalar multiple" if c is not None else "different"] += 1
log("(ii) envelope entries: tau*(x) = c * (partner entry) at %d, mismatch %d, partner missing %d (%.1fs)" % (
    env_ok, env_bad, env_missing, time.time() - t1))
# gauge: c_ab = g_b / g_a ?
g = {}
adj = defaultdict(list)
for a, b, c in gauge_edges:
    adj[a].append((b, c))
    adj[b].append((a, 1 / c))
incons = 0
for a0 in list(adj):
    if a0 in g:
        continue
    g[a0] = QQ(1)
    stack = [a0]
    while stack:
        a = stack.pop()
        for b, c in adj[a]:
            if b not in g:
                g[b] = g[a] * c
                stack.append(b)
            elif g[b] != g[a] * c:
                incons += 1
log("(ii) the scalars are a vertex gauge (c_ab = g_b/g_a): %s (%d inconsistent edges); scalar values %s" % (
    incons == 0, incons, dict(Counter(str(c) for _, _, c in gauge_edges))))
log("(iii) gluing entries: %s" % dict(glue))
