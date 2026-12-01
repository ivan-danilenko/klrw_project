#!/usr/bin/env python3
"""
R29 Part 2(b): Conjecture 29.A (unit-triangularity of the letter-wise leading states) recomputed with OWN code.

* roots, Kostant partitions, good Lyndon words (Leclerc's recursion l(b) = max{l(b1) l(b2) : b1 + b2 = b, l(b1) < l(b2)}),
  KR words, letter-wise words, labels, leading states and the order of 29 Def. 29.2 -- all re-implemented here;
* INDEPENDENT check of the words: for every beta = lambda + lambda' occurring, the set of KR words {i_pi : pi |- beta}
  must equal the set of GOOD words of degree beta, computed from scratch as the pivot columns (columns in decreasing
  lexicographic order) of the matrix ((theta_u, theta_w))_{u, w} of Lusztig's form between words (Leclerc: good words =
  max-words of the dual of f; the form numerators are the bijection sums of Lemma 26.1 with the red strands removed),
  at a random point v mod p;
* decomposition of m_{s(L)} in a stored complete family by OWN brute-force Gram series (R29_lib.Gram): c = C'^{-1} g;
* unit-triangularity as in 29 §2: in the order, each m_{s(L)} contains exactly one class not used before, with
  multiplicity exactly 1, every other class with non-zero multiplicity already used; label -> class bijective.
    python3 R29_lead.py CASE FAMILY [ORDER]      ORDER = natural | reversed | a permutation like 3,1,5,2,4
"""
import sys, os, time, json, itertools, random
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from R29_lib import Case, Gram, load_family

T0 = time.time()
def log(*a): print("[%7.1fs]" % (time.time() - T0), *a, flush=True)

name, fampath = sys.argv[1], sys.argv[2]
case = Case(name)
n = case.n
ordspec = sys.argv[3] if len(sys.argv) > 3 else "natural"
if ordspec == "natural":
    alpha = tuple(range(1, n + 1))
elif ordspec == "reversed":
    alpha = tuple(range(n, 0, -1))
else:
    alpha = tuple(int(x) for x in ordspec.split(","))
rank = {c: i for i, c in enumerate(alpha)}
def wkey(w): return tuple(rank[x] for x in w)       # lexicographic comparison in the alphabet order

# ----------------------------------------------------------------------------------- roots and Lyndon words
C = case.C
simple = [tuple(int(i == j) for j in range(n)) for i in range(n)]
roots = set(simple); fr = list(simple)
while fr:
    new = []
    for r in fr:
        for i in range(n):
            if sum(r[j] * C[j][i] for j in range(n)) == -1:
                nr = tuple(r[j] + (j == i) for j in range(n))
                if nr not in roots:
                    roots.add(nr); new.append(nr)
    fr = new
roots = sorted(roots, key=lambda r: (sum(r), r))
lyn = {}
for r in roots:
    if sum(r) == 1:
        lyn[r] = (r.index(1) + 1,); continue
    best = None
    for b1 in roots:
        b2 = tuple(r[j] - b1[j] for j in range(n))
        if b2 in lyn and b1 in lyn and wkey(lyn[b1]) < wkey(lyn[b2]):
            w = lyn[b1] + lyn[b2]
            if best is None or wkey(w) > wkey(best):
                best = w
    lyn[r] = best
def is_lyndon(w):
    return all(wkey(w) < wkey(w[i:] + w[:i]) for i in range(1, len(w)))
assert all(is_lyndon(w) for w in lyn.values())

def kostant(beta):
    out = []
    def rec(rem, start, acc):
        if not any(rem):
            out.append(tuple(acc)); return
        for ri in range(start, len(roots)):
            r = roots[ri]
            if all(r[j] <= rem[j] for j in range(n)):
                acc.append(ri); rec(tuple(rem[j] - r[j] for j in range(n)), ri, acc); acc.pop()
    rec(tuple(beta), 0, [])
    return out

def kr(pi):
    cnt = Counter(pi)
    blocks = sorted(((lyn[roots[ri]], m) for ri, m in cnt.items()), key=lambda wm: wkey(wm[0]), reverse=True)
    word = tuple(x for w, m in blocks for _ in range(m) for x in w)
    lw = tuple(x for w, m in blocks for x in w for _ in range(m))
    return word, lw

# ----------------------------------------------------------------------------------- minuscule paths, labels
def pair(k, g, i):
    return (1 if i == k else 0) - sum(g[j] * C[j][i - 1] for j in range(n))
def path(k, gamma):
    g = [0] * n; w = []
    while tuple(g) != tuple(gamma):
        for i in range(1, n + 1):
            if g[i - 1] < gamma[i - 1] and pair(k, g, i) == 1:
                g[i - 1] += 1; w.append(i); break
        else:
            raise RuntimeError("no path")
    return tuple(w)
labels = []
for g1 in case.V1.gammas:
    for g2 in case.V2.gammas:
        beta = tuple(case.nu[j] - g1[j] - g2[j] for j in range(n))
        if min(beta) < 0: continue
        for pi in kostant(beta):
            labels.append((g1, g2, beta, pi))
log(name, "alphabet", alpha, "labels", len(labels))

# ----------------------------------------------------------------------------------- independent check of good words
P = 1000003
vv = random.Random(5).randrange(2, P - 1)
def words_of(beta):
    letters = [i + 1 for i in range(n) for _ in range(beta[i])]
    return sorted(set(itertools.permutations(letters)), key=wkey, reverse=True)
def form_num(u, w):
    # sum over colour-preserving bijections u -> w of v^{-e}, e = sum over inverted pairs of (alpha_x, alpha_y)
    tot = 0
    L = len(u)
    pos = {}
    for c in set(u):
        pos[c] = ([p for p in range(L) if u[p] == c], [p for p in range(L) if w[p] == c])
    cols = sorted(pos)
    for combo in itertools.product(*[itertools.permutations(pos[c][1]) for c in cols]):
        tp = [0] * L
        for c, perm in zip(cols, combo):
            for a, b in zip(pos[c][0], perm):
                tp[a] = b
        e = 0
        for a in range(L):
            for b in range(a + 1, L):
                if tp[a] > tp[b]:
                    x, y = u[a], u[b]
                    e += 2 if x == y else (-1 if C[x - 1][y - 1] == -1 else 0)
        tot = (tot + pow(vv, (-e) % (P - 1), P)) % P
    return tot
def good_words(beta):
    W = words_of(beta)
    rnk_target = len(kostant(beta))
    rows = []
    rng = random.Random(1)
    cand = list(W); rng.shuffle(cand)
    M = []
    for u in cand:
        row = [form_num(u, w) for w in W]
        M2 = M + [row]
        if rank_mod(M2) > len(M):
            M = M2
        if len(M) == rnk_target:
            break
    # pivot columns, columns in decreasing lex order
    A = [r[:] for r in M]
    piv = []
    rr = 0
    for cidx in range(len(W)):
        p_ = next((i for i in range(rr, len(A)) if A[i][cidx] % P), None)
        if p_ is None: continue
        A[rr], A[p_] = A[p_], A[rr]
        inv = pow(A[rr][cidx], P - 2, P)
        A[rr] = [x * inv % P for x in A[rr]]
        for i in range(len(A)):
            if i != rr and A[i][cidx]:
                f = A[i][cidx]
                A[i] = [(x - f * y) % P for x, y in zip(A[i], A[rr])]
        piv.append(W[cidx]); rr += 1
        if rr == len(A): break
    return set(piv), len(M)
def rank_mod(M):
    A = [r[:] for r in M]; rr = 0
    for cidx in range(len(A[0])):
        p_ = next((i for i in range(rr, len(A)) if A[i][cidx] % P), None)
        if p_ is None: continue
        A[rr], A[p_] = A[p_], A[rr]
        inv = pow(A[rr][cidx], P - 2, P)
        A[rr] = [x * inv % P for x in A[rr]]
        for i in range(rr + 1, len(A)):
            if A[i][cidx]:
                f = A[i][cidx]; A[i] = [(x - f * y) % P for x, y in zip(A[i], A[rr])]
        rr += 1
        if rr == len(A): break
    return rr
if "--nogood" not in sys.argv:
    betas = sorted(set(l[2] for l in labels), key=sum)
    bad = 0
    for beta in betas:
        if sum(beta) == 0: continue
        if len(words_of(beta)) > 4000 and "--allgood" not in sys.argv:
            continue
        gw, rk = good_words(beta)
        krw = set(kr(pi)[0] for pi in kostant(beta))
        if gw != krw or rk != len(krw):
            bad += 1; log("GOOD-WORD MISMATCH beta", beta, "rank", rk, "P", len(krw))
    log("good words = KR words checked for %d degrees beta (words <= 4000 unless --allgood); mismatches %d" % (
        sum(1 for b in betas if sum(b) and (len(words_of(b)) <= 4000 or "--allgood" in sys.argv)), bad))

# ----------------------------------------------------------------------------------- leading states and the order
def lead_state(lab):
    g1, g2, beta, pi = lab
    return kr(pi)[1] + (case.reds[0],) + path(case.k, g1) + (case.reds[1],) + path(case.ks, g2)
def order_key(lab):
    g1, g2, beta, pi = lab
    return (sum(g2), g2, sum(g1), g1, tuple(-x for x in wkey(kr(pi)[0])))
labels.sort(key=order_key)
leads = [lead_state(l) for l in labels]

# ----------------------------------------------------------------------------------- family, Gram, decomposition
fam, kind = load_family(case, fampath)
assert all(all(set(r) == {0} for r in b.values()) for b in fam), "integral family expected"
famst = sorted(set(s for b in fam for s in b))
fi = {s: i for i, s in enumerate(famst)}
Mfam = np.zeros((len(fam), len(famst)), dtype=np.int64)
for T, b in enumerate(fam):
    for s, r in b.items():
        Mfam[T, fi[s]] = r[0]
G = Gram(case, maxdeg=12)
G.OFF = -24                                   # instance override: exponents below -22 never occur here (asserted)
OFF, D = G.OFF, G.maxdeg
nE = D - OFF + 1
def ser(s, t):
    return np.array(G.series(s, t), dtype=np.int64)
Cp = np.zeros((len(fam), len(fam), nE), dtype=np.int64)
for i, s in enumerate(famst):
    row = np.array([ser(s, t) for t in famst], dtype=np.int64)       # (states, nE)
    contrib = Mfam @ row                                               # (classes, nE): <m_s, b_U>
    for T in np.nonzero(Mfam[:, i])[0]:
        Cp[T] += Mfam[T, i] * contrib
log("family Gram: %d states, %d classes" % (len(famst), len(fam)))
# checks of the family: [q^{<=0}] C' = I, symmetric
assert not Cp[:, :, :(0 - OFF)].any(), "negative degrees in C'"
assert (Cp[:, :, -OFF] == np.eye(len(fam), dtype=np.int64)).all(), "[q^0]C' != I"
assert (Cp == Cp.transpose(1, 0, 2)).all()
log("family: [q^<0]C' = 0, [q^0]C' = I, symmetric (degrees <= %d)" % D)

used = set()
res = Counter()
newmap = {}
nshift = 0
for li, (lab, s) in enumerate(zip(labels, leads)):
    g = np.zeros((len(fam), nE), dtype=np.int64)
    gs = np.array([ser(s, t) for t in famst], dtype=np.int64)          # (states, nE)
    g = Mfam @ gs
    # lowest exponent of G_ss bounds the shifts: K = -lowest/2
    sss = ser(s, s)
    low = next(e for e in range(OFF, D + 1) if sss[e - OFF])
    K = max(0, -low // 2)
    assert K <= 4 and D >= 2 * K + 2
    nshift += K > 0
    # c_e = g_e - sum_{k>=1} C'_k c_{e-k}, e = -K .. K + 2
    c = {}
    for e in range(-K, K + 3):
        v = g[:, e - OFF].copy()
        for k in range(1, e + K + 1):
            if (e - k) in c:
                v -= Cp[:, :, k - OFF] @ c[e - k]
        c[e] = v
    assert not g[:, :(-K - OFF)].any(), "pairing below -K"
    for e in range(1, K + 1):
        assert (c[e] == c[-e]).all(), "not palindromic"
    assert not c[K + 1].any() and not c[K + 2].any(), "decomposition not finite at K"
    assert min(int(c[e].min()) for e in c) >= 0
    supp = sorted(set(int(T) for e in c for T in np.nonzero(c[e])[0]))
    newT = [T for T in supp if T not in used]
    if len(newT) == 1 and all(int(c[e][newT[0]]) == (1 if e == 0 else 0) for e in c):
        res["ok"] += 1
        used.add(newT[0]); newmap[li] = newT[0]
    else:
        res["FAIL"] += 1
        if res["FAIL"] <= 10:
            log("FAIL label", lab, case.fmt(s), "new", newT, {T: {e: int(c[e][T]) for e in c if c[e][T]} for T in newT[:4]})
        for T in newT: used.add(T)
log("UNIT-TRIANGULARITY %s alphabet %s: %s; classes reached %d of %d; leading states with shifted summands %d" % (
    name, alpha, dict(res), len(used), len(fam), nshift))
json.dump({"alphabet": alpha, "result": dict(res), "map": {str(k): v for k, v in newmap.items()}},
          open(os.path.join(HERE, "R29_data/lead_%s_%s.json" % (name, ordspec.replace(",", ""))), "w"))
