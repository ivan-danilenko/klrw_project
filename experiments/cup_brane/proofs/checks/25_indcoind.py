"""
25 -- checks of the ingredients of Lemma 25.2 (induction with a strand added at the far LEFT = coinduction with the strand
added at the far RIGHT, for KLRW algebras with any red strands), in the klrw implementation at parameters 1 and at random
parameters.

    sage -python 25_indcoind.py CT_TYPE CT_RANK "STRANDS" COLOUR [--samples N] [--seed S]
    e.g. sage -python 25_indcoind.py A 3 "W2 2 1 3 2 W2" 2

Notation (25_selfduality.md s2): n strands; e_L = states whose leftmost strand is black of colour i, e_R = states whose
rightmost strand is black of colour i; B = the algebra of the other n-1 strands (tensor the dot y of the extra strand);
iota_R(b) = b on the first n-1 positions (extra strand vertical at the far right), iota_L(b) = b on positions 2..n (extra
strand at the far left).  For a basis element x^a psi_w of e_R A e_L (klrw normal form, dots at the left), let
end(w) = final position of the strand that starts at position n.  M_rest = span{x^a psi_w : end(w) != 1}.
Checks:
 (c1) M_rest is a B-sub-bimodule: for random basis elements z of M_rest and random generators g of B (dots, crossings,
      also non-reduced products), every term of iota_R(g) z and of z iota_L(g) has end != 1;
 (c2) triangularity of the Gram matrix: for every state s and positions q < p of colour-i strands of s,
      rho_p lambda_q lies in M_rest  (rho_p: the far-right strand moves to position p; lambda_q: the strand at q moves to
      position 1); rho_p lambda_p = theta (word identity, no check needed);
 (c3) (not needed by the proof; recorded) is phi = id on generators, i.e. theta iota_L(g) - iota_R(g) theta in M_rest?
All products are klrw products over Q with polynomial parameters; "end" is read off the klrw basis braids.
"""
import os
import sys
import time
import random
import itertools

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from alg import Alg  # noqa: E402
from sage.all import QQ  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


CT = [sys.argv[1], int(sys.argv[2])]
TOKS = sys.argv[3].split()
I = sys.argv[4]
ARGS = sys.argv[5:]
NS = int(ARGS[ARGS.index("--samples") + 1]) if "--samples" in ARGS else 300
rng = random.Random(int(ARGS[ARGS.index("--seed") + 1]) if "--seed" in ARGS else 1)
A = Alg(CT, " ".join(TOKS), base=QQ)
K, D = A.K, A.D
n = len(TOKS)
reds = [t for t in TOKS if t.startswith("W")]
STATES = sorted(set(" ".join(p) for p in itertools.permutations(TOKS) if [q for q in p if q.startswith("W")] == reds))
EL = [s for s in STATES if s.split()[0] == I]
ER = [s for s in STATES if s.split()[-1] == I]
log("%s %s, strands %s, colour %s: %d states, |e_L| = %d, |e_R| = %d" % (CT[0], CT[1], TOKS, I, len(STATES), len(EL),
                                                                     len(ER)))


def W(s, letters):
    return A.word(s, tuple(letters)) if len(letters) else A.e(s)


def seqs(st):
    return " ".join(str(v) for v in st).replace("V", "")


def endpos(b):
    """final position (0-based) of the strand starting at the last position of the left state"""
    pos = list(range(n))           # pos[j] = label of the strand now at position j
    for i in b.word():
        pos[i - 1], pos[i] = pos[i], pos[i - 1]
    return pos.index(n - 1)


def terms_end(z):
    """set of end positions over the non-zero terms of z (assumed in e_R A e_L)"""
    out = set()
    if z is None:
        return out
    for b, poly in z:
        if not poly.is_zero():
            out.add(endpos(b))
    return out


def rand_basis(s, t, dots=True):
    bs = list(K.KLRWBraid.braids_by_states(A.state(s), A.state(t)))
    b = rng.choice(bs)
    p = D.one()
    if dots:
        st = A.state(s)
        for pos in range(n):
            if not TOKS[0].startswith("W") or True:
                if not str(st[pos]).startswith("W") and rng.random() < 0.25:
                    p *= D.dot_variable(st[pos], st.index_among_same_color(pos)).monomial
    return K.term(b, p)


def gen_R(tp, kind):
    """a generator of B embedded by iota_R at the state tp + [I]: ('dot', pos) or ('x', letter) (letters 1..n-2)"""
    s = tp + " " + I
    return A.dot(s, kind[1]) if kind[0] == "dot" else A.word(s, (kind[1],))


def gen_L(tp, kind):
    s = I + " " + tp
    return A.dot(s, kind[1] + 1) if kind[0] == "dot" else A.word(s, (kind[1] + 1,))


def bstates():
    toks = TOKS[:]
    toks.remove(I)
    return sorted(set(" ".join(p) for p in itertools.permutations(toks) if [q for q in p if q.startswith("W")] == reds))


BST = bstates()


def gens(tp):
    """generators of B at the B-state tp: dots on black strands (positions 1..n-1) and the dot y (position n for iota_R,
    1 for iota_L; encoded as ('y',)), crossings of non-red pairs (letters 1..n-2)"""
    toks = tp.split()
    out = [("dot", p + 1) for p, t in enumerate(toks) if not t.startswith("W")]
    out += [("x", p + 1) for p in range(len(toks) - 1) if not (toks[p].startswith("W") and toks[p + 1].startswith("W"))]
    return out


# (c1) closure of M_rest
bad1 = 0
tested1 = 0
t1 = time.time()
for k in range(NS):
    s = rng.choice(ER)
    t = rng.choice(EL)
    z = rand_basis(s, t)
    if not z or endpos(next(iter(z))[0]) == 0:
        continue
    tp_left = " ".join(s.split()[:-1])
    tp_right = " ".join(t.split()[1:])
    side = rng.random() < 0.5
    tp = tp_left if side else tp_right
    g = rng.choice(gens(tp) + [("y",)])
    if side:
        # iota_R(g) acting on the left: g must END at the B-state tp_left; build g starting at tp' with g: tp' -> tp
        if g[0] == "y":
            x = A.dot(tp + " " + I, n)
        elif g[0] == "dot":
            x = gen_R(tp, g)
        else:
            # the crossing read from the state tp' = tp with the letter applied, so that it ends at tp
            toks = tp.split()
            toks[g[1] - 1], toks[g[1]] = toks[g[1]], toks[g[1] - 1]
            x = gen_R(" ".join(toks), g)
        y = x * z
    else:
        if g[0] == "y":
            x = A.dot(I + " " + tp, 1)
        else:
            x = gen_L(tp, g)
        y = z * x
    tested1 += 1
    if tested1 % 40 == 0:
        K.product_on_basis.clear_cache()
        K.right_base_action._act_on_bases_.clear_cache()
    if 0 in terms_end(y):
        bad1 += 1
        log("  (c1) FAIL: z from %s to %s, %s g = %s" % (s, t, "iota_R(g) z" if side else "z iota_L(g)", g))
log("(c1) M_rest closed under iota_R(B) on the left and iota_L(B) on the right: %d products tested, %d failures (%.1fs)" % (
    tested1, bad1, time.time() - t1))

# (c2) Gram triangularity
bad2 = tested2 = 0
for s in STATES:
    toks = s.split()
    ps = [p for p, t in enumerate(toks) if t == I]
    for p in ps:
        for q in ps:
            if q >= p:
                continue
            sp = toks[:p] + toks[p + 1:] + [I]
            rho = W(" ".join(sp), range(n - 1, p, -1))    # 1-based letters n-1, ..., p+1: strand n -> p+1
            lam = W(s, range(q, 0, -1))                    # letters q, ..., 1: strand q+1 -> 1
            z = rho * lam
            tested2 += 1
            if 0 in terms_end(z):
                bad2 += 1
                log("  (c2) FAIL at s = %s, p = %d, q = %d" % (s, p + 1, q + 1))
log("(c2) rho_p lambda_q in M_rest for all q < p: %d pairs (all states), %d failures" % (tested2, bad2))

# (c3) phi = id on generators?
bad3 = tested3 = 0
for tp in BST:
    th_s = tp + " " + I
    theta = A.word(th_s, tuple(range(n - 1, 0, -1)))
    for g in gens(tp) + [("y",)]:
        if g[0] == "x":
            toks = tp.split()
            toks[g[1] - 1], toks[g[1]] = toks[g[1]], toks[g[1] - 1]
            src = " ".join(toks)
            left = A.word(src + " " + I, (g[1],)) * A.word(tp + " " + I, tuple(range(n - 1, 0, -1)))
            right = A.word(src + " " + I, tuple(range(n - 1, 0, -1))) * A.word(I + " " + src, (g[1] + 1,))
        elif g[0] == "dot":
            left = A.dot(th_s, g[1]) * theta
            right = theta * A.dot(I + " " + tp, g[1] + 1)
        else:
            left = A.dot(th_s, n) * theta
            right = theta * A.dot(I + " " + tp, 1)
        diff = left - right
        tested3 += 1
        if 0 in terms_end(diff):
            bad3 += 1
log("(c3) theta iota_L(g) = iota_R(g) theta mod M_rest (phi = id) on %d generators: %d failures" % (tested3, bad3))
log("RESULT c1 %d/%d c2 %d/%d c3 %d/%d (failures/tested)" % (bad1, tested1, bad2, tested2, bad3, tested3))
