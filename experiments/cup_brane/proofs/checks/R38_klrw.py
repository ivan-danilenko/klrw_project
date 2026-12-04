"""
R38 -- element-level checks through klrw (ground truth for products), no polynomial representation in the identities:

 (K1) push-pull elements Phi_D = g_s psi_d psi_{w^t} g_t of double cosets WITH same-colour inversions between random
      states (not whole, any delta): Phi_D != 0 in A (38 Prop. 38.7); and the operator of klrw's expansion of Phi_D equals
      the referee's operator of the generator sequence (R38_lib) at a random point and random parameter values.
 (K2) 38 Lemma 38.10 (separated squares): s = A.B, u1 = A'.B, u2 = A.B', v = A'.B' with no run of any of the four
      states containing the positions c-1, c; a: A -> A', b: B -> B' run-minimal (random):
          Phi_{s->u1} Phi_{u1->v} == Phi_{a+b} == Phi_{s->u2} Phi_{u2->v}     exactly in A over Q[params^{+-1}].
      Controls: (c1) Phi_{u1->v} with psi_{w^v} omitted (where it is not the identity); (c2) Phi_{a+b'} for another
      b' (must differ).
klrw with invertible parameters (glue/patches.py installed at runtime), elements built one generator at a time.

    sage -python R38_klrw.py CASE K1 K2 [--seed S]
"""
import os
import sys
import time
import random
from fractions import Fraction
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "glue"))
import patches  # noqa: E402
patches.install()
import R38_lib as L  # noqa: E402
from alg import Alg  # noqa: E402
from sage.all import QQ  # noqa: E402
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


class KL:
    def __init__(self, cs, s):
        self.cs = cs
        self.A = Alg([cs.typ, cs.n], L.text(s), base=QQ, invertible=True)
        self.names = [str(g) for g in self.A.D.gens()]

    def element(self, s, sc_r, gens):
        """sc_r: dict colour -> exponent of r_c; gens as in R38_lib"""
        A = self.A
        el = A.e(L.text(s))
        for c, e in sc_r.items():
            if e:
                el = (A.r(c) ** e) * el
        cur = s
        for g in gens:
            if g[0] == "x":
                el = el * A.dot(L.text(cur), g[1] + 1)
            else:
                el = el * A.x(L.text(cur), g[1] + 1)
                cur = L.apply_word(cur, [g[1]])
        return el, cur

    def idem(self, s):
        sc = {}
        gens = []
        for (c, p0, ln) in L.runs(s):
            if ln < 2:
                continue
            sc[c] = sc.get(c, 0) - ln * (ln - 1) // 2
            for i in range(ln - 1):
                gens += [("x", p0 + i)] * (ln - 1 - i)
            rev = list(range(len(s)))
            for i in range(ln):
                rev[p0 + i] = p0 + ln - 1 - i
            gens += [("psi", j) for j in L.bubble_word(rev)]
        return sc, gens

    def pushpull(self, s, t, d, omit_w=False, word_d=None):
        sc1, g1 = self.idem(s)
        sc2, g2 = self.idem(t)
        wd = L.bubble_word(d) if word_d is None else word_d
        gens = g1 + [("psi", j) for j in wd]
        if not omit_w:
            gens += [("psi", j) for j in L.bubble_word(L.block_reversal(s, t, d))]
        gens += g2
        sc = dict(sc1)
        for c, e in sc2.items():
            sc[c] = sc.get(c, 0) + e
        el, cur = self.element(s, sc, gens)
        assert cur == t
        return el, sc, gens

    def expansion_op(self, s, el, P, par):
        cnt = Counter()
        dpos = {}
        for p, a in enumerate(s):
            if a > 0:
                cnt[a] += 1
                dpos["x_%d_%d" % (a, cnt[a])] = p
        tot = {}
        for b, poly in el:
            word = [i - 1 for i in b.word()]
            for exp, cf in poly.dict().items():
                sc = Fraction(int(QQ(cf).numerator()), int(QQ(cf).denominator()))
                dg = []
                for nm, e in zip(self.names, exp):
                    if not e:
                        continue
                    if nm.startswith("x_"):
                        dg += [("x", dpos[nm])] * int(e)
                    elif nm.startswith("r_"):
                        sc *= par.r[int(nm[2:])] ** int(e)
                    elif nm.startswith("u_"):
                        sc *= par.u[int(nm[2:])] ** int(e)
                    else:
                        a, c = nm[2:].split("_")
                        sc *= par.t[(int(a), int(c))] ** int(e)
                op = L.op_at(s, dg + [("psi", j) for j in word], P, par, sc)
                for k, v in op.items():
                    tot[k] = tot.get(k, 0) + v
        return {k: v for k, v in tot.items() if v}


def rand_state(cs, rnd):
    letters = []
    for c, m in sorted(cs.content.items()):
        letters += [c] * m
    letters += [0, 0]
    rnd.shuffle(letters)
    rp = [p for p, a in enumerate(letters) if a == 0]
    letters[rp[0]], letters[rp[1]] = cs.reds
    return tuple(letters)


def straddles(s, c):
    return c > 0 and c < len(s) and s[c - 1] > 0 and s[c - 1] == s[c]


def rand_segment_bij(seg, rnd):
    """a random colour-preserving bijection of the segment seg onto a random rearrangement seg' (reds in order)"""
    tgt = list(seg)
    rnd.shuffle(tgt)
    # reds keep their relative order
    rpos = [i for i, a in enumerate(tgt) if a < 0]
    reds = [a for a in seg if a < 0]
    for i, a in zip(rpos, reds):
        tgt[i] = a
    tgt = tuple(tgt)
    bij = list(L.bijections(seg, tgt))
    w = rnd.choice(bij)
    return tgt, L.run_minimal_of(seg, tgt, w)


def main():
    name, K1, K2 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 3838
    rnd = random.Random(seed)
    cs = L.case(name)
    s0 = rand_state(cs, rnd)
    K = KL(cs, s0)
    st = Counter()
    # ---------------------------------------------------------------- (K1)
    n1 = 0
    tries = 0
    while n1 < K1 and tries < 200 * max(K1, 1):
        tries += 1
        s, t = rand_state(cs, rnd), rand_state(cs, rnd)
        cos = [D for D in L.double_cosets(cs.adj, s, t) if L.ncc(s, D["d"]) > 0 and L.length(D["d"]) <= 14]
        if not cos:
            continue
        D = rnd.choice(cos)
        n1 += 1
        el, sc, gens = K.pushpull(s, t, D["d"])
        nz = (el != 0)
        st["(K1) Phi_D with ncc > 0 non-zero in A: %s" % ("yes" if nz else "NO")] += 1
        st["(K1) cosets with delta %s" % ("<= 0" if D["delta"] <= 0 else D["delta"] if D["delta"] <= 3 else ">= 4")] += 1
        par = L.Params(cs, rnd)
        P = L.rand_point(len(s), rnd)
        scal = Fraction(1)
        for c, e in sc.items():
            scal *= par.r[c] ** e
        mine = L.op_at(s, gens, P, par, scal)
        ref = K.expansion_op(s, el, P, par)
        st["(K1) operator of klrw's expansion = own operator: %s" % ("yes" if mine == ref else "NO")] += 1
        if n1 % 10 == 0:
            log("(K1) %d" % n1)
    # ---------------------------------------------------------------- (K2)
    n2 = 0
    tries = 0
    while n2 < K2 and tries < 500 * max(K2, 1):
        tries += 1
        s = rand_state(cs, rnd)
        cuts = [c for c in range(2, len(s) - 1) if not straddles(s, c)]
        if not cuts:
            continue
        c = rnd.choice(cuts)
        A_, B_ = s[:c], s[c:]
        A2, a = rand_segment_bij(A_, rnd)
        B2, b = rand_segment_bij(B_, rnd)
        u1, u2, v = A2 + B_, A_ + B2, A2 + B2
        if any(straddles(x, c) for x in (u1, u2, v)):
            continue
        if all(a[p] == p for p in range(len(a))) or all(b[p] == p for p in range(len(b))):
            continue
        if L.length(a) + L.length(b) > 12:
            continue
        n2 += 1
        aid = tuple(list(a) + [c + p for p in range(len(B_))])
        idb = tuple(list(range(c)) + [c + q for q in b])
        ab = tuple(list(a) + [c + q for q in b])
        assert L.run_minimal_of(s, v, ab) == ab
        P1, _, _ = K.pushpull(s, u1, aid)
        Q1, _, _ = K.pushpull(u1, v, idb)
        P2, _, _ = K.pushpull(s, u2, idb)
        Q2, _, _ = K.pushpull(u2, v, aid)
        R_, _, _ = K.pushpull(s, v, ab)
        lhs1, lhs2 = P1 * Q1, P2 * Q2
        st["(K2) Phi_{s->u1} Phi_{u1->v} = Phi_{a+b}: %s" % ("yes" if lhs1 == R_ else "NO")] += 1
        st["(K2) Phi_{s->u2} Phi_{u2->v} = Phi_{a+b}: %s" % ("yes" if lhs2 == R_ else "NO")] += 1
        st["(K2) Phi_{a+b} != 0: %s" % ("yes" if R_ != 0 else "NO")] += 1
        st["(K2) squares with a same-colour inversion in a or b"] += (L.ncc(A_, a) + L.ncc(B_, b) > 0)
        if L.block_reversal(u1, v, idb) != tuple(range(len(v))):
            Q1w, _, _ = K.pushpull(u1, v, idb, omit_w=True)
            st["(K2) control (c1) psi_w omitted: %s" % ("detected" if P1 * Q1w != R_ else "not detected")] += 1
        # (c2) another b'
        for _ in range(10):
            B3, b3 = rand_segment_bij(B_, rnd)
            if B3 == B2 and b3 != b:
                ab3 = tuple(list(a) + [c + q for q in b3])
                R3, _, _ = K.pushpull(s, v, ab3)
                st["(K2) control (c2) another b': %s" % ("detected" if R3 != lhs1 else "not detected")] += 1
                break
        if n2 % 10 == 0:
            log("(K2) %d" % n2)
    log("RESULT %s" % name)
    for k, v in sorted(st.items()):
        print("   %s: %d" % (k, v))


if __name__ == "__main__":
    main()
