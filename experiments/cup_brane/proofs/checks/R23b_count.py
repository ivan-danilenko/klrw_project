"""
R23b (referee of 23 round 2) -- independent recomputation of the count formula of 23 section 10:
    #types = dim (U(n^-) (x) V(omega) (x) V(omega^*))_0 = sum_{nu in wt V(omega), nu' in wt V(omega^*)} P(nu + nu'),
with sage's root-system tools: positive roots from sage's RootSystem(...).root_lattice(), weights of the minuscule
representations as the Weyl orbit of the fundamental weight in sage's weight lattice (simple reflections), converted to
simple-root coordinates with sage's Cartan matrix; own Kostant partition function (box dynamic programme).
Cross-check of the weights: the orbit size equals sage's WeylCharacterRing degree of the fundamental representation.

    sage -python R23b_count.py

Also, to locate 21 section 7.4's "49 vs 34" for sl_4 omega_2:
  (a) the Crawley-Boevey count dim U^-(g')_delta, g' = affine D_4 (sl_4 with the two framing vertices attached to node 2):
      Kostant partition function of affine D_4 at delta (real roots <= delta, plus delta itself with multiplicity 4);
  (b) 2 dim(U^- (x) V(w) (x) V(w*))_0 - dim(U^- (x) V(w + w*))_0, the count for the algebra in which the two framing
      strands may occur in either order (heuristic: U^-(g')_{(1,1,*)} = U^- (x) [2 V(w)(x)V(w*) - V(w+w*)]).
"""
import sys
import itertools
from sage.all import RootSystem, WeylCharacterRing, CartanMatrix, matrix, QQ, vector


def P_table(pos, target):
    """Kostant partition function on the box [0, target] (dict tuple -> count), pos = list of positive roots (tuples)"""
    ranges = [range(t + 1) for t in target]
    box = list(itertools.product(*ranges))
    f = {b: 0 for b in box}
    f[tuple(0 for _ in target)] = 1
    for r in pos:
        if any(x > t for x, t in zip(r, target)):
            continue
        # unbounded knapsack: process in increasing order
        for b in box:
            prev = tuple(x - y for x, y in zip(b, r))
            if all(x >= 0 for x in prev):
                f[b] += f[prev]
    return f


def setup(ct):
    Rl = RootSystem(ct).root_lattice()
    I = list(Rl.index_set())
    pos = [tuple(int(r.coefficient(i)) for i in I) for r in Rl.positive_roots()]
    C = CartanMatrix(ct)
    Wl = RootSystem(ct).weight_lattice()
    return I, pos, matrix(QQ, C), Wl


def orbit_rootcoords(ct, k, I, C, Wl):
    """weights of V(omega_k) (minuscule: the W-orbit), as omega_k - mu in simple-root coordinates"""
    w0 = Wl.fundamental_weights()[k]
    seen = {w0}
    todo = [w0]
    while todo:
        x = todo.pop()
        for i in I:
            y = x.simple_reflection(i)
            if y not in seen:
                seen.add(y)
                todo.append(y)
    out = []
    Cinv = C.inverse()
    for x in seen:
        a = vector(QQ, [x.coefficient(i) for i in I])       # fundamental-weight coordinates
        c = Cinv.transpose() * a if False else Cinv * a      # simply laced: C symmetric
        out.append(tuple(c))
    return out


def count(name, ct, k, ks):
    I, pos, C, Wl = setup(ct)
    W1 = orbit_rootcoords(ct, k, I, C, Wl)
    W2 = orbit_rootcoords(ct, ks, I, C, Wl)
    deg1 = WeylCharacterRing(ct, style="coroots")(WeylCharacterRing(ct, style="coroots").fundamental_weights()[k]).degree()
    assert len(W1) == deg1, (name, len(W1), deg1)
    sums = [tuple(x + y for x, y in zip(a, b)) for a in W1 for b in W2]
    # nu + nu' in Q (integral) and >= 0
    good = [s for s in sums if all(x.denominator() == 1 and x >= 0 for x in s)]
    target = tuple(int(max(s[i] for s in good)) for i in range(len(I)))
    f = P_table(pos, target)
    tot = sum(f[tuple(int(x) for x in s)] for s in good)
    N = len([r for r in pos]) - len([r for r in pos if r[I.index(k)] == 0])   # dim G/P = #positive roots with alpha_k
    print("%-10s %s: |W.omega| = %d (= dim V, sage), #pos roots %d, dim G/P %d: sum P(nu+nu') = %d" % (
        name, ct, len(W1), len(pos), N, tot), flush=True)
    return tot


def count_module(ct, weights_rootcoords):
    I, pos, C, Wl = setup(ct)
    good = [s for s in weights_rootcoords if all(x.denominator() == 1 and x >= 0 for x in s)]
    target = tuple(int(max(s[i] for s in good)) for i in range(len(I)))
    f = P_table(pos, target)
    return sum(m * f[tuple(int(x) for x in s)] for s in good for m in [1])


if __name__ == "__main__":
    cases = [("sl_2 w1", "A1", 1, 1), ("sl_3 w1", "A2", 1, 2), ("sl_4 w1", "A3", 1, 3),
             ("sl_4 w2", "A3", 2, 2), ("sl_5 w2", "A4", 2, 3), ("sl_6 w2", "A5", 2, 4),
             ("D_4 w1", "D4", 1, 1), ("D_4 w3", "D4", 3, 3), ("D_4 w4", "D4", 4, 4), ("D_5 w1", "D5", 1, 1),
             ("sl_7 w2", "A6", 2, 5),
             ("sl_6 w3", "A5", 3, 3), ("D_5 w5", "D5", 5, 4), ("D_5 w4", "D5", 4, 5), ("sl_7 w3", "A6", 3, 4),
             ("D_6 w1", "D6", 1, 1), ("D_6 w6", "D6", 6, 6), ("E_6 w1", "E6", 1, 6), ("sl_8 w4", "A7", 4, 4)]
    if "--small" in sys.argv:
        cases = cases[:11]
    for name, ct, k, ks in cases:
        count(name, ct, k, ks)
    # ---- 49 vs 34 (sl_4 omega_2)
    # (b) V(2 omega_2) of sl_4 via sage's WeylCharacterRing weight multiplicities
    Wc = WeylCharacterRing("A3", style="coroots")
    fw = Wc.fundamental_weights()
    V = Wc(2 * fw[2])
    I, pos, C, Wl = setup("A3")
    L = Wc.space()
    cor = L.simple_coroots()
    Cq = matrix(QQ, C)
    tot = 0
    wts = []
    for mu, m in V.weight_multiplicities().items():
        a = vector(QQ, [mu.scalar(cor[i]) for i in I])
        c = Cq.inverse() * a
        # weight mu of V(2 omega_2): we need P(-mu) on U^-_{mu}, i.e. mu in -Q^+
        wts.append((tuple(-x for x in c), m))
    good = [(s, m) for s, m in wts if all(x.denominator() == 1 and x >= 0 for x in s)]
    target = tuple(int(max(s[i] for s, _ in good)) for i in range(3))
    f = P_table(pos, target)
    dV2 = sum(m * f[tuple(int(x) for x in s)] for s, m in good)
    c34 = count("sl_4 w2", "A3", 2, 2)
    print("sl_4 w2: dim(U^- (x) V(2w_2))_0 = %d (dim V(2w_2) = %d); 2*%d - %d = %d" % (dV2, V.degree(), c34, dV2, 2 * c34 - dV2),
          flush=True)
    # (a) affine D_4 Kostant partition function at delta: real positive roots <= delta are alpha, delta - alpha (alpha a
    # positive root of the finite D_4 on the nodes 1..4, centre 2 in sage's labelling of D4~), delta with multiplicity 4.
    If, posf, Cf, Wlf = setup("D4")          # finite D_4 nodes 1..4 (sage: 2 is the centre)
    # affine labels: node 0 attached to node 2; delta = alpha_0 + theta, theta = (1,2,1,1) in finite coordinates
    theta = (1, 2, 1, 1)
    real = [(0,) + r for r in posf] + [(1,) + tuple(t - x for t, x in zip(theta, r)) for r in posf]
    delta = (1,) + theta
    f = P_table(real, delta)
    print("affine D_4 (Crawley-Boevey quiver of sl_4 w2): %d real positive roots <= delta; partitions of delta into real "
          "roots %d; + 4 (delta itself, multiplicity 4) = %d" % (len(real), f[delta], f[delta] + 4), flush=True)
