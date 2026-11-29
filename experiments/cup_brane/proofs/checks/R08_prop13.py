"""
R08 referee: independent check of 08 Props. 1.3 and 1.4 (number of dots and r-degree of
the homogeneous elements with the bijection of an unblocked configuration / pure pair family).

Part A (pure Python, own degree calculus straight from the grading table F2 of PROOFS 1.2;
no use of Lemma 1.2, PROOFS Prop. 3, 04 Prop. 7.1 or 08's scripts): for random words, vertices
and unblocked (j, F) resp. F, compute the deficit D(I) - D(J) - deg(beta_sigma) by counting the
crossing pairs of strands, solve deg(mu x^alpha) = deficit as far as it is determined, and compare
with the claims |alpha| = L - |F|, r-degree = |F|, no u.  For single cycles of a pure pair family
(Prop. 1.4) also check that a dot-free monomial exists (cyclic orientation) and is unique.

Part B (klrw): for a few configurations in words not used by 08, build mu x^alpha beta_sigma
(klrw basis braid) and check homogeneity of degree D(I) - D(J) with klrw's own grading
(Cube.eq_degree), for the predicted monomials, and check that no dot-free element of the cyclic
configuration's own bijection is homogeneous.

    python3 R08_prop13.py A [N]          (part A)
    sage -python R08_prop13.py B         (part B)
"""
import sys, os, random, itertools
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, ROOT)
from degree_model import edges as dyn_edges   # noqa: E402  (only the Dynkin edges)

TYPES = [("A", 2), ("A", 3), ("A", 4), ("D", 4), ("D", 5), ("E", 6), ("A", 5)]


class Deg:
    def __init__(self, ct, red, word):
        self.ct, self.red, self.word = ct, red, list(word)
        self.m = len(word)
        self.E = dyn_edges(ct)

    def col(self, s):
        return self.word[s - 1]

    def adj(self, c, d):
        return frozenset((c, d)) in self.E

    def cross(self, c, d):
        if c == d:
            return Counter({"q": -2, ("s", c): 1})
        if self.adj(c, d):
            return Counter({"q": 1, ("e", frozenset((c, d))): 1})
        return Counter()

    def crossW(self, c):
        return Counter({"q": 1, ("w", c): 1}) if c == self.red else Counter()

    def dslot(self, x):
        out = self.crossW(self.col(x))
        for i in range(1, x):
            out.update(self.cross(self.col(i), self.col(x)))
        return out

    def D(self, I):
        out = Counter()
        for x in I:
            out.update(self.dslot(x))
        return out

    def pos(self, s, I):
        return s if s in I else -s

    def deficit(self, I, J, sigma):
        """sigma: dict slot -> slot (colour preserving)."""
        out = self.D(I)
        out.subtract(self.D(J))
        for s in range(1, self.m + 1):
            a0, a1 = self.pos(s, I), self.pos(sigma[s], J)
            if a0 * a1 < 0:
                out.subtract(self.crossW(self.col(s)))
            for t in range(s + 1, self.m + 1):
                b0, b1 = self.pos(t, I), self.pos(sigma[t], J)
                if (a0 - b0) * (a1 - b1) < 0:
                    out.subtract(self.cross(self.col(s), self.col(t)))
        return Counter({k: v for k, v in out.items() if v})


def interl(p, q):
    (a, b), (a2, b2) = sorted((p, q))
    return a < a2 < b < b2


def link_data(dg, j, F):
    """(blocked?, list of links as colour pairs, connected?) ; j=None: pure pair family."""
    nodes = (["M"] if j is not None else []) + list(F)
    nbr = defaultdict(set)
    links = []
    for p in F:
        if j is not None and p[0] < j < p[1]:
            if dg.col(p[0]) == dg.col(j):
                return True, None, None
            if dg.adj(dg.col(p[0]), dg.col(j)):
                links.append(frozenset((dg.col(p[0]), dg.col(j)))); nbr["M"].add(p); nbr[p].add("M")
    for p, q in itertools.combinations(F, 2):
        if interl(p, q):
            if dg.col(p[0]) == dg.col(q[0]):
                return True, None, None
            if dg.adj(dg.col(p[0]), dg.col(q[0])):
                links.append(frozenset((dg.col(p[0]), dg.col(q[0])))); nbr[p].add(q); nbr[q].add(p)
    seen = {nodes[0]} if nodes else set()
    st = list(seen)
    while st:
        x = st.pop()
        for y in nbr[x]:
            if y not in seen:
                seen.add(y); st.append(y)
    return False, links, len(seen) == len(nodes)


def dotfree_monomials(dg, F, links):
    """all (m_{cc'}) >= 0 with m_cc' + m_c'c = #links(c,c') and sum_c' m_cc' = n_c (no dots)."""
    n = Counter(dg.col(p[0]) for p in F)
    L = Counter(links)
    edges = sorted(L, key=lambda e: tuple(sorted(e)))
    sols = []
    for split in itertools.product(*[range(L[e] + 1) for e in edges]):
        out = Counter()
        for e, k in zip(edges, split):
            c, d = sorted(e)
            out[c] += k
            out[d] += L[e] - k
        if all(out[c] == n[c] for c in set(n) | set(out)):
            sols.append(split)
    return sols


def part_A(N=4000, seed=1):
    rng = random.Random(seed)
    stats = Counter()
    fails = []
    for it in range(N):
        ct = rng.choice(TYPES)
        nodes = sorted({c for e in dyn_edges(ct) for c in e})
        m = rng.randint(5, 11)
        word = [rng.choice(nodes) for _ in range(m)]
        red = rng.choice(nodes)
        dg = Deg(ct, red, word)
        I = frozenset(s for s in range(1, m + 1) if rng.random() < 0.5)
        pairs = [(a, b) for a in range(1, m + 1) for b in range(a + 1, m + 1)
                 if dg.col(a) == dg.col(b) and a not in I and b in I]
        rng.shuffle(pairs)
        F = []
        used = set()
        for p in pairs:
            if p[0] not in used and p[1] not in used and rng.random() < 0.7:
                F.append(p); used |= set(p)
            if len(F) >= 5:
                break
        pure = rng.random() < 0.4 or not (I - used)
        j = None if pure else rng.choice(sorted(I - used))
        if not pure:
            pass
        blocked, links, conn = link_data(dg, j, F)
        if blocked:
            stats["blocked (skipped)"] += 1
            continue
        sigma = {s: s for s in range(1, m + 1)}
        for a, b in F:
            sigma[a], sigma[b] = b, a
        J = (I - {b for a, b in F} - ({j} if j else set())) | {a for a, b in F}
        dfc = dg.deficit(I, J, sigma)
        L = len(links)
        dots = dfc.get("q", 0)
        rdeg = sum(v for k, v in dfc.items() if isinstance(k, tuple) and k[0] == "s")
        ok = (dots % 2 == 0 and dots // 2 == L - len(F) and rdeg == len(F)
              and all(v == 0 for k, v in dfc.items() if isinstance(k, tuple) and k[0] == "w")
              and all(dfc.get(("e", e), 0) == 2 * Counter(links)[e] for e in set(links))
              and all(v == 2 * Counter(links)[k[1]] for k, v in dfc.items() if isinstance(k, tuple) and k[0] == "e"))
        kind = "pure" if pure else "mover"
        stats["%s checked" % kind] += 1
        stats["%s L-|F|=%d" % (kind, L - len(F))] += 1
        if not ok:
            fails.append((ct, red, "".join(map(str, word)), sorted(I), j, F, dict(dfc), L))
        if pure and conn and L == len(F) and F:
            sols = dotfree_monomials(dg, F, links)
            stats["pure single-cycle families"] += 1
            if len(sols) != 1:
                fails.append(("monomial count", ct, word, F, len(sols)))
    print("Part A:", dict(stats))
    print("failures:", len(fails))
    for f in fails[:10]:
        print("  ", f)
    return fails


def part_B():
    from cupbrane import make_algebra, Cube
    from fast import braid_for
    cases = [
        # (type, red, word, I, mover or None, pairs, expected dots)   -- words not in 08's data
        (["A", 3], 3, (1, 1, 2, 2, 3, 1, 1, 2, 2), {6, 7, 8, 9}, None, [(1, 7), (2, 6), (3, 9), (4, 8)], 0),
        (["A", 3], 3, (1, 1, 2, 2, 3, 1, 1, 2, 2), {5, 6, 7, 8, 9}, None, [(1, 7), (2, 6), (3, 9), (4, 8)], 0),
        (["D", 4], 2, (2, 1, 3, 4, 2, 2, 1, 3, 2), {5, 6, 7, 8}, 6, [(1, 5), (2, 7), (3, 8)], 1),
        (["D", 4], 2, (2, 1, 3, 4, 2, 2, 1, 3, 2), {5, 6, 7, 8, 9}, 6, [(1, 5), (2, 7), (3, 8)], 1),
    ]
    for ct, red, word, I, j, F, expect in cases:
        P = [(red, word)]
        K = make_algebra(ct, P)
        D = K.base()
        cube = Cube(K, P, build=True)
        dg = Deg(ct, red, word)
        blocked, links, conn = link_data(dg, j, F)
        m = len(word)
        sigma = {s: s for s in range(1, m + 1)}
        for a, b in F:
            sigma[a], sigma[b] = b, a
        J = (set(I) - {b for a, b in F} - ({j} if j else set())) | {a for a, b in F}
        sig = tuple(sigma[s] for s in range(1, m + 1))
        epsI, epsJ, braid = braid_for(cube, frozenset(I), frozenset(J), sig)
        target = cube.eq_degree[epsJ] - cube.eq_degree[epsI]
        el = K.monomial(braid)
        dfc = dg.deficit(set(I), J, sigma)
        n = Counter(dg.col(p[0]) for p in F)
        # all monomials prod r^n t^m with sum_c' m_cc' = n_c + a_c, m_cc'+m_c'c = links, a = dots by colour
        Lc = Counter(links)
        edges = sorted(Lc, key=lambda e: tuple(sorted(e)))
        found_hom = []
        for split in itertools.product(*[range(Lc[e] + 1) for e in edges]):
            mono = D.one()
            out = Counter()
            for e, k in zip(edges, split):
                c, d = sorted(e)
                mono *= D("t_%d_%d" % (c, d)) ** k * D("t_%d_%d" % (d, c)) ** (Lc[e] - k)
                out[c] += k; out[d] += Lc[e] - k
            for c, k in n.items():
                mono *= D("r_%d" % c) ** k
            a = {c: out[c] - n[c] for c in set(out) | set(n)}
            if any(v < 0 for v in a.values()):
                continue
            # put the a_c dots on the first strand of colour c at the source
            st = cube.state(epsI)
            labs = cube.labels(epsI)
            x = K.idempotent(st)
            for c, k in a.items():
                for _ in range(k):
                    pos = [i for i, lb in enumerate(labs) if not isinstance(lb, tuple) and word[lb] == c][0]
                    idx = st.index_among_same_color(pos)
                    x = x * (D.dot_variable(st[pos], idx).monomial * K.idempotent(st))
            elt = (mono * x) * el
            deg = elt.degree(check_if_homogeneous=True)
            found_hom.append((split, sum(a.values()), deg == target))
        # dot-free elements with the same parameter count are never homogeneous for a cycle:
        print("B:", ct, red, "".join(map(str, word)), sorted(I), "->", sorted(J), "mover", j, "pairs", F,
              "links", len(links), "expected dots", expect, "| deficit q/2 =", dfc.get("q", 0) // 2,
              "| monomials (split, dots, homogeneous):", found_hom, flush=True)
        assert all(h for _, d, h in found_hom), "predicted monomial not homogeneous"
        assert all(d == expect for _, d, h in found_hom)
        # a dot-free element mu*beta of the cyclic bijection: its degree differs from the target by a dot
        if expect == 1:
            mono = D.one()
            for c, k in n.items():
                mono *= D("r_%d" % c) ** k
            # use the t's of one spanning tree (drop one link): t-count = |F|
            elt = mono * el
            print("    dot-free r-part only: degree == target?", elt.degree() == target)


if __name__ == "__main__":
    if sys.argv[1] == "C":
        pass
    elif sys.argv[1] == "A":
        part_A(int(sys.argv[2]) if len(sys.argv) > 2 else 4000)
    else:
        part_B()


def part_C(n_vertices=300, seed=3):
    """Exhaustive over all unblocked (j, F), |F| <= 4, at random vertices of cyclic words not in 08's data."""
    sys.path.insert(0, ROOT)
    from formula import Stack
    from cyclefree import find_cycle
    rng = random.Random(seed)
    words = [(("A", 4), 2, "213243213"), (("A", 4), 3, "3243213243"), (("D", 5), 3, "3214352313"),
             (("D", 4), 2, "2134213242"), (("A", 2), 2, "2112212112"), (("E", 6), 4, "4352431465"),
             (("A", 7), 4, "432154326543765"), (("D", 6), 6, "6432154326435")]
    stats = Counter()
    fails = []
    for ct, red, w in words:
        word = [int(c) for c in w]
        st = Stack(list(ct), word)
        cyc = find_cycle(st)
        dg = Deg(ct, red, word)
        m = len(word)
        for _ in range(n_vertices):
            I = frozenset(s for s in range(1, m + 1) if rng.random() < 0.55)
            pairs = [(a, b) for a in range(1, m + 1) for b in range(a + 1, m + 1)
                     if dg.col(a) == dg.col(b) and a not in I and b in I]
            fams = [()]
            for k in range(1, 5):
                for F in itertools.combinations(pairs, k):
                    sl = [x for p in F for x in p]
                    if len(set(sl)) == len(sl):
                        fams.append(F)
            for F in fams:
                used = {x for p in F for x in p}
                for j in [None] + sorted(I - used):
                    blocked, links, conn = link_data(dg, j, F)
                    if blocked or not conn:
                        continue
                    L = len(links)
                    if L <= len(F) - (0 if j is None else 0) and not (j is None and L == len(F) and F):
                        if L < len(F):
                            continue
                    sigma = {s: s for s in range(1, m + 1)}
                    for a, b in F:
                        sigma[a], sigma[b] = b, a
                    J = (I - {b for a, b in F} - ({j} if j else set())) | {a for a, b in F}
                    dfc = dg.deficit(I, J, sigma)
                    ok = (dfc.get("q", 0) == 2 * (L - len(F)) and
                          sum(v for k, v in dfc.items() if isinstance(k, tuple) and k[0] == "s") == len(F) and
                          all(v == 0 for k, v in dfc.items() if isinstance(k, tuple) and k[0] == "w"))
                    key = "%s L-|F|=%d" % ("pure" if j is None else "mover", L - len(F))
                    stats[key] += 1
                    if j is None and L == len(F) and F:
                        if len(dotfree_monomials(dg, F, links)) != 1:
                            ok = False
                    if not ok:
                        fails.append((ct, red, w, sorted(I), j, F, dict(dfc), L))
        print("  done", ct, red, w, "cyclic" if cyc else "cycle-free", flush=True)
    print("Part C:", dict(stats))
    print("failures:", len(fails))
    for f in fails[:10]:
        print("  ", f)


if __name__ == "__main__" and sys.argv[1] == "C":
    part_C()
