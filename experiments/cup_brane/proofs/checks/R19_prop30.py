"""
R19 -- 18 Prop. 3.0(b) (post-referee): for an (M2) word w = w'.m with one twin a of m,
    G(w) = diag(G'(x)1, 1(x)G') . Gamma_H,   Gamma_H = [[zeta, h_H], [0, 1]],
and (*) Phi_m = zeta F + h_H d_L - d_R h_H on C_R.  Own implementation of 06 Def. 6.2 (G for w, and G' (x) 1 from the
prefix pairs only) and of h_H from the TEXT of 18 Def. 3.0(ii) (hanging trees, connectors, eps_p, eps(I;T)).
Sanity: my G = 06_lib.G_formula_row; my h_H = 06_lib.step_formula_row (06's Conjecture H implementation).
Controls: h = -r_c Ehat only (forest terms dropped); every forest term with its sign flipped.
    sage -python R19_prop30.py TYPE RANK RED WORD
    sage -python R19_prop30.py search TYPE RANK LEN COUNT SEED      (random (M2) words with a pair linked to the root)
"""
import sys, os, importlib, itertools, random
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("06_lib")
from formula import perm_sign  # noqa
from degree_model import edges as dynkin_edges  # noqa


def pairs(word):
    m = len(word)
    return [(a, b) for a in range(1, m + 1) for b in range(a + 1, m + 1) if word[a - 1] == word[b - 1]]


def interlaced(p, q):
    (a, b), (a2, b2) = sorted((p, q))
    return a < a2 < b < b2


class Data:
    def __init__(self, ct, red, word):
        self.S = S = L.Setup(ct, red, word)
        self.word, self.m = tuple(word), len(word)
        self.E = dynkin_edges(ct)
        self.adj = lambda c1, c2: frozenset((c1, c2)) in self.E
        m = self.m
        same = [s for s in range(1, m) if word[s - 1] == word[m - 1]]
        assert len(same) == 1
        self.a = same[0]
        self.root = (self.a, m)
        self.allpairs = pairs(word)
        self.prefix = [p for p in self.allpairs if p != self.root]
        assert all(word.count(c) <= 2 for c in set(word)), "(M2)"
        self.c = lambda s: word[s - 1]

    def X(self, I, l):
        lab = self.S.labels(I)
        return self.S.dotvar(lab, list(lab).index(l) + 1)

    def linked(self, p, q):
        return interlaced(p, q) and self.adj(self.c(p[0]), self.c(q[0]))

    # ---------------- 06 Def 6.2, own implementation, pairs restricted to `use`
    def G_row(self, I, use):
        S, I = self.S, frozenset(I)
        avail = [p for p in use if p[0] not in I and p[1] in I]
        out = defaultdict(lambda: S.KLRW.zero())
        for k in range(len(avail) + 1):
            for F in itertools.combinations(avail, k):
                J = (I - {b for a, b in F}) | {a for a, b in F}
                img = {b: a for a, b in F}
                eps = perm_sign([img.get(s, s) for s in sorted(I)])
                coeff = S.D(eps)
                for a, b in F:
                    coeff *= -S.r(self.c(a))
                for p in use:
                    if p not in F and p[1] in I:
                        coeff *= self.X(I, p[0]) - self.X(I, p[1])
                for p, q in itertools.combinations(sorted(F), 2):
                    lo, hi = sorted((p, q))
                    if lo[0] < hi[0] < lo[1] < hi[1] and self.adj(self.c(lo[0]), self.c(hi[0])):
                        # Q_{c_lo c_hi}(x_{b_lo}, x_{a_hi})
                        coeff *= S.t(self.c(lo[1]), self.c(hi[0])) * self.X(I, lo[1]) + S.t(self.c(hi[0]), self.c(lo[1])) * self.X(I, hi[0])
                sigma = list(range(1, self.m + 1))
                for a, b in F:
                    sigma[a - 1], sigma[b - 1] = b, a
                out[frozenset(J)] += coeff * L.bracket(S, I, J, tuple(sigma))
        return {J: v for J, v in out.items() if not v.is_zero()}

    # ---------------- 18 Def 3.0(ii): h_H, own implementation
    def hanging_trees(self, I):
        avail = [p for p in self.prefix if p[0] not in I and p[1] in I]
        out = []
        for k in range(len(avail) + 1):
            for T in itertools.combinations(avail, k):
                nodes = [self.root] + list(T)
                edges = [(p, q) for p, q in itertools.combinations(nodes, 2) if self.linked(p, q)]
                # root-pair link: p linked to the root iff a_p < a < b_p, c_p ~ c   (= interlaced & adjacent, since b_p < m)
                if len(edges) != len(T):
                    continue
                # connected?
                seen, stack = {self.root}, [self.root]
                nb = defaultdict(list)
                for p, q in edges:
                    nb[p].append(q); nb[q].append(p)
                parent = {}
                while stack:
                    x = stack.pop()
                    for y in nb[x]:
                        if y not in seen:
                            seen.add(y); parent[y] = x; stack.append(y)
                if len(seen) != len(nodes):
                    continue
                out.append((T, parent))
        return out

    def connector(self, p, q):
        """slot of the parent q lying in (a_p, b_p)."""
        if q == self.root:
            return self.a
        if q[0] < p[0]:      # q < p : x_p = b_q
            return q[1]
        return q[0]          # p < q : x_p = a_q

    def h_H(self, I, forest=True, flip_forest=False):
        S, I, m, a = self.S, frozenset(I), self.m, self.a
        if m not in I or a in I:
            return {}
        out = defaultdict(lambda: S.KLRW.zero())
        for T, parent in self.hanging_trees(I):
            if T and not forest:
                continue
            img = {m: a}
            for p in T:
                img[p[1]] = p[0]
            J = frozenset(img.get(s, s) for s in I)
            eps = perm_sign([img.get(s, s) for s in sorted(I)])
            coeff = S.D(eps) * (-S.r(self.c(m)))
            for p in T:
                xp = self.connector(p, parent[p])
                ep = -1 if xp in I else 1
                coeff *= S.r(self.c(p[0])) * S.t(self.c(p[0]), self.c(xp)) * ep
            if T and flip_forest:
                coeff = -coeff
            sigma = list(range(1, m + 1))
            sigma[a - 1], sigma[m - 1] = m, a
            for p in T:
                sigma[p[0] - 1], sigma[p[1] - 1] = p[1], p[0]
            out[J] += coeff * L.bracket(S, I, J, tuple(sigma))
        return {J: v for J, v in out.items() if not v.is_zero()}


def add(S, *rows):
    acc = defaultdict(lambda: S.KLRW.zero())
    for c, row in rows:
        for K, v in row.items():
            acc[K] += c * v
    return {K: v for K, v in acc.items() if not v.is_zero()}


def comp(S, A, B, verts):
    out = {}
    for I in verts:
        acc = defaultdict(lambda: S.KLRW.zero())
        for J, x in A(I).items():
            for K, y in B(J).items():
                acc[K] += x * y
        out[I] = {K: v for K, v in acc.items() if not v.is_zero()}
    return out


def run(ct, red, word):
    Dt = Data(ct, red, word)
    S, m, a = Dt.S, Dt.m, Dt.a
    V = list(L.subsets(m))
    CR = [I for I in V if m in I]
    CL = [I for I in V if m not in I]
    linked_root = [p for p in Dt.prefix if Dt.linked(p, Dt.root)]
    maxT = max((len(T) for I in CR for T, _ in Dt.hanging_trees(I)), default=0)
    print("word %s (%s red %d): twin (a,m)=%s, prefix pairs %s, linked to root %s, largest hanging tree %d" % (
        "".join(map(str, word)), "".join(map(str, ct)), red, Dt.root, Dt.prefix, linked_root, maxT))
    res = {}
    # sanity: own G = 06_lib.G_formula_row
    res["own G(w) = 06_lib.G_formula_row"] = sum(1 for I in V if add(S, (1, Dt.G_row(I, Dt.allpairs)), (-1, L.G_formula_row(S, I))))
    # sanity: own h_H = 06_lib.step_formula_row (its C_R -> C_L block)
    res["own h_H = 06_lib.step_formula_row block"] = sum(
        1 for I in CR if add(S, (1, Dt.h_H(I)), (-1, {J: v for J, v in L.step_formula_row(S, I).items() if m not in J})))
    Gw = {I: Dt.G_row(I, Dt.allpairs) for I in V}
    Gp = {I: Dt.G_row(I, Dt.prefix) for I in V}       # = 1(x)G' on C_L, G'(x)1 on C_R
    hH = {I: Dt.h_H(I) for I in CR}
    # blocks of G(w)
    nb_L = sum(1 for I in CL if add(S, (1, Gw[I]), (-1, Gp[I])))
    nb_RR = 0
    for I in CR:
        zeta = Dt.X(I, a) - Dt.X(I, m)
        rr = {J: v for J, v in Gw[I].items() if m in J}
        if add(S, (1, rr), (-1, {J: zeta * v for J, v in Gp[I].items()})):
            nb_RR += 1
    res["block C_L: G(w) = 1(x)G'"] = nb_L
    res["block RR: G(w) = zeta (G'(x)1)"] = nb_RR

    def rl_defect(h):
        prod = comp(S, lambda I: Gp[I], lambda J: h.get(J, {}), CR)
        return sum(1 for I in CR if add(S, (1, {J: v for J, v in Gw[I].items() if m not in J}), (-1, prod[I])))
    res["block RL: G(w)_RL = (G'(x)1) h_H  [Prop 3.0(b)]"] = rl_defect(hH)
    # (*)
    D = {I: S.d(I) for I in V}
    dL = lambda I: D[I] if m not in I else {}
    dR = lambda I: {J: v for J, v in D[I].items() if m in J}
    Fm = lambda I: {J: v for J, v in D[I].items() if m not in J}

    def star_defect(h):
        hdL = comp(S, lambda I: h.get(I, {}), dL, CR)
        dRh = comp(S, dR, lambda J: h.get(J, {}), CR)
        nb = 0
        for I in CR:
            zeta = Dt.X(I, a) - Dt.X(I, m)
            lhs = {I - {m}: S.Phi(I, m)}
            rhs = add(S, (1, {J: zeta * v for J, v in Fm(I).items()}), (1, hdL[I]), (-1, dRh[I]))
            nb += bool(add(S, (1, lhs), (-1, rhs)))
        return nb
    res["(*) with h_H"] = star_defect(hH)
    if linked_root:
        h0 = {I: Dt.h_H(I, forest=False) for I in CR}
        hf = {I: Dt.h_H(I, flip_forest=True) for I in CR}
        res["CONTROL RL block with -r_c Ehat only"] = rl_defect(h0)
        res["CONTROL (*) with -r_c Ehat only"] = star_defect(h0)
        res["CONTROL (*) forest signs flipped"] = star_defect(hf)
    for k, v in res.items():
        print("  %-52s failing sources: %d" % (k, v))
    return res


def search(t, rank, length, count, seed):
    """random (M2) words of the given length with the top colour twice and a hanging tree of size >= 2
    (or a pair linked to the root and at least two prefix pairs); red colour random."""
    rng = random.Random(seed)
    E = dynkin_edges([t, rank])
    adj = lambda c1, c2: frozenset((c1, c2)) in E
    found = []
    tries = 0
    while len(found) < count and tries < 200000:
        tries += 1
        cols = list(range(1, rank + 1))
        w = [rng.choice(cols) for _ in range(length - 1)]
        c = rng.choice(w)
        w = tuple(w + [c])
        if any(w.count(x) > 2 for x in set(w)) or w.count(c) != 2:
            continue
        ps = pairs(w)
        a = [s for s in range(1, length) if w[s - 1] == c][0]
        root = (a, length)
        pre = [p for p in ps if p != root]
        lk = lambda p, q: interlaced(p, q) and adj(w[p[0] - 1], w[q[0] - 1])
        if not any(lk(p, root) for p in pre):
            continue
        # depth >= 2 or two children of the root
        children = [p for p in pre if lk(p, root)]
        grand = [q for q in pre if q not in children and any(lk(q, p) for p in children)]
        if len(children) >= 2 or grand:
            red = rng.choice(cols)
            found.append(("".join(map(str, w)), red, len(children), len(grand)))
    for f in found:
        print("%s red %d  children of root %d, grandchildren %d" % f)


if __name__ == "__main__":
    if sys.argv[1] == "search":
        search(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]))
    else:
        t, rank, red, word = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), tuple(int(ch) for ch in sys.argv[4])
        run([t, rank], red, word)
