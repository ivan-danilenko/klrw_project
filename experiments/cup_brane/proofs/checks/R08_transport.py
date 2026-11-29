"""
R08 referee: an independent implementation of the transport formula of
11_comparison_map.md, Definition 4.5, written from the text of that definition
alone (the authors' 11_transport*.py were NOT read before this was finished),
and a check of (*) of 06 Prop. 5.2 at the last step in the klrw algebra:

    E'(I->K) = Phi_m(I)[K = I-m] + sum_{J in m} d_w(I->J) h(J->K)
               - sum_{J not in m} h(I->J) d_w(J->K) - zeta_m(I) d_w(I->K)      (07 (1.1))

with d_w the tree formula of w (formula.py + sample_verify.element, the authors'
authoritative tree formula) and h the transport formula.  E' = 0 in every
component  <=>  the division is exact and the quotient is the tree formula.

    sage -python R08_transport.py TYPE RANK RED WORD [all] [--perturb=sign|W|none]

'all' runs every step k (the prefix w_{<=k} as its own last step) whose colour
occurs earlier.  Everything is exact (klrw over ZZ[r, t, u]).
"""
import sys, os, itertools, time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, ROOT)
from cupbrane import make_algebra, Cube                    # noqa: E402
from klrw.framed_dynkin import NodeInFramedQuiver          # noqa: E402
from formula import Stack, perm_sign                       # noqa: E402
from sample_verify import element                          # noqa: E402
from degree_model import edges as dyn_edges                # noqa: E402
from cyclefree import find_cycle                           # noqa: E402

PERTURB = "none"


class Setup:
    def __init__(self, ct, red, word):
        self.ct, self.red, self.word = ct, red, tuple(word)
        self.m = len(word)
        P = [(red, self.word)]
        self.K = make_algebra(ct, P)
        self.D = self.K.base()
        self.cube = Cube(self.K, P, build=False)
        self.st = Stack(ct, self.word)
        self.E = dyn_edges(ct)
        self.cache = {}
        self.States = self.K.KLRWBraid.KLRWstate_set
        self._trow, self._hrow = {}, {}

    # --- colours, states ------------------------------------------------------
    def col(self, s):
        return self.word[s - 1]

    def adj(self, c, c2):
        return frozenset((c, c2)) in self.E

    def std(self, I):
        return [s for s in range(self.m, 0, -1) if s not in I] + ["W"] + sorted(I)

    def kstate(self, labels):
        nodes = tuple(NodeInFramedQuiver(self.red, framing=True) if x == "W" else NodeInFramedQuiver(self.col(x))
                      for x in labels)
        return self.States._element_constructor_(nodes)

    def idem(self, labels):
        return self.K.idempotent(self.kstate(labels))

    def word_el(self, labels, letters):
        st = self.kstate(labels)
        if not letters:
            return self.K.idempotent(st)
        return self.K.element_from_braid(tuple(letters), left_state=st)

    def dot(self, labels, label):
        """dot on the strand carrying `label` at the labelled state `labels`."""
        st = self.kstate(labels)
        pos = labels.index(label)
        idx = st.index_among_same_color(pos)
        return self.D.dot_variable(st[pos], idx).monomial * self.K.idempotent(st)

    def r(self, c):
        return self.D("r_%d" % c)

    def t(self, c, c2):
        return self.D("t_%d_%d" % (c, c2))

    # --- intertwiner move of the last strand ------------------------------------
    def Phi_m(self, I):
        m = self.m
        lab = self.std(I)
        P = len(lab)
        assert lab[-1] == m
        el = self.idem(lab)
        cur = list(lab)
        for i in range(P - 1, 0, -1):          # strand m at position i+1 passes the strand at i
            y = cur[i - 1]
            assert cur[i] == m
            psi = self.word_el(cur, (i,))
            if y != "W" and self.col(y) == self.col(m):
                g = (self.dot(cur, y) - self.dot(cur, m)) * psi - self.r(self.col(m)) * self.idem(cur)
            else:
                g = psi
            el = el * g
            cur[i - 1], cur[i] = cur[i], cur[i - 1]
        assert cur == self.std(set(I) - {m})
        return el

    # --- the tree formula --------------------------------------------------------
    def tree_row(self, I):
        I = frozenset(I)
        if I not in self._trow:
            row = defaultdict(lambda: self.K.zero())
            for term in self.st.terms_from(I):
                row[term[0]] += element(self.cube, self.st, I, term, self.cache)
            self._trow[I] = dict(row)
        return self._trow[I]

    # --- Definition 4.5 -----------------------------------------------------------
    def forests(self, I, j):
        m, c = self.m, self.col(self.m)
        P = [(a, b) for a in range(1, m) for b in range(a + 1, m)
             if self.col(a) == self.col(b) and a not in I and b in I and j not in (a, b)]
        out = []

        def interl(p, q):
            (a, b), (a2, b2) = sorted((p, q))
            return a < a2 < b < b2

        def rec(start, F, used):
            out.append(tuple(F))
            for i in range(start, len(P)):
                p = P[i]
                if p[0] in used or p[1] in used:
                    continue
                rec(i + 1, F + [p], used | {p[0], p[1]})
        rec(0, [], frozenset())
        good = []
        for F in out:
            ok = True
            for p in F:
                if p[0] < j < p[1] and self.col(p[0]) == c:
                    ok = False
            for p, q in itertools.combinations(F, 2):
                if interl(p, q) and self.col(p[0]) == self.col(q[0]):
                    ok = False
            if not ok:
                continue
            nbr = defaultdict(list)
            n_edges = 0
            for p in F:
                if p[0] < j < p[1] and self.adj(self.col(p[0]), c):
                    nbr["root"].append(p); nbr[p].append("root"); n_edges += 1
            for p, q in itertools.combinations(F, 2):
                if interl(p, q) and self.adj(self.col(p[0]), self.col(q[0])):
                    nbr[p].append(q); nbr[q].append(p); n_edges += 1
            if n_edges != len(F):
                continue
            parent = {}
            seen = {"root"}
            queue = ["root"]
            while queue:
                x = queue.pop(0)
                for y in nbr[x]:
                    if y not in seen:
                        seen.add(y); parent[y] = x; queue.append(y)
            if len(seen) != len(F) + 1:
                continue
            conn = {}
            for q in F:
                p = parent[q]
                if p == "root":
                    conn[q] = j
                elif p[0] < q[0]:
                    conn[q] = p[1]
                else:
                    conn[q] = p[0]
            good.append((F, conn))
        return good

    def h_row(self, I):
        I = frozenset(I)
        if I in self._hrow:
            return self._hrow[I]
        m, c = self.m, self.col(self.m)
        assert m in I
        Same = [a for a in range(1, m) if self.col(a) == c]
        s0 = self.std(I)
        row = defaultdict(lambda: self.K.zero())
        for j in Same:
            if j in I:
                continue
            p = s0.index(j) + 1
            Y = [y for y in range(j + 1, m) if y not in I]
            n = len(Y)
            assert set(s0[p - 1 - n:p - 1]) == set(Y)
            LS = [p - 1 - i for i in range(n)]
            s1 = list(s0)
            for i in LS:
                s1[i - 1], s1[i] = s1[i], s1[i - 1]
            Lam = [y for y in Same if y not in I and j < y < m]
            Z = self.idem(s0)
            for a in Same:
                if a != j and a not in Lam:
                    Z = Z * (self.dot(s0, a) - self.dot(s0, m))
            src = s1 if PERTURB != "W" else s0
            Wd = self.idem(src)
            for y in Lam:
                Wd = Wd * (self.dot(src, y) - self.dot(src, m))
            if PERTURB == "W":          # all W-dots at the source (negative control)
                Z = Z * Wd
                Wd = self.idem(s1)
            ZLW = Z * self.word_el(s0, LS) * Wd
            for F, conn in self.forests(I, j):
                sigma = {x: x for x in range(1, m + 1)}
                sigma[m], sigma[j] = j, m
                for a, b in F:
                    sigma[a], sigma[b] = b, a
                J = frozenset((set(I) - {m} - {b for a, b in F}) | {j} | {a for a, b in F})
                assert J == frozenset(sigma[x] for x in I)
                eps = perm_sign([sigma[x] for x in sorted(I)])
                coeff = self.D(eps) * (-self.r(c))
                for q in F:
                    cq = self.col(q[0])
                    coeff *= self.r(cq) * self.t(cq, self.col(conn[q])) * (-1 if conn[q] in I else 1)
                    if PERTURB == "sign":
                        coeff *= -1
                sJ = self.std(J)
                inv = {v: k for k, v in sigma.items()}
                s2 = [x if x == "W" else inv[x] for x in sJ]
                rank = {x: i for i, x in enumerate(s2)}
                cur = list(s1)
                beta = []
                while True:
                    for i in range(len(cur) - 1):
                        if rank[cur[i]] > rank[cur[i + 1]]:
                            cur[i], cur[i + 1] = cur[i + 1], cur[i]
                            beta.append(i + 1)
                            break
                    else:
                        break
                assert cur == s2
                row[J] += coeff * (ZLW * self.word_el(s1, beta))
        self._hrow[I] = dict(row)
        return self._hrow[I]

    def zeta(self, I):
        m = self.m
        lab = self.std(I)
        z = self.idem(lab)
        for a in range(1, m):
            if self.col(a) == self.col(m):
                z = z * (self.dot(lab, a) - self.dot(lab, m))
        return z

    # --- (*) at the last step ------------------------------------------------------
    def check_last(self, verbose=False, Fmap=None, sources=None):
        """Fmap: optional dict I -> {K: element} replacing the tree formula's components C_R -> C_L
        (a stored normal form N_T^mon); sources: optional list of vertices I (containing m)."""
        m = self.m
        n_comp = 0
        bad = []
        n_h = 0
        if sources is None:
            sources = [frozenset(R) | {m} for size in range(1, m + 1)
                       for R in itertools.combinations(range(1, m), size - 1)]
        for I in sources:
            if True:
                E = defaultdict(lambda: self.K.zero())
                E[I - {m}] += self.Phi_m(I)
                trow = self.tree_row(I)
                z = self.zeta(I)
                for J, x in trow.items():
                    if m in J:
                        for K, y in self.h_row(J).items():
                            E[K] += x * y
                    elif Fmap is None:
                        E[J] -= z * x
                if Fmap is not None:
                    for K, x in Fmap.get(I, {}).items():
                        E[K] -= z * x
                hr = self.h_row(I)
                n_h += sum(1 for _ in hr)
                for J, y in hr.items():
                    for K, x in self.tree_row(J).items():
                        if m not in K:
                            E[K] -= y * x
                for K, v in E.items():
                    n_comp += 1
                    if not v.is_zero():
                        bad.append((sorted(I), sorted(K)))
                        if verbose:
                            print("    nonzero", sorted(I), "->", sorted(K), flush=True)
        return n_comp, bad, n_h


def run_json(path, verbose=False):
    """first cyclic step: quotient of the transport division compared with a stored 08 normal form
    (components C_R -> C_L), on the sources (vertices containing m) of the stored file."""
    import json
    from fast import braid_for
    data = json.load(open(path))
    ct, red, word = data["cartan_type"], data["red"], tuple(data["word"])
    S = Setup(ct, red, word)
    m = S.m
    Fmap = defaultdict(lambda: defaultdict(lambda: S.K.zero()))
    srcs = set()
    for src, tgt, sg, mono, cf in data["terms"]:
        I, K = frozenset(src), frozenset(tgt)
        if m in I:
            srcs.add(I)
        if not sg or m not in I or m in K:
            continue
        e = S.D(int(cf))
        for nm, pw in mono.items():
            e *= S.D(nm) ** pw
        _, _, braid = braid_for(S.cube, I, K, tuple(sg))
        Fmap[I][K] += e * S.K.monomial(braid)
    if "vertices" in data:
        srcs = {frozenset(v) for v in data["vertices"] if m in v}
    t0 = time.time()
    n, bad, nh = S.check_last(verbose, Fmap=Fmap, sources=sorted(srcs, key=sorted))
    print("RESULT %s: %d sources, %d components, non-zero (quotient != stored normal form or not divisible): %d  [%.0fs]"
          % (os.path.basename(path), len(srcs), n, len(bad), time.time() - t0), flush=True)
    for b in bad[:12]:
        print("    ", b)


def run(ct, red, word, steps="last", verbose=False):
    word = tuple(word)
    st = Stack(ct, word)
    cyc = find_cycle(st)
    print("== %s%d red %d word %s  cyclic: %s  max mult %d" % (ct[0], ct[1], red, "".join(map(str, word)),
          cyc is not None, max(len(v) for v in st.same.values())), flush=True)
    ks = [len(word)] if steps == "last" else [k for k in range(2, len(word) + 1)
                                              if word[k - 1] in word[:k - 1]]
    res = ""
    for k in ks:
        t0 = time.time()
        S = Setup(ct, red, word[:k])
        n, bad, nh = S.check_last(verbose)
        print("   step %2d: %4d components, %4d h-components, non-zero: %d   [%.0fs]" % (k, n, nh, len(bad), time.time() - t0),
              flush=True)
        res += "Y" if not bad else "N"
    print("RESULT %s%d red %d %s steps %s : %s" % (ct[0], ct[1], red, "".join(map(str, word)),
          ",".join(map(str, ks)), res), flush=True)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "json":
        for pth in sys.argv[2:]:
            run_json(pth)
        sys.exit(0)
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    for a in sys.argv[1:]:
        if a.startswith("--perturb="):
            PERTURB = a.split("=")[1]
    ct = [args[0], int(args[1])]
    rest = args[2:]
    steps = "all" if "all" in rest else "last"
    rest = [x for x in rest if x != "all"]
    for red, word in zip(rest[0::2], rest[1::2]):
        run(ct, int(red), [int(c) for c in word], steps)
