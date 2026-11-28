"""
"From the text" reimplementation of the transport formula (11 Definition 4.5) in the klrw-independent
labelled calculus of 07_lab (fraction field of the labelled dots), with its own enumeration of the
forests, and the check of (star) for cycle-free words (F = tree formula):  every class (I, K, tau) of

    Phi_m(I) + sum_{J in C_R} d(I->J) h(J->K) - sum_{J in C_L} h(I->J) d(J->K) - zeta_m F(I->K)

must vanish.  Nothing from 11_transport.py or 06_lib is used.

    sage -python 11_transport_text.py TYPE RANK RED WORD [RED WORD ...]
"""
import sys, os, itertools, importlib, time
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L7 = importlib.import_module("07_lab")
from formula import perm_sign  # noqa: E402


class TermX:
    """a product of stages (poly, canon, word): multiply by poly (variables x_y = dot at the position of y
    in the labelled state canon), then by the psi-word.  coeff: scalar*parameters (at the source)."""
    def __init__(self, src, tgt, coeff, stages, kind="hT", info=None):
        self.src, self.tgt, self.coeff, self.stages = frozenset(src), frozenset(tgt), coeff, stages
        self.kind, self.info, self.intertwine, self.word = kind, info, False, None


class LabT(L7.Lab):
    def expand(self, I, terms):
        src = self.std(I)
        el = {src: self.F.one()}
        cur = frozenset(I)
        for T in terms:
            assert T.src == cur
            if isinstance(T, TermX):
                el = self.mul_poly(el, T.coeff, self.std(cur))
                for poly, canon, word in T.stages:
                    el = self.mul_poly(el, poly, canon)
                    el = self.word_expand(src, word, False, start=el)
            else:
                el = self.mul_poly(el, T.coeff, self.std(cur))
                el = self.word_expand(src, T.word, T.intertwine, start=el)
            cur = T.tgt
        return el

    # ---------------------------------------------------------------- Definition 4.5
    def interlaced(self, p, q):
        (a, b), (a2, b2) = sorted((p, q))
        return a < a2 < b < b2

    def forests(self, V, j, k):
        c = self.col(k)
        pairs = [(a, b) for a in range(1, k) for b in range(a + 1, k)
                 if self.col(a) == self.col(b) and a not in V and b in V and j not in (a, b)]
        arc = (j, k)
        out = []
        for n in range(0, len(pairs) + 1):
            for F in itertools.combinations(pairs, n):
                slots = [x for p in F for x in p]
                if len(set(slots)) < len(slots):
                    continue
                ok = True
                edges = []                     # (parent-node, child, connector) both directions recorded
                links = 0
                adjl = defaultdict(list)
                for p in F:
                    if self.interlaced(p, arc):
                        if self.col(p[0]) == c:
                            ok = False
                        elif self.adj(self.col(p[0]), c):
                            adjl["root"].append((p, j)); links += 1
                for p, q in itertools.combinations(F, 2):
                    if self.interlaced(p, q):
                        if self.col(p[0]) == self.col(q[0]):
                            ok = False
                        elif self.adj(self.col(p[0]), self.col(q[0])):
                            lo, hi = sorted((p, q))
                            adjl[lo].append((hi, lo[1])); adjl[hi].append((lo, hi[0])); links += 1
                if not ok or links != len(F):
                    continue
                par, seen, st = {}, {"root"}, ["root"]
                while st:
                    x = st.pop()
                    for ch, conn in adjl.get(x, []):
                        if ch not in seen:
                            seen.add(ch); par[ch] = conn; st.append(ch)
                if len(seen) == len(F) + 1:
                    out.append((F, par))
        return out

    def h_terms(self, V, k=None):
        k = self.m if k is None else k
        V = frozenset(V)
        if k not in V:
            return []
        c = self.col(k)
        same = [a for a in range(1, k) if self.col(a) == c]
        std = self.std(V)
        out = []
        for j in same:
            if j in V:
                continue
            p = std.index(j) + 1
            n = sum(1 for y in range(j + 1, k) if y not in V)
            LS = tuple(range(p - 1, p - 1 - n, -1))
            canon1 = list(std)
            for i in LS:
                canon1[i - 1], canon1[i] = canon1[i], canon1[i - 1]
            canon1 = tuple(canon1)
            Lam = [y for y in same if y not in V and j < y < k]
            Z = self.P.one()
            for s in same:
                if s != j and s not in Lam:
                    Z *= self.x(s) - self.x(k)
            W = self.P.one()
            for y in Lam:
                W *= self.x(y) - self.x(k)
            for F, par in self.forests(V, j, k):
                sigma = list(range(1, self.m + 1))
                sigma[k - 1], sigma[j - 1] = j, k
                img = {k: j}
                for a, b in F:
                    sigma[a - 1], sigma[b - 1] = b, a
                    img[b] = a
                J = frozenset(img.get(x, x) for x in V)
                eps = perm_sign([img.get(x, x) for x in sorted(V)])
                coeff = self.P(eps) * (-self.r(c))
                for q, conn in par.items():
                    coeff *= self.r(self.col(q[0])) * self.t(self.col(q[0]), self.col(conn))
                    if conn in V:
                        coeff = -coeff
                inv = {sigma[s - 1]: s for s in range(1, self.m + 1)}
                tgt = tuple(x if x == "W" else inv[x] for x in self.std(J))
                beta = L7_reduced_word(canon1, tgt)
                out.append(TermX(V, J, coeff, [(Z, std, LS), (W, canon1, beta)], info=(j, F)))
        return out


def L7_reduced_word(src, tgt):
    rank = {x: i for i, x in enumerate(tgt)}
    cur = list(src)
    word = []
    while True:
        cand = [i for i in range(len(cur) - 1) if rank[cur[i]] > rank[cur[i + 1]]]
        if not cand:
            break
        i = cand[0]
        cur[i], cur[i + 1] = cur[i + 1], cur[i]
        word.append(i + 1)
    return tuple(word)


def check(ct, red, word):
    t0 = time.time()
    S = LabT(ct, red, word)
    bad, n = [], 0
    for hh in range(1, S.m + 1):
        for rest in itertools.combinations(range(1, S.m), hh - 1):
            I = frozenset(rest) | {S.m}
            for K, row in S.star_table(I).items():
                for tau, lst in row.items():
                    n += 1
                    if sum(cc for _, _, cc in lst) != 0:
                        bad.append((I, K, tau))
    print("{}{} red {} word {} [transport, from the text, 07 engine]: {} (I,K,tau) classes, {} nonzero  [{:.0f}s]".format(
        ct[0], ct[1], red, "".join(map(str, word)), n, len(bad), time.time() - t0), flush=True)
    return not bad


if __name__ == "__main__":
    ct = [sys.argv[1], int(sys.argv[2])]
    for r, w in zip(sys.argv[3::2], sys.argv[4::2]):
        check(ct, int(r), tuple(int(c) for c in w))
