"""
(star) of 06 Prop. 5.2 with the formula H+ (06 Def. 8.1) for h, expanded in the labelled basis by the
klrw-independent engine 07_lab (fraction field of the labelled dots; 07_star_check does the same for H).

    sage -python 11_star_plus.py TYPE RANK RED WORD [RED WORD ...] [v]
"""
import sys, os, importlib, itertools, time
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L7 = importlib.import_module("07_lab")
from formula import perm_sign  # noqa: E402


def h_terms_plus(self, I, k=None, hanging=True):
    """H+ : as 07_lab.Lab.h_terms, but a hanging pair may start at a chain slot a_i (i >= 2)."""
    k = self.m if k is None else k
    I = frozenset(I)
    if k not in I:
        return []
    c = self.col(k)
    same = [a for a in range(1, k) if self.col(a) == c]
    free = [a for a in same if a not in I]
    other_pairs = [(a, b) for a in range(1, k) for b in range(a + 1, k)
                   if self.col(a) == self.col(b) and a not in I and b in I]
    out = []
    for s in range(1, len(free) + 1):
        for chain in itertools.combinations(free, s):
            zc = self.P.one()
            for a in same:
                if a not in chain:
                    zc *= self.x(a) - self.x(k)
            pts = list(chain) + [k]
            arcs = [(pts[i], pts[i + 1]) for i in range(s)]
            prev = {}
            cand = list(other_pairs)
            for i in range(1, s):
                prev[chain[i]] = chain[i - 1]
                for b in sorted(I):
                    if chain[i] < b < k and self.col(b) == c:
                        cand.append((chain[i], b))
            used0 = {chain[0], k}
            found = {(): {}}
            frontier = [()]
            while frontier and hanging:
                new = []
                for F in frontier:
                    used = used0 | {x for p in F for x in p}
                    for p in cand:
                        if p in F or p[0] in used or p[1] in used:
                            continue
                        if p[0] not in prev and p[0] in chain:
                            continue
                        Gp = tuple(sorted(F + (p,)))
                        if Gp in found:
                            continue
                        par = self._hanging_parents(arcs, Gp)
                        if par is None:
                            continue
                        found[Gp] = par
                        new.append(Gp)
                frontier = new
            for F, par in found.items():
                sigma = list(range(1, self.m + 1))
                sigma[k - 1] = chain[0]
                for (u, v) in arcs:
                    sigma[u - 1] = v
                img = {k: chain[0]}
                for a, b in F:
                    if a in prev:
                        sigma[prev[a] - 1], sigma[b - 1] = b, a
                    else:
                        sigma[a - 1], sigma[b - 1] = b, a
                    img[b] = a
                J = frozenset(img.get(x, x) for x in I)
                eps = perm_sign([img.get(x, x) for x in sorted(I)])
                coeff = eps * (-self.r(c)) ** s * zc
                for p, conn in par.items():
                    coeff *= self.r(self.col(p[0])) * self.t(self.col(p[0]), self.col(conn))
                    if conn in I:
                        coeff *= -1
                out.append(L7.Term(I, J, coeff, self.braid_word(I, J, tuple(sigma)), kind="h", info=(chain, F)))
    return out


def check(ct, red, word, plus=True, verbose=False):
    t0 = time.time()
    S = L7.Lab(ct, red, word)
    if plus:
        S.h_terms = h_terms_plus.__get__(S)
    bad, n = [], 0
    for hh in range(1, S.m + 1):
        for rest in itertools.combinations(range(1, S.m), hh - 1):
            I = frozenset(rest) | {S.m}
            tab = S.star_table(I)
            for K, row in tab.items():
                for tau, lst in row.items():
                    n += 1
                    tot = sum(c for _, _, c in lst)
                    if tot != 0:
                        bad.append((I, K, tau, tot))
    print("{} red {} word {} [{}]: {} (I,K,tau) classes, {} nonzero  [{:.1f}s]".format(
        "".join(map(str, ct)), red, "".join(map(str, word)), "H+" if plus else "H", n, len(bad), time.time() - t0), flush=True)
    if verbose:
        for I, K, tau, tot in bad[:10]:
            print("   ", L7.fmt(I), "->", L7.fmt(K), L7.cycles(tau), tot.factor())
    return not bad


if __name__ == "__main__":
    args = sys.argv[1:]
    v = "v" in args
    args = [a for a in args if a != "v"]
    ct = [args[0], int(args[1])]
    for red, word in zip(args[2::2], args[3::2]):
        check(ct, int(red), tuple(int(c) for c in word), True, v)
