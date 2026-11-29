"""
F08 (fixer of R08_11): the existence argument added to 08 Prop. 1.4 after the referee report (R08_11 point 3).

Claim: let F be an unblocked family of pairs (no mover) at a vertex I whose link graph is connected with
exactly one cycle (L = |F|).  Orient the cycle cyclically and every other link towards the cycle; then every
pair p has exactly one outgoing link p -> q(p), and mu = prod_p r_{c(p)} t_{c(p), c(q(p))} satisfies
m_{cc'} + m_{c'c} = L_{cc'} (number of links between colours c, c') and sum_{c'} m_{cc'} = n_c, i.e. all
a_c = 0: mu * beta_sigma is a dot-free homogeneous element.  By 04 Cor. 7.2 it is the only dot-free one.

Check (pure Python): connected unblocked pure families with L = |F| are grown link by link at random
vertices of random words (sizes up to MAXF, so that cycles with tails occur); for each
  (a) the deficit D(I) - D(J) - deg(beta_sigma) is computed with the referee's own degree calculus
      (R08_prop13.Deg, straight from the grading table) and must be: q-part 0, s-part |F|, no w-part,
      e-parts 2 * (links of that colour pair);
  (b) the orientation monomial (built here) must satisfy the two conditions above;
  (c) it must be the unique dot-free solution (R08_prop13.dotfree_monomials, a brute-force count).
Counts by |F| and by "pure cycle" / "cycle with tails".

    python3 F08_prop14.py [N_WORDS] [SEED]
"""
import sys, os, random, itertools
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import importlib
R = importlib.import_module("R08_prop13")

MAXF = 6
TYPES = [(("A", 2), 12), (("A", 2), 13), (("A", 3), 12), (("A", 2), 14), (("D", 4), 12), (("A", 3), 13)]


def interl(p, q):
    (a, b), (a2, b2) = sorted((p, q))
    return a < a2 < b < b2


def graph(dg, F):
    """links of the pure family F (None if blocked)."""
    nbr = defaultdict(set)
    for p, q in itertools.combinations(F, 2):
        if interl(p, q):
            if dg.col(p[0]) == dg.col(q[0]):
                return None
            if dg.adj(dg.col(p[0]), dg.col(q[0])):
                nbr[p].add(q); nbr[q].add(p)
    return nbr


def orientation(F, nbr):
    """out-neighbour of every node: the cycle oriented cyclically, the other links towards the cycle."""
    deg = {p: len(nbr[p]) for p in F}
    leaves = [p for p in F if deg[p] == 1]
    out = {}
    alive = set(F)
    while leaves:                       # peel the trees hanging off the cycle; each leaf points to its parent
        p = leaves.pop()
        (q,) = [x for x in nbr[p] if x in alive]
        out[p] = q
        alive.discard(p)
        deg[q] -= 1
        if deg[q] == 1:
            leaves.append(q)
    cyc = list(alive)                   # what is left is the cycle (every node of degree 2)
    assert all(len([x for x in nbr[p] if x in alive]) == 2 for p in cyc)
    start = cyc[0]
    prev, cur = None, start
    while True:
        nxt = [x for x in nbr[cur] if x in alive and x != prev]
        nxt = nxt[0] if prev is not None else sorted(nxt)[0]
        out[cur] = nxt
        prev, cur = cur, nxt
        if cur == start:
            break
    return out, len(cyc)


def main(nwords=60, seed=7):
    rng = random.Random(seed)
    stats = Counter()
    fails = []
    for it in range(nwords):
        ct, length = TYPES[it % len(TYPES)]
        dg0 = R.Deg(ct, 1, [1])
        cols = sorted({c for e in dg0.E for c in e})
        word = [rng.choice(cols) for _ in range(length)]
        red = word[0]
        dg = R.Deg(ct, red, word)
        m = len(word)
        for _ in range(40):
            I = frozenset(s for s in range(1, m + 1) if rng.random() < 0.5)
            pairs = [(a, b) for a in range(1, m + 1) for b in range(a + 1, m + 1)
                     if dg.col(a) == dg.col(b) and a not in I and b in I]
            # connected families grown link by link
            seen = set()
            frontier = [frozenset([p]) for p in pairs]
            for F in frontier:
                seen.add(F)
            while frontier:
                new = []
                for F in frontier:
                    if len(F) >= MAXF:
                        continue
                    used = {x for p in F for x in p}
                    for q in pairs:
                        if q in F or q[0] in used or q[1] in used:
                            continue
                        if not any(interl(p, q) and dg.adj(dg.col(p[0]), dg.col(q[0])) for p in F):
                            continue
                        G = F | {q}
                        if G not in seen:
                            seen.add(G)
                            new.append(G)
                frontier = new
            for F in seen:
                F = sorted(F)
                nbr = graph(dg, F)
                if nbr is None:
                    continue
                links = [frozenset((dg.col(p[0]), dg.col(q[0]))) for p, q in itertools.combinations(F, 2) if q in nbr[p]]
                if len(links) != len(F):
                    continue
                sigma = {s: s for s in range(1, m + 1)}
                for a, b in F:
                    sigma[a], sigma[b] = b, a
                J = (I - {b for a, b in F}) | {a for a, b in F}
                dfc = R.Deg.deficit(dg, I, J, sigma)
                ok_a = (dfc.get("q", 0) == 0
                        and sum(v for k, v in dfc.items() if isinstance(k, tuple) and k[0] == "s") == len(F)
                        and all(v == 0 for k, v in dfc.items() if isinstance(k, tuple) and k[0] == "w")
                        and all(dfc.get(("e", e), 0) == 2 * n for e, n in Counter(links).items())
                        and sum(v for k, v in dfc.items() if isinstance(k, tuple) and k[0] == "e") == 2 * len(links))
                out, clen = orientation(F, nbr)
                mcc = Counter((dg.col(p[0]), dg.col(out[p][0])) for p in F)
                Lc = Counter(links)
                n = Counter(dg.col(p[0]) for p in F)
                ok_b = (all(mcc[(c, d)] + mcc[(d, c)] == Lc[frozenset((c, d))] for (c, d) in set(mcc) | {tuple(sorted(e)) for e in Lc})
                        and all(sum(v for (c, d), v in mcc.items() if c == c0) == n[c0] for c0 in n))
                ok_c = len(R.dotfree_monomials(dg, F, links)) == 1
                key = (len(F), "pure cycle" if clen == len(F) else "cycle with tails")
                stats[key] += 1
                if not (ok_a and ok_b and ok_c):
                    fails.append((ct, red, "".join(map(str, word)), sorted(I), F, ok_a, ok_b, ok_c))
    for k in sorted(stats):
        print("  |F| = %d, %-16s: %d families" % (k[0], k[1], stats[k]))
    print("RESULT F08_prop14: %d connected unblocked pure families with L = |F| (%d with tails); failures: %d" % (
        sum(stats.values()), sum(v for k, v in stats.items() if k[1] != "pure cycle"), len(fails)), flush=True)
    for f in fails[:10]:
        print("   FAIL", f)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60, int(sys.argv[2]) if len(sys.argv) > 2 else 7)
