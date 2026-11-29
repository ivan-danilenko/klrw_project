"""
R13 referee: which configuration types of 13 §4.4 occur in minuscule stacks, and where first.

At every step k of a minuscule word (one linear extension; the notions below are invariant under commuting
letters of non-adjacent colours), enumerate the pure pair configurations Q = {(j,k)} u F rooted at an arc
(j < k, c(j) = c(k)), F pairwise disjoint same-coloured pairs (a < b < k), all slots distinct, connected link
graph (links: interlaced, adjacent colours), at most MAXP pairs besides the arc.  Every such Q is realised at a
vertex (a's and j outside I, b's and k inside, other slots free).  Classify:

  supported   unblocked, first Betti number 1, the arc on the cycle            (13 Def. 2.5)
  tadpole     unblocked, b1 = 1, the arc off the cycle                         (13 §4.4 (3))
  b1>=2       unblocked, two or more independent cycles                        (not covered either)
  blocked     two members interlaced with equal colours (the arc included), link graph connected, and the graph
              of links + blocks has b1 >= 1 through a block edge  ("cycle through a block", 13 §4.4 (2))
  choices     two supported (or cyclic unblocked) configurations with the same arc that differ in exactly one
              pair, the two pairs of one colour sharing an end (realisable at one vertex)   (13 §4.4 (1))

    sage -python R13_scope.py [MAXP]
"""
import sys, os, itertools, time
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from cupbrane import minuscule_word          # noqa: E402
from degree_model import edges as dyn_edges  # noqa: E402

ARGS = [a for a in sys.argv[1:] if "=" not in a]
KW = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
MAXP = int(ARGS[0]) if ARGS else 5


def interl(p, q):
    (a, b), (a2, b2) = sorted((p, q))
    return a < a2 < b < b2


def b1_and_cycle(nodes, edges):
    """first Betti number of the graph and the set of nodes on cycles (2-core)."""
    n_comp = 0
    seen = set()
    adj = defaultdict(set)
    for p, q in edges:
        adj[p].add(q); adj[q].add(p)
    for v in nodes:
        if v in seen:
            continue
        n_comp += 1
        todo = [v]; seen.add(v)
        while todo:
            x = todo.pop()
            for y in adj[x]:
                if y not in seen:
                    seen.add(y); todo.append(y)
    b1 = len(edges) - len(nodes) + n_comp
    alive = set(nodes)
    ch = True
    while ch:
        ch = False
        for v in list(alive):
            if sum(1 for y in adj[v] if y in alive) <= 1:
                alive.discard(v); ch = True
    return b1, alive


def scan(ct, red, maxp=MAXP, kmax=None, tlimit=int(KW.get('tlimit', 400)), word=None, only_last=False):
    word = minuscule_word(ct, red, min) if word is None else tuple(word)
    m = len(word)
    E = dyn_edges(ct)
    col = lambda s: word[s - 1]
    adj = lambda c, d: frozenset((c, d)) in E
    first = {}
    count = defaultdict(int)
    t0 = time.time()
    for k in range(2, m + 1):
        if kmax and k > kmax:
            break
        if only_last and k != m:
            continue
        c = col(k)
        Same = [a for a in range(1, k) if col(a) == c]
        if not Same:
            continue
        pairs = [(a, b) for a in range(1, k) for b in range(a + 1, k) if col(a) == col(b)]
        for j in Same:
            arc = (j, k)
            seen = set()
            supported = []

            def linked(p, q):
                return interl(p, q) and adj(col(p[0]), col(q[0]))

            def blocked(p, q):
                return interl(p, q) and col(p[0]) == col(q[0])

            def classify(Q):
                L = [(p, q) for p, q in itertools.combinations(Q, 2) if linked(p, q)]
                B = [(p, q) for p, q in itertools.combinations(Q, 2) if blocked(p, q)]
                if B:
                    b1, core = b1_and_cycle(Q, L + B)
                    # a cycle through a block edge: some block edge with both ends in the 2-core of links+blocks
                    onc = [(p, q) for p, q in B if p in core and q in core]
                    if any(arc not in (p, q) for p, q in onc):
                        return "blocked", L, B          # two non-arc pairs blocked, on a cycle
                    if onc:
                        return "blocked-arc", L, B      # only the arc blocked by a pair of its colour
                    return "blocked-acyclic", L, B
                b1, core = b1_and_cycle(Q, L)
                if b1 == 0:
                    return "tree", L, B
                if b1 >= 2:
                    return "b1>=2", L, B
                return ("supported" if arc in core else "tadpole"), L, B

            def grow(Q):
                key = tuple(sorted(Q))
                if key in seen:
                    return
                seen.add(key)
                typ, L, B = classify(Q)
                if typ not in ("tree", "blocked-acyclic", "blocked-arc"):
                    count[(ct[0] + str(ct[1]), red, typ)] += 1
                    count[("step", typ, k)] += 1
                    kk = (typ,)
                    if kk not in first:
                        first[kk] = (k, key)
                if typ == "supported":
                    supported.append(key)
                if time.time() - t0 > tlimit:
                    first.setdefault(("TIMEOUT",), (k, None))
                    return
                if len(Q) - 1 >= maxp:
                    return
                used = {x for p in Q for x in p}
                for p in pairs:
                    if p[0] in used or p[1] in used:
                        continue
                    if any(linked(p, q) for q in Q):
                        grow(Q + [p])
            grow([arc])
            # several pair choices among the supported configurations of this arc
            sset = set(supported)
            for Q in supported:
                for p in Q:
                    if p == arc:
                        continue
                    rest = [q for q in Q if q != p]
                    used = {x for q in rest for x in q}
                    a, b = p
                    for a2 in range(1, b):
                        if a2 != a and col(a2) == col(a) and a2 not in used:
                            Q2 = tuple(sorted(rest + [(a2, b)]))
                            if Q2 in sset:
                                count[(ct[0] + str(ct[1]), red, "choices")] += 1
                                count[("step", "choices", k)] += 1
                                count[("ex", k, (tuple(sorted(Q)), Q2), "a", col(a) == c, b < j)] += 1
                                if col(a) == c and b < j and ("choicesH",) not in first:
                                    first[("choicesH",)] = (k, (tuple(sorted(Q)), Q2))
                                if ("choices",) not in first:
                                    first[("choices",)] = (k, (tuple(sorted(Q)), Q2))
                    for b2 in range(a + 1, k):
                        if b2 != b and col(b2) == col(b) and b2 not in used:
                            Q2 = tuple(sorted(rest + [(a, b2)]))
                            if Q2 in sset:
                                count[(ct[0] + str(ct[1]), red, "choices")] += 1
                                count[("step", "choices", k)] += 1
                                count[("ex", k, (tuple(sorted(Q)), Q2), "b", col(a) == c, False)] += 1
                                if ("choices",) not in first:
                                    first[("choices",)] = (k, (tuple(sorted(Q)), Q2))
    return word, first, count, time.time() - t0


CASES = [(["A", 5], 3), (["A", 6], 3), (["A", 7], 4), (["A", 8], 4), (["A", 9], 5),
         (["D", 5], 5), (["D", 6], 6), (["D", 7], 7), (["D", 8], 8),
         (["E", 6], 1), (["E", 7], 7)]

if __name__ == "__main__":
    if "words" in KW:       # arbitrary test words (lines TYPE RANK RED WORD), last step only, or all steps
        for line in open(KW["words"]):
            if not line.strip():
                continue
            T, N, red, w = line.split()[:4]
            word, first, count, dt = scan([T, int(N)], int(red), word=[int(ch) for ch in w],
                                          only_last=KW.get("last", "1") == "1")
            cnt = {typ: count[(T + N, int(red), typ)] for typ in ("supported", "choices", "blocked", "tadpole", "b1>=2")}
            tag = line.split()[4] if len(line.split()) > 4 else ""
            per = {}
            for (a, typ, k), v in sorted(((kk, v) for kk, v in count.items() if kk[0] == "step"), key=lambda x: (x[0][2], x[0][1])):
                if typ != "supported":
                    per.setdefault(k, []).append("%s %d" % (typ, v))
            print("%s%s red %s %-12s %-4s %s | %s" % (T, N, red, w, tag, "  ".join("%s %d" % kv for kv in cnt.items()),
                  "; ".join("k=%d: %s" % (k, ", ".join(v)) for k, v in per.items())), flush=True)
            exs = sorted(kk for kk in count if kk[0] == "ex")
            for kk in exs[:4]:
                print("      choice at k=%d: %s vs %s  (alternative %s-end, pair colour %s c(k), b %s j)" % (kk[1], kk[2][0], kk[2][1],
                      "a" if kk[3] == "a" else "b", "=" if kk[4] else "!=", "<" if kk[5] else "not <"), flush=True)
        sys.exit(0)
    for ct, red in CASES:
        word, first, count, dt = scan(ct, red)
        print("== %s%d red %d  word %s  (%d slots, MAXP %d, %.0fs)" % (ct[0], ct[1], red, "".join(map(str, word)),
              len(word), MAXP, dt), flush=True)
        if ("TIMEOUT",) in first:
            print("   time limit hit at step %d: later steps incomplete" % first[("TIMEOUT",)][0], flush=True)
        for typ in ("supported", "choices", "blocked", "tadpole", "b1>=2"):
            if typ == "choices":
                exs = sorted(kk for kk in count if kk[0] == "ex")
                same = sum(1 for kk in exs if kk[4]); other = len(exs) - same
                hh = sum(1 for kk in exs if kk[3] == "a" and kk[4] and kk[5])
                print("   (choices: %d with the alternative pair of colour c(k), %d of another colour; %d of the kind seen in"
                      " every failure: a-ends differ, colour c(k), b < j%s)" % (same, other, hh,
                      (", first at step %d e.g. %s" % first[("choicesH",)]) if ("choicesH",) in first else ""), flush=True)
            if (typ,) in first:
                k, ex = first[(typ,)]
                n = count[(ct[0] + str(ct[1]), red, typ)]
                print("   %-10s first at step %2d   e.g. %s   (%d configurations in all)" % (typ, k, ex, n), flush=True)
            else:
                print("   %-10s none" % typ, flush=True)
