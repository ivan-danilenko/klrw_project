"""
08 -- numerical check of Prop. 1.3 / 1.4 of proofs/08_cyclic_normal_form.md.  Pure Python.

    python3 08_prop13.py [N] [SEED]

Random words (A_2..A_4, D_4, D_5, E_6, lengths 6-12), random unblocked configurations (j, F) (with mover) and
families F (no mover) at a random admissible vertex: the deficit of sigma(j,F) computed from scratch by
08_comb (crossing content of the reduced diagram, D(I) - D(J)) is compared with
    sum_p s_c(p) + 2 sum_links e,
and the dot number of every homogeneous solution (04 Cor. 7.2) with  #links - #pairs.
"""
import sys, random, itertools, importlib, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
C8 = importlib.import_module("08_comb")
L3 = importlib.import_module("03_lib")
from collections import Counter

N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
types = [("A", 2), ("A", 3), ("A", 4), ("D", 4), ("D", 5), ("E", 6)]
stats = Counter()
for it in range(N):
    ct = list(rng.choice(types))
    m = rng.randint(6, 12)
    word = [rng.randint(1, ct[1]) for _ in range(m)]
    W = C8.WordData(ct, rng.randint(1, ct[1]), word)
    L = L3.Word(word, lambda a, b: W.adj(a, b))
    with_mover = rng.random() < 0.6
    pairs = [(a + 1, b + 1) for a, b in L.pairs]
    rng.shuffle(pairs)
    F = []
    used = set()
    j = rng.randint(1, m) if with_mover else None
    if j: used.add(j)
    for p in pairs:
        if len(F) >= rng.randint(1, 4):
            break
        if p[0] in used or p[1] in used:
            continue
        F.append(p); used |= set(p)
    if not F:
        continue
    # blocks / links
    links = 0; blocked = False
    for (a, b) in F:
        if j and a < j < b:
            if W.c(a) == W.c(j): blocked = True
            elif W.adj(W.c(a), W.c(j)): links += 1
    for p, q in itertools.combinations(F, 2):
        (a, b), (a2, b2) = sorted((p, q))
        if a < a2 < b < b2:
            if W.c(a) == W.c(a2): blocked = True
            elif W.adj(W.c(a), W.c(a2)): links += 1
    if blocked:
        stats["blocked (skipped)"] += 1
        continue
    others = [s for s in W.slots if s not in used]
    I = set(rng.sample(others, rng.randint(0, len(others))))
    I |= {b for a, b in F}
    if j: I.add(j)
    I = frozenset(I)
    J = (I - ({j} if j else set()) - {b for a, b in F}) | {a for a, b in F}
    sigma = list(W.slots)
    for a, b in F:
        sigma[a - 1], sigma[b - 1] = b, a
    d = W.deficit(I, J, tuple(sigma))
    pred = Counter()
    for a, b in F:
        pred[("s", W.c(a))] += 1
    for (a, b) in F:
        if j and a < j < b and W.adj(W.c(a), W.c(j)):
            pred[("e", min(W.c(a), W.c(j)), max(W.c(a), W.c(j)))] += 2
    for p, q in itertools.combinations(F, 2):
        (a, b), (a2, b2) = sorted((p, q))
        if a < a2 < b < b2 and W.adj(W.c(a), W.c(a2)):
            pred[("e", min(W.c(a), W.c(a2)), max(W.c(a), W.c(a2)))] += 2
    ok1 = {k: v for k, v in d.items() if v} == {k: v for k, v in pred.items() if v}
    sols = W.solve_monomial(d, dots_allowed=True)
    ok2 = all(sum(a.values()) == links - len(F) for mono, a in sols) and (bool(sols) == (links >= len(F)))
    stats["deficit formula ok" if ok1 else "deficit formula FAIL"] += 1
    stats["dot count ok" if ok2 else "dot count FAIL"] += 1
    stats["with mover" if j else "no mover"] += 1
    if links > len(F): stats["with a cycle"] += 1
print(dict(stats))

# second part: cyclic configurations (03_lib exhaustive search, all inclusion-minimal ones, and pair-cycles)
stats = Counter()
tries = 0
while stats["cyclic configurations"] < N // 4 and tries < 50 * N:
    tries += 1
    ct = list(rng.choice(types[:4]))
    m = rng.randint(7, 11)
    word = [rng.randint(1, ct[1]) for _ in range(m)]
    W = C8.WordData(ct, rng.randint(1, ct[1]), word)
    for j, F in W.minimal_cyclic():
        links = 0
        for (a, b) in F:
            if a < j < b and W.adj(W.c(a), W.c(j)): links += 1
        for p, q in itertools.combinations(F, 2):
            (a, b), (a2, b2) = sorted((p, q))
            if a < a2 < b < b2 and W.adj(W.c(a), W.c(a2)): links += 1
        used = {j} | {x for p in F for x in p}
        others = [s for s in W.slots if s not in used]
        I = frozenset(set(rng.sample(others, rng.randint(0, len(others)))) | {j} | {b for a, b in F})
        J = (I - {j} - {b for a, b in F}) | {a for a, b in F}
        sigma = list(W.slots)
        for a, b in F:
            sigma[a - 1], sigma[b - 1] = b, a
        sols = W.solve_monomial(W.deficit(I, J, tuple(sigma)), dots_allowed=True)
        ok = bool(sols) and all(sum(a.values()) == links - len(F) for mono, a in sols)
        stats["cyclic configurations"] += 1
        stats["dots = links - pairs" if ok else "FAIL"] += 1
        stats["links - pairs = %d" % (links - len(F))] += 1
print(dict(stats))
