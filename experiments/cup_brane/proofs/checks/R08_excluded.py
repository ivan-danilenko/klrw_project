"""
R08 referee: excluded slots of 11 Prop. 4.6 (pure Python).

For random words and vertices I (containing m), every j in Same - I and every forest F of the single arc
(j, m) (11 Def. 4.5, own enumeration), compute the excluded slots Lambda_j - Lambda'_j:
  first kind  : y in Lambda_j that is a slot of F (the left end of a pair of colour c);
  second kind : y in Lambda_j, not a slot of F, inside a relevant pair q in F with a_q > j.
Check   11 Prop. 5.3 : first kind  =>  c occurs >= 4 times;
        Lemma R.1     : second kind with q of colour c => c occurs >= 5 times;
                        second kind with q of colour c' ~ c => c' occurs >= 4 times or c >= 4 times.
Hence with all multiplicities <= 3 there are no excluded slots (so transport = H, given (D)).
Also: search minuscule stacks (all lengths) for excluded slots.

    python3 R08_excluded.py [N]
"""
import sys, os, random, itertools
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from degree_model import edges as dyn_edges   # noqa: E402

TYPES = [("A", 2), ("A", 3), ("A", 4), ("D", 4), ("D", 5), ("E", 6)]


def interl(p, q):
    (a, b), (a2, b2) = sorted((p, q))
    return a < a2 < b < b2


def forests(word, E, I, j):
    m = len(word)
    col = lambda s: word[s - 1]
    adj = lambda c, d: frozenset((c, d)) in E
    c = col(m)
    P = [(a, b) for a in range(1, m) for b in range(a + 1, m)
         if col(a) == col(b) and a not in I and b in I and j not in (a, b)]
    out = []

    def rec(start, F, used):
        F2 = tuple(F)
        ok = True
        for p in F2:
            if p[0] < j < p[1] and col(p[0]) == c:
                ok = False
        for p, q in itertools.combinations(F2, 2):
            if interl(p, q) and col(p[0]) == col(q[0]):
                ok = False
        if ok:
            nbr = defaultdict(list); ne = 0
            for p in F2:
                if p[0] < j < p[1] and adj(col(p[0]), c):
                    nbr["r"].append(p); nbr[p].append("r"); ne += 1
            for p, q in itertools.combinations(F2, 2):
                if interl(p, q) and adj(col(p[0]), col(q[0])):
                    nbr[p].append(q); nbr[q].append(p); ne += 1
            if ne == len(F2):
                seen = {"r"}; st = ["r"]
                while st:
                    x = st.pop()
                    for y in nbr[x]:
                        if y not in seen:
                            seen.add(y); st.append(y)
                if len(seen) == len(F2) + 1:
                    out.append(F2)
        for i in range(start, len(P)):
            p = P[i]
            if p[0] in used or p[1] in used:
                continue
            rec(i + 1, F + [p], used | {p[0], p[1]})
    rec(0, [], frozenset())
    return out


def scan_word(word, E, I, stats, fails, tag):
    m = len(word)
    col = lambda s: word[s - 1]
    adj = lambda c, d: frozenset((c, d)) in E
    c = col(m)
    mult = Counter(word)
    Same = [a for a in range(1, m) if col(a) == c]
    for j in Same:
        if j in I:
            continue
        Lam = [y for y in Same if y not in I and j < y < m]
        for F in forests(word, E, I, j):
            slots = {x for p in F for x in p}
            for y in Lam:
                if y in slots:
                    stats["first kind"] += 1
                    if mult[c] < 4:
                        fails.append(("first", tag, word, sorted(I), j, F, y))
                else:
                    qs = [q for q in F if (col(q[0]) == c or adj(col(q[0]), c)) and q[0] > j and q[0] < y < q[1]]
                    if qs:
                        stats["second kind"] += 1
                        for q in qs:
                            cq = col(q[0])
                            if cq == c and mult[c] < 5:
                                fails.append(("second/c", tag, word, sorted(I), j, F, y, q))
                            if cq != c and mult[cq] < 4 and mult[c] < 4:
                                fails.append(("second/c'", tag, word, sorted(I), j, F, y, q))
                        if max(mult[x] for x in mult) <= 3:
                            fails.append(("mult<=3 but excluded", tag, word, sorted(I), j, F, y))


def main(N=20000, seed=5):
    rng = random.Random(seed)
    stats, fails = Counter(), []
    for it in range(N):
        ct = rng.choice(TYPES)
        E = dyn_edges(ct)
        nodes = sorted({x for e in E for x in e})
        m = rng.randint(6, 11)
        word = [rng.choice(nodes) for _ in range(m)]
        if word.count(word[-1]) < 3:
            continue
        I = frozenset(s for s in range(1, m) if rng.random() < 0.5) | {m}
        stats["vertices"] += 1
        scan_word(word, E, I, stats, fails, ct)
    print("random:", dict(stats), "violations:", len(fails))
    for f in fails[:10]:
        print("   ", f)
    # minuscule stacks: every prefix of the words of words.json, every vertex (up to 12 slots), else random
    import json
    words = json.load(open(os.path.join(HERE, "..", "..", "words.json")))
    st2, f2 = Counter(), []
    for name, (ct, red, w) in sorted(words.items()):
        E = dyn_edges(ct)
        for L in range(3, min(len(w), 15) + 1):
            pre = list(w[:L])
            if pre.count(pre[-1]) < 3:
                continue
            verts = (itertools.product((0, 1), repeat=L - 1) if L <= 12 else
                     (tuple(rng.randint(0, 1) for _ in range(L - 1)) for _ in range(400)))
            for v in verts:
                I = frozenset(s + 1 for s in range(L - 1) if v[s]) | {L}
                st2["vertices"] += 1
                scan_word(pre, E, I, st2, f2, name)
    print("minuscule prefixes:", dict(st2), "violations:", len(f2))
    for f in f2[:10]:
        print("   ", f)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20000)
