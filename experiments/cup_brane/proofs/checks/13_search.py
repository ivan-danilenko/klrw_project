"""
13 -- words with cyclic elements at several steps (pure Python, no klrw): for each step k, does some pure pair
configuration rooted at an arc (j,k) with <= MAXP further pairs have a cyclic link graph (connected, unblocked)?
    python3 13_search.py TYPE RANK LEN [prefixes...]
"""
import sys, os, itertools
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from formula import Stack


def cyclic_steps(ct, word, maxp=3):
    st = Stack(ct, word)
    col = st.col
    out = []
    for k in range(1, len(word) + 1):
        c = col[k - 1]
        pairs = [(a, b) for a, b in st.pairs if b < k]
        hit = False
        for j in range(1, k):
            if col[j - 1] != c or hit:
                continue
            cand = [p for p in pairs if j not in p]
            for n in range(2, maxp + 1):
                if hit:
                    break
                for F in itertools.combinations(cand, n):
                    used = [x for p in F for x in p]
                    if len(set(used)) != len(used):
                        continue
                    Q = ((j, k),) + F
                    bs = {b for a, b in Q}
                    if any(a in bs for a, b in Q):
                        continue
                    links, ok, adj = 0, True, {i: set() for i in range(len(Q))}
                    for u, v in itertools.combinations(range(len(Q)), 2):
                        (a, b), (a2, b2) = sorted((Q[u], Q[v]))
                        if a < a2 < b < b2:
                            if col[a - 1] == col[a2 - 1]:
                                ok = False; break
                            if frozenset((col[a - 1], col[a2 - 1])) in st.E:
                                links += 1; adj[u].add(v); adj[v].add(u)
                    if not ok or links <= len(Q) - 1:
                        continue
                    seen, todo = {0}, [0]
                    while todo:
                        for y in adj[todo.pop()]:
                            if y not in seen:
                                seen.add(y); todo.append(y)
                    if len(seen) == len(Q):
                        hit = True; break
        if hit:
            out.append(k)
    return out


if __name__ == "__main__":
    ct = [sys.argv[1], int(sys.argv[2])]
    L = int(sys.argv[3])
    colours = range(1, ct[1] + 1)
    for pre in sys.argv[4:]:
        pre = tuple(int(c) for c in pre)
        for ext in itertools.product(colours, repeat=L - len(pre)):
            w = pre + ext
            cs = cyclic_steps(ct, w)
            if len(cs) >= 2:
                print(ct[0], ct[1], w[0], "".join(map(str, w)), "steps with cyclic elements:", cs)
