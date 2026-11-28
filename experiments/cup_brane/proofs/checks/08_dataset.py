"""
08 -- annotated data set of the terms of N_T^mon beyond the tree formula (proofs/08_cyclic_normal_form.md, §10).

    python3 08_dataset.py OUT.jsonl 08_data/FILE.json [...]      (pure Python)

For every stored differential (terms [src, tgt, sigma, {name: power}, coeff]; a full cube or a closed piece)
and every term that is not a tree term with its tree coefficient, one JSON record:

  word, type, red, src, tgt, sigma (list), cycles (slot cycles of sigma with colours), params (monomial),
  r_degree, dots (list of source slots, with multiplicity), coeff,
  crossing: strands crossing W  [[source slot, target slot], ...] (right -> left), lr: left -> right ones,
  shape: 'config' if sigma = mover + exchange pairs (then 'config' = {mover, pairs, links, blocks, betti,
         cycles, type}), else 'handover' (non-transposition cycles or a crossing strand not fixed by sigma),
  nearest: the cyclic configuration (j, F) at a vertex I' with |I' ^ I| <= 2 whose diagram (I', J', sigma')
         differs least from the term: {mover, pairs, at, to, type, diff (the slots where they differ)}.

Configuration types (classify_config): betti = #links - #pairs; for betti 1: cycle length, mover on the
cycle or not (tadpole), tail size, pattern T/B/N for a 4-cycle through the mover with 3 pairs; for
betti >= 2: 'multi' with the cycle structure.  Also a word-level summary (configuration types present,
pure pair-cycles, colour multiplicities).
"""
import os
import sys
import json
import itertools
import importlib
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
C8 = importlib.import_module("08_comb")


def link_graph(W, j, F):
    """nodes: 'M' (if j) and the pairs; returns (links, blocks)."""
    links, blocks = [], []
    if j is not None:
        for p in F:
            a, b = p
            if a < j < b:
                if W.c(a) == W.c(j):
                    blocks.append(("M", p))
                elif W.adj(W.c(a), W.c(j)):
                    links.append(("M", p))
    for p, q in itertools.combinations(sorted(F), 2):
        (a, b), (a2, b2) = sorted((p, q))
        if a < a2 < b < b2:
            if W.c(a) == W.c(a2):
                blocks.append((p, q))
            elif W.adj(W.c(a), W.c(a2)):
                links.append((p, q))
    return links, blocks


def cycle_basis(nodes, links):
    """fundamental cycles (as node lists) of the graph."""
    adj = defaultdict(list)
    for u, v in links:
        adj[u].append(v)
        adj[v].append(u)
    parent = {}
    order = []
    cycles = []
    for r in nodes:
        if r in parent:
            continue
        parent[r] = None
        stack = [r]
        while stack:
            u = stack.pop()
            order.append(u)
            for v in adj[u]:
                if v not in parent:
                    parent[v] = u
                    stack.append(v)
    tree = {(u, parent[u]) for u in nodes if parent.get(u) is not None}
    tree |= {(b, a) for a, b in tree}
    for u, v in links:
        if (u, v) in tree:
            continue
        # path u -> root, v -> root
        pu, pv = [u], [v]
        while parent[pu[-1]] is not None:
            pu.append(parent[pu[-1]])
        while parent[pv[-1]] is not None:
            pv.append(parent[pv[-1]])
        common = set(pu) & set(pv)
        lu = [x for x in pu if x not in common]
        lv = [x for x in pv if x not in common]
        top = next(x for x in pu if x in common)
        cycles.append(lu + [top] + list(reversed(lv)))
    return cycles


def classify_config(W, j, F):
    links, blocks = link_graph(W, j, F)
    nodes = (["M"] if j is not None else []) + sorted(F)
    # connected?
    adj = defaultdict(set)
    for u, v in links:
        adj[u].add(v)
        adj[v].add(u)
    seen = {nodes[0]}
    st = [nodes[0]]
    while st:
        for v in adj[st.pop()]:
            if v not in seen:
                seen.add(v)
                st.append(v)
    connected = len(seen) == len(nodes)
    betti = len(links) - len(nodes) + 1 if connected else None
    cyc = cycle_basis(nodes, links)
    info = dict(mover=j, pairs=[list(p) for p in sorted(F)], n_links=len(links), blocks=len(blocks),
                connected=connected, betti=betti, cycle_lengths=sorted(len(c) for c in cyc))
    if blocks:
        t = "blocked"
    elif not connected:
        t = "disconnected"
    elif betti == 0:
        t = "tree" if j is not None else "pair-forest"
    elif j is None:
        t = "pair-cycle%d" % len(cyc[0]) if betti == 1 else "pair-multi"
    elif betti == 1:
        c = cyc[0]
        L = len(c)
        on = "M" in c
        tail = len(nodes) - L
        if on and L == 4 and len(F) == 3:
            # pattern
            cols = [W.c(a) for a, b in F]
            if len(set(cols)) < 3:
                t = "4cycle-N"
            else:
                (a, b), = [p for p in F if W.c(p[0]) == W.c(j)]
                t = "4cycle-T" if b < j else "4cycle-B"
        elif on:
            t = "%dcycle-through-mover+tail%d" % (L, tail)
        else:
            t = "tadpole-%dcycle-tail%d" % (L, tail)
    else:
        sets = [set(c) for c in cyc]
        share = []
        for x, y in itertools.combinations(sets, 2):
            share.append(len(x & y))
        t = "multi-betti%d-share%s" % (betti, "-".join(map(str, sorted(share))))
    info["type"] = t
    return info


def configs_at(W, I, max_pairs=6, cyclic_only=True):
    """all connected unblocked configurations (j, F) at I with a cycle (BFS growth from the mover)."""
    I = frozenset(I)
    out = []
    pairs = [(a, b) for (a, b) in W.stack.pairs if a not in I and b in I]
    for j in sorted(I):
        avail = [p for p in pairs if j not in p]
        seen = {()}
        front = [()]
        while front:
            new = []
            for F in front:
                used = {x for p in F for x in p}
                for p in avail:
                    if p in F or p[0] in used or p[1] in used:
                        continue
                    G = tuple(sorted(F + (p,)))
                    if G in seen or len(G) > max_pairs:
                        continue
                    seen.add(G)
                    links, blocks = link_graph(W, j, G)
                    if blocks:
                        continue
                    info = classify_config(W, j, G)
                    if not info["connected"]:
                        continue
                    new.append(G)
                    if info["betti"] >= 1 or not cyclic_only:
                        out.append((j, G, info))
            front = new
    return out


def term_sigma_config(W, I, J, sigma):
    """(mover, F) if sigma = mover + exchange pairs at (I, J), else None."""
    RL = [s for s in W.slots if s in I and sigma[s - 1] not in J]
    if len(RL) != 1 or sigma[RL[0] - 1] != RL[0]:
        return None
    j = RL[0]
    F = []
    for cyc in W.cycles(sigma):
        if len(cyc) != 2:
            return None
        a, b = sorted(cyc)
        if not (a not in I and b in I and a in J and b not in J):
            return None
        F.append((a, b))
    return j, tuple(sorted(F))


def config_diagram(W, I, j, F):
    J = frozenset((frozenset(I) - {j} - {b for a, b in F}) | {a for a, b in F})
    sigma = list(W.slots)
    for a, b in F:
        sigma[a - 1], sigma[b - 1] = b, a
    return J, tuple(sigma)


def dot_slot(W, I, name):
    _, c, k = name.split("_")
    labs = [l for l in W.labels(I) if l != "W" and W.c(l) == int(c)]
    return labs[int(k) - 1]


class Annotator:
    def __init__(self, W, vertices):
        self.W = W
        self.vertices = [frozenset(v) for v in vertices]
        self.vset = set(self.vertices)
        self._cfg = {}

    def cfg(self, I):
        if I not in self._cfg:
            self._cfg[I] = configs_at(self.W, I)
        return self._cfg[I]

    def nearest(self, I, J, sigma):
        W = self.W
        best = None
        cand_I = [I]
        for x in W.slots:
            for y in W.slots:
                if x in I and y not in I and W.c(x) == W.c(y):
                    cand_I.append(frozenset(I - {x} | {y}))
            if x in I:
                cand_I.append(frozenset(I - {x}))
            else:
                cand_I.append(frozenset(I | {x}))
        for I2 in cand_I:
            if I2 not in self.vset:
                continue
            for j, F, info in self.cfg(I2):
                J2, s2 = config_diagram(W, I2, j, F)
                diff = sorted({s for s in W.slots if s2[s - 1] != sigma[s - 1]} | set(I ^ I2) | set(J ^ J2))
                key = (len(diff), len(F))
                if best is None or key < best[0]:
                    best = (key, dict(mover=j, pairs=[list(p) for p in F], at=sorted(I2), to=sorted(J2),
                                      type=info["type"], diff=diff))
        return best[1] if best else None


def records(path):
    data = json.load(open(path))
    W = C8.WordData(data["cartan_type"], data["red"], data["word"])
    m = W.m
    vertices = data.get("vertices") or [list(c) for k in range(m + 1) for c in itertools.combinations(range(1, m + 1), k)]
    A = Annotator(W, vertices)
    tree = {}
    for I in A.vertices:
        for J, sg, mono, sign in W.tree_terms(I):
            tree[(I, J, tuple(sg), mono)] = sign
    out = []
    for src, tgt, sg, mono, c in data["terms"]:
        I, J, sg = frozenset(src), frozenset(tgt), tuple(sg)
        params = tuple(sorted((n, p) for n, p in mono.items() if not n.startswith("x_")))
        dots = []
        for n, p in mono.items():
            if n.startswith("x_"):
                dots += [dot_slot(W, I, n)] * p
        if not dots and tree.get((I, J, sg, params)) == c:
            continue
        rec = dict(word="".join(map(str, W.col)), type=W.ct, red=W.red, source_file=os.path.basename(path),
                   src=sorted(I), tgt=sorted(J), sigma=list(sg),
                   cycles=[[list(cy), W.c(cy[0])] for cy in W.cycles(sg)],
                   params=[list(x) for x in params], r_degree=C8.rdeg(params), dots=sorted(dots), coeff=c,
                   crossing=[[s, sg[s - 1]] for s in W.slots if s in I and sg[s - 1] not in J],
                   lr=[[s, sg[s - 1]] for s in W.slots if s not in I and sg[s - 1] in J],
                   tree_bijection=(I, J, sg, params) in tree)
        tc = term_sigma_config(W, I, J, sg)
        if tc is not None:
            rec["shape"] = "config"
            rec["config"] = classify_config(W, tc[0], tc[1])
        else:
            rec["shape"] = "handover"
        rec["nearest"] = A.nearest(I, J, sg)
        out.append(rec)
    return out, W, A


def word_summary(path):
    data = json.load(open(path))
    W = C8.WordData(data["cartan_type"], data["red"], data["word"])
    m = W.m
    vertices = data.get("vertices") or [list(c) for k in range(m + 1) for c in itertools.combinations(range(1, m + 1), k)]
    types = Counter()
    inst = set()
    for I in vertices:
        for j, F, info in configs_at(W, frozenset(I)):
            if (j, F) not in inst:
                inst.add((j, F))
                types[info["type"]] += 1
    mult = max(Counter(W.col).values())
    return dict(word="".join(map(str, W.col)), type=W.ct, red=W.red, kernel_dim=data.get("kernel_dim", 0),
                config_types=dict(types), max_multiplicity=mult, source_file=os.path.basename(path))


if __name__ == "__main__":
    out = sys.argv[1]
    with open(out, "w") as f, open(out.replace(".jsonl", "_words.jsonl"), "w") as g:
        for p in sys.argv[2:]:
            recs, W, A = records(p)
            for r in recs:
                f.write(json.dumps(r) + "\n")
            g.write(json.dumps(word_summary(p)) + "\n")
            print("%-40s %4d extra terms" % (os.path.basename(p), len(recs)), flush=True)
