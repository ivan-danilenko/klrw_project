"""
08 -- coverage of the data set by configuration types (proofs/08_cyclic_normal_form.md, §10).  Pure Python.

    python3 08_coverage.py OUT.json FILE.json [...]

For every stored N_T^mon differential (full cube or closed piece): all connected unblocked configurations
(j, F) with a cycle (08_dataset.configs_at, up to 6 pairs) at the vertices of the file whose cyclic
component lies in the file, classified by 08_dataset.classify_config; and the pure pair-cycles (no mover,
4 pairs).  An *instance* is a pair (word, (j, F)) (the unaffected slots are free), counted once per word
even if it occurs at several vertices or in several files.  Prints the table type x (instances, words) and
the colour multiplicities, and writes it to OUT.json.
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
DS = importlib.import_module("08_dataset")


def pure_pair_cycles(W):
    out = []
    P = [p for p in W.stack.pairs]
    for F in itertools.combinations(P, 4):
        if len({x for p in F for x in p}) < 8:
            continue
        info = DS.classify_config(W, None, F)
        if info["type"].startswith("pair-cycle"):
            out.append(F)
    return out


def main(out, paths):
    inst = defaultdict(set)          # type -> {(word, j, F)}
    words_of = defaultdict(set)
    mult = Counter()
    seen_words = {}
    kernels = {}
    for p in paths:
        data = json.load(open(p))
        W = C8.WordData(data["cartan_type"], data["red"], data["word"])
        wkey = ("%s%d" % tuple(W.ct), W.red, "".join(map(str, W.col)))
        m = W.m
        verts = data.get("vertices") or [list(c) for k in range(m + 1) for c in itertools.combinations(range(1, m + 1), k)]
        vset = set(frozenset(v) for v in verts)
        kernels[wkey] = max(kernels.get(wkey, 0), data.get("kernel_dim", 0))
        for I in vset:
            for j, F, info in DS.configs_at(W, I):
                J, _ = DS.config_diagram(W, I, j, F)
                if J not in vset:
                    continue
                inst[info["type"]].add((wkey, j, F))
                words_of[info["type"]].add(wkey)
        if wkey not in seen_words:
            seen_words[wkey] = True
            for c, k in Counter(W.col).items():
                mult[k] += 1
            for F in pure_pair_cycles(W):
                inst["pure pair-4-cycle (gauge, Prop. 1.4)"].add((wkey, None, F))
                words_of["pure pair-4-cycle (gauge, Prop. 1.4)"].add(wkey)
    table = sorted(((t, len(inst[t]), len(words_of[t])) for t in inst), key=lambda x: -x[1])
    print("%-48s %10s %8s" % ("configuration type", "instances", "words"))
    for t, n, w in table:
        print("%-48s %10d %8d" % (t, n, w))
    print("words: %d; colours by number of occurrences: %s" % (len(seen_words), dict(sorted(mult.items()))))
    json.dump(dict(table=table, words=len(seen_words), multiplicities=dict(mult),
                   kernels={"%s %d %s" % k: v for k, v in kernels.items()}), open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
