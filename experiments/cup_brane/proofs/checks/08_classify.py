"""
08 -- where does the generator differ from N_T?  (proofs/08_cyclic_normal_form.md, §6)

    sage -python 08_classify.py 08_data/FILE_dotted_R3.json [...]

For every component where 08_gen.Gen differs from the stored (unique) N_T, prints the difference term by
term with: the bijection, whether the source/target idempotents coincide with those of the component of a
cyclic configuration (a 'copy'), and whether the diagram is then literally the same braid.
"""
import os, sys, json, importlib, itertools
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
G8 = importlib.import_module("08_gen")
import cycle as CY  # noqa: E402


def colseq(W, I):
    return tuple("W" if l == "W" else W.c(l) for l in W.labels(I))


def main(path, show=10):
    data = json.load(open(path))
    if data.get("kernel_dim", 0):
        print(os.path.basename(path), ": N_T not unique, skipped"); return
    ncomp, nbad, bad = G8.compare(path, verbose=False)
    G = G8.Gen(data["cartan_type"], data["red"], data["word"])
    W = G.W
    m = W.m
    cyc = []
    for k in range(1, m + 1):
        for c in itertools.combinations(range(1, m + 1), k):
            I = frozenset(c)
            for j in sorted(I):
                for F, links in CY.configurations(G.stack, I, j, max_b1=1).items():
                    if len(links) > len(F):
                        J = (I - {j} - {b for a, b in F}) | {a for a, b in F}
                        cyc.append((I, J, j, F))
    byidem = defaultdict(list)
    for I, J, j, F in cyc:
        byidem[colseq(W, I), colseq(W, J)].append((I, J, j, F))
    print("%s red %d %s: %d components differ (of %d); cyclic components %d" % (W.ct, W.red, "".join(map(str, W.col)), nbad, ncomp, len(cyc)))
    for I, J, d in bad[:show]:
        same = byidem.get((colseq(W, I), colseq(W, J)), [])
        tag = "copy of %s" % ["%s->%s (mover %d)" % (sorted(a), sorted(b), j) for a, b, j, F in same if (a, b) != (I, J)] if same else "NOT a copy"
        print("   %s -> %s  [%s]" % (sorted(I), sorted(J), tag))
        for braid, coeff in d:
            sg = W.sigma_from_word(I, J, [int(a) for a in braid.word()])
            print("        2(gen - N_T): %s  %s   %s" % (coeff, W.cycle_str(sg), W.describe(I, J, sg)))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
