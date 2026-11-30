"""
R21c -- dump a single envelope (differential of 13_lib.Rec, as in 21_probe.py env mode) to a JSON file in the format
of the 22 brane files (projectives: state, h; differential: [source, target, [[word, monomial, coefficient], ...]]),
so that the referee's plain-python code (R21c_cert.py, R21c_char0.py) can read it.  Uses the author's 13_lib
read-only; the vertex order is that of 21_probe.main_env (itertools.product), so vertex indices agree with the author's
stored spans.

    sage -python R21c_dumpenv.py TYPE RANK RED WORD OUT.json.gz
"""
import os
import sys
import json
import gzip
import itertools
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
R13 = importlib.import_module("13_lib")


def main():
    t, rank, red, word, out = sys.argv[1:6]
    ct = [t, int(rank)]
    w = [int(x) for x in word]
    R = R13.Rec(ct, int(red), w)
    S = R.S
    m = len(w)
    verts = [frozenset(i + 1 for i in range(m) if e[i]) for e in itertools.product((0, 1), repeat=m)]
    idx = {I: k for k, I in enumerate(verts)}
    D = S.KLRW.base()
    names = list(D.variable_names())
    proj = []
    for k, I in enumerate(verts):
        st = S.state(S.labels(I))
        proj.append(dict(id=k, h=len(I), state=[repr(x) for x in st]))     # klrw node names "V3", "W5"
    diff = []
    nondiv = sum(len(x) for x in R.nondiv.values()) if hasattr(R, "nondiv") else None
    for k, I in enumerate(verts):
        for K, el in R.D(m, I).items():
            terms = []
            for b, c in el:
                for exp, cf in c.iterator_exp_coeff():
                    mono = {}
                    for pos, power in exp.sparse_iter():
                        mono[names[pos]] = int(power)
                    terms.append([list(b.word()), mono, str(cf)])
            diff.append([k, idx[frozenset(K)], terms])
    raw = dict(format="22-brane-v1", tag="R21c dump of 13_lib.Rec", case=[t, int(rank), int(red)], cartan=ct,
               word=word, variables=names, projectives=proj, differential=diff, nondivisible=nondiv)
    json.dump(raw, gzip.open(out, "wt"))
    print("dumped %s: %d vertices, %d entries, non-divisible %s, sample state %s" % (out, len(proj), len(diff), nondiv,
                                                                                     proj[1]["state"]))


if __name__ == "__main__":
    main()
