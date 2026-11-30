"""
F21c -- dump the vertex states of a single envelope (13_lib.Rec, as in 21_probe.py env mode) in the vertex order of
21_probe.main_env (itertools.product), so that vertex indices agree with the author's stored spans.  Only states and h
(no differential: the positivity test of 21 section 12.1 and the characteristic-0 test of section 12.2 need only the
states).  Uses the author's 13_lib read-only.

    sage -python F21c_dumpstates.py TYPE RANK RED WORD OUT.json.gz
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
    proj = []
    for k, I in enumerate(verts):
        st = S.state(S.labels(I))
        proj.append(dict(id=k, h=len(I), I=sorted(I), state=[repr(x) for x in st]))
    raw = dict(format="F21c-states-v1", tag="F21c dump of 13_lib.Rec vertex states", case=[t, int(rank), int(red)],
               cartan=ct, word=word, projectives=proj)
    json.dump(raw, gzip.open(out, "wt"))
    print("dumped %s: %d vertices, %d distinct states, sample %s" % (
        out, len(proj), len(set(tuple(p["state"]) for p in proj)), proj[1]["state"]))


if __name__ == "__main__":
    main()
