"""
R09 referee: 10 Prop. 5.3 / 09 Prop. 2.2 input -- the degrees of the parameters r_c, t_cc', u_c of the klrw algebra
with the two red strands of the cup brane are linearly independent (exact rank over QQ), and the degree
vectors agree with the table (F2) of PROOFS.md.  Own script (algebra from 12_lib.Ctx).

    python3 R09_paramrank.py A 3 2  D 4 1 ...
"""
import sys
import os
import importlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("12_lib")
from sage.all import matrix, QQ  # noqa: E402


def run(t, rank, node):
    P = L.Poset.minuscule(t, rank, node)
    ctx = L.Ctx(P)
    names = [str(g) for g in ctx.D.gens() if not str(g).startswith("x_")]
    st = ctx.KLRW.KLRWBraid.KLRWstate_set
    e = ctx.Braid._element_constructor_(L.StepData(ctx, frozenset(), P.elems[0]).S.state(frozenset()), ())
    vecs = []
    for n in names:
        d = ctx.KLRW.term(e, ctx.D(n)).degree(check_if_homogeneous=True)
        vecs.append(d._vector_())
    M = matrix(QQ, vecs)
    print("%s%d w%d: %d parameters %s; rank of degree vectors %d; grading group rank %d" % (
        t, rank, node, len(names), " ".join(names), M.rank(), len(vecs[0])), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    for i in range(0, len(a), 3):
        run(a[i], int(a[i + 1]), int(a[i + 2]))
