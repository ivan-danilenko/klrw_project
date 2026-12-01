"""
31 -- Stage 3: are the DIAGONAL relations forced by the off-diagonal ones in degree 3?

For a type T with 2-cycles c_U = alpha_{TU} alpha_{UT} (U in N(T)) and true relation space D(T) in Q^{N(T)}:
for every out-neighbour W of T, let Q_W be the span of all degree-3 relation rows of the pair (T, W) EXCEPT those of
D(T) (x) alpha_{TW}, and  Z_W = { d in Q^{N(T)} : the row  sum_U d_U [path T->U->T->W]  lies in Q_W }  (i.e. d (x) alpha_{TW}
is a consequence of the other quadratic relations); symmetrically Z'_X for in-neighbours X (rows alpha_{XT} (x) d, paths
X->T->U->T).  Z(T) = intersection of all Z_W, Z'_X.  Reported per type: dim D(T), dim Z(T), D(T) <= Z(T), D(T) = Z(T).
If D(T) = Z(T) at every T, the diagonal relations are determined (linearly) by the off-diagonal ones and the arrows.
Exact over Q.

    sage -python 31_diagforce.py CASE
"""
import os
import sys
import json
import time
import importlib
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sage.all import QQ, matrix  # noqa: E402

SS = importlib.import_module("31_signsolve")
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def main():
    case = sys.argv[1]
    arrows, Rel, bits = SS.build(case)
    out, inn = defaultdict(list), defaultdict(list)
    for (x, y) in arrows:
        out[x].append(y)
        inn[y].append(x)
    nT = 1 + max(max(a) for a in arrows)

    def zspace(T, Wt, NT, side):
        """side 'R': pair (T, W), d placed at columns (U, T); side 'L': pair (X, T) = (Wt, T), d at columns (T, U)"""
        if side == "R":
            a_, b_ = T, Wt
        else:
            a_, b_ = Wt, T
        ps = sorted(set((U, V) for U in out[a_] for V in out[U] if b_ in out[V]))
        idx = {p: i for i, p in enumerate(ps)}
        rows = []
        for V in set(v for (u, v) in ps):
            if side == "R" and V == T:
                continue                      # the rows of D(T) (x) alpha_{TW}
            for r in Rel.get((a_, V), []):
                row = {idx[(U, V)]: c for U, c in r.items() if (U, V) in idx}
                if row:
                    rows.append(row)
        for U in set(u for (u, v) in ps):
            if side == "L" and U == T:
                continue                      # the rows of alpha_{XT} (x) D(T)
            for r in Rel.get((U, b_), []):
                row = {idx[(U, V)]: c for V, c in r.items() if (U, V) in idx}
                if row:
                    rows.append(row)
        E = []
        for U in NT:
            col = idx.get((U, T)) if side == "R" else idx.get((T, U))
            E.append({col: QQ(1)} if col is not None else {})
        allrows = rows + E
        M = matrix(QQ, len(allrows), len(ps), {(i, j): c for i, rw in enumerate(allrows) for j, c in rw.items()},
                   sparse=True)
        K = M.left_kernel().basis_matrix()
        if K.nrows() == 0:
            return matrix(QQ, 0, len(NT))
        Zd = K.matrix_from_columns(list(range(len(rows), len(allrows))))
        return Zd.row_space().basis_matrix() if Zd.rank() else matrix(QQ, 0, len(NT))
    res = Counter()
    bad = []
    for T in range(nT):
        NT = sorted(out[T])
        D = Rel.get((T, T), [])
        dD = len(D)
        Z = None
        for Wt in out[T]:
            Zw = zspace(T, Wt, NT, "R")
            Z = Zw.row_space() if Z is None else Z.intersection(Zw.row_space())
        for X in inn[T]:
            Zx = zspace(T, X, NT, "L")
            Z = Zx.row_space() if Z is None else Z.intersection(Zx.row_space())
        if Z is None:
            continue
        Dsp = matrix(QQ, [[r.get(u, QQ(0)) for u in NT] for r in D]).row_space() if D else None
        contained = (Dsp is None) or Dsp.is_subspace(Z)
        eq = contained and Z.dimension() == dD
        res["D(T) = Z(T)" if eq else ("D(T) < Z(T)" if contained else "D(T) not in Z(T)")] += 1
        if not eq:
            bad.append((int(T), int(dD), int(Z.dimension()), bool(contained)))
    log("%s: diagonal relation spaces against the degree-3 forced spaces: %s; first exceptions (T, dim D, dim Z, D<=Z): %s"
        % (case, dict(res), bad[:10]))
    json.dump(dict(case=case, result=dict(res), exceptions=bad[:200]),
              open(os.path.join(HERE, "31_data", "diagforce_%s.json" % case), "w"))


if __name__ == "__main__":
    main()
