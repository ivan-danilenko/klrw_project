"""
31 -- Stage 3: do the degree-3 Cartan numbers also see the DIAGONAL relations (among the 2-cycles at a type)?

R rebuilt as in 31_signsolve.build (true relations).  For every type T whose 2-cycles satisfy a relation (D(T) != 0), two
perturbations of D(T) alone (everything else true):
  (s) SIGN: change the sign of the coefficient of one 2-cycle U in every relation of D(T) (for each U that is not split off
      in the matroid of the 2-cycles, i.e. for which the perturbed space differs from D(T));
  (r) RANDOM: replace D(T) by a random subspace of the same dimension spanned by vectors with entries in {-2..2} supported on
      the same 2-cycles (if it differs from D(T)).
"detected" if dim A_3(T', W') != [q^3]C'_{T'W'} at some pair (T', W') whose degree-3 relations involve D(T) (pairs (T, W),
W an out-neighbour of T, and (X, T), X an in-neighbour).  Exact rational ranks.

    sage -python 31_diagflip.py CASE
"""
import os
import sys
import json
import time
import random
import importlib
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sage.all import QQ, matrix  # noqa: E402

CUB = importlib.import_module("31_cubic")
SS = importlib.import_module("31_signsolve")
T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def main():
    case = sys.argv[1]
    Cq, nT = CUB.cartan3(case)
    arrows, Rel, bits = SS.build(case)
    out, inn = defaultdict(list), defaultdict(list)
    for (x, y) in arrows:
        out[x].append(y)
        inn[y].append(x)

    def dimA3(T, Wt, R_):
        ps = sorted(set((U, V) for U in out[T] for V in out[U] if Wt in out[V]))
        idx = {p: i for i, p in enumerate(ps)}
        rows = []
        for V in set(v for (u, v) in ps):
            for r in R_.get((T, V), []):
                row = {idx[(U, V)]: c for U, c in r.items() if (U, V) in idx}
                if row:
                    rows.append(row)
        for U in set(u for (u, v) in ps):
            for r in R_.get((U, Wt), []):
                row = {idx[(U, V)]: c for V, c in r.items() if (U, V) in idx}
                if row:
                    rows.append(row)
        rk = matrix(QQ, len(rows), len(ps), {(i, j): c for i, rw in enumerate(rows) for j, c in rw.items()},
                    sparse=True).rank() if rows else 0
        return len(ps) - rk

    def space(rl, mids):
        if not rl:
            return None
        return matrix(QQ, [[r.get(u, QQ(0)) for u in mids] for r in rl]).echelon_form()
    rng = random.Random(3)
    res = Counter()
    for T in range(nT):
        D = Rel.get((T, T), [])
        if not D:
            continue
        mids = sorted(set(u for r in D for u in r) | set(out[T]))
        aff = [(T, Wt) for Wt in out[T]] + [(X, T) for X in inn[T]]
        E0 = space(D, mids)
        trials = []
        for U in sorted(set(u for r in D for u in r)):
            D2 = [{u: (-c if u == U else c) for u, c in r.items()} for r in D]
            if space(D2, mids) != E0:
                trials.append(("sign", D2))
        supp = sorted(set(u for r in D for u in r))
        for _ in range(2):
            D2 = []
            for _r in D:
                D2.append({u: QQ(rng.choice([-2, -1, 1, 2])) for u in supp})
            M2 = matrix(QQ, [[r.get(u, QQ(0)) for u in mids] for r in D2])
            if M2.rank() == len(D) and M2.echelon_form() != E0:
                trials.append(("random", D2))
        for kind, D2 in trials:
            R2 = dict(Rel)
            R2[(T, T)] = D2
            det = any(dimA3(a, b, R2) != int(Cq[a, b, 3]) for (a, b) in aff)
            res[(kind, "detected" if det else "UNDETECTED")] += 1
        if T % 50 == 0:
            log("   type %d: %s" % (T, dict(res)))
    log("%s: perturbations of single diagonal relation spaces: %s" % (case, dict(res)))
    json.dump(dict(case=case, result={"%s/%s" % k: v for k, v in res.items()}),
              open(os.path.join(HERE, "31_data", "diagflip_%s.json" % case), "w"))


if __name__ == "__main__":
    main()
