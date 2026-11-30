"""
23 -- compare the Koszul spaces of all pairs (23_dualall.py) with the sheaf model:
  (a) total over h of dim e_T K e_c  vs  sum_p a_T(p) a_c(p)   (torus localisation, 23_dimdual.py);
  (b) graded: dim e_T K_h e_c  vs  the graded localisation guess  sum_p  t^{d(T,c,p)} ...  (not implemented: only (a));
  (c) symmetry dim e_T K_h e_c = dim e_c K_h e_T.

    python3 23_dualcmp.py A N DUALALL.json     |     python3 23_dualcmp.py D N DUALALL.json
Pure Python.
"""
import os
import sys
import json
import itertools
import importlib.util
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


AC = load("arrowcmp", "23_arrowcmp.py")


def local_ih(kind, t):
    """{fixed point label: total local IH} for a model component"""
    out = {}
    if kind == "A":
        blk = {i: j for j, b in enumerate(t["blocks"]) for i in b}
        for a, b in itertools.combinations(sorted(blk), 2):
            if blk[a] != blk[b]:
                k = sum(1 for j, B in enumerate(t["blocks"]) if len(B) >= 2 and j not in (blk[a], blk[b]))
                out["%d%d" % (a + 1, b + 1)] = 2 ** k
    else:
        for p in t["fixed"]:
            j = int(p[1:])
            out[p] = 2 ** sum(1 for B in t["blocks"] if j not in B)
    return out


def main():
    kind, n, path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    mod, fx, ext, pairs, mu, desc = AC.model_and_pairs(kind, n)
    D = json.load(open(path))
    idx = {(fx[i], ext[i]): i for i in range(len(mod))}
    tmap = {}
    for T, v in D["types"].items():
        tmap[int(T)] = idx[(tuple(v["fixed"]), (v["ext"][0], tuple(v["ext"][1])))]
    loc = [local_ih(kind, t) for t in mod]

    def pred(i, j):
        return sum(c * loc[j].get(p, 0) for p, c in loc[i].items())
    ok = bad = 0
    sym_bad = 0
    badlist = []
    K = D["koszul"]
    for c, row in K.items():
        for T in D["types"]:
            got = sum(row.get(T, {}).values())
            want = pred(tmap[int(T)], tmap[int(c)])
            if got == want:
                ok += 1
            else:
                bad += 1
                badlist.append((T, c, got, want))
            if T in K and K[T].get(c, {}) != row.get(T, {}):
                sym_bad += 1
    print("pairs (start T, target c) compared: %d; totals equal to sum_p a_T(p) a_c(p): %d; different: %d" % (ok + bad, ok, bad))
    print("symmetry e_T K_h e_c = e_c K_h e_T violated at %d pairs" % sym_bad)
    tot = sum(sum(d.values()) for row in K.values() for d in row.values())
    print("total dim of the Koszul spaces: %d; predicted sum_p A(p)^2 over the targets computed: %d" % (
        tot, sum(pred(tmap[int(T)], tmap[int(c)]) for c in K for T in D["types"])))
    for (T, c, got, want) in badlist[:20]:
        i, j = tmap[int(T)], tmap[int(c)]
        print("   start [%s] dim %d, target [%s] dim %d: computed %d, predicted %d; graded %s" % (
            desc[i], mod[i]["dimK"], desc[j], mod[j]["dimK"], got, want, K[c].get(T)))
    # graded statistics of the diagonal
    diag = Counter()
    for c, row in K.items():
        d = row.get(c, {})
        diag[tuple(sorted((int(h), m) for h, m in d.items()))] += 1
    print("diagonal blocks e_T K e_T (graded) : count  %s" % dict(diag))


if __name__ == "__main__":
    main()


def graded_linear(kind, n, path):
    """graded check for pairs of linear-space components (type D: P empty; type A: blocks only singletons + one block
    containing ... skipped): Ext^h(IC_K, IC_K') = t^{dK + dK' - 2 dM} [dM + 1]_{t^2}, M = span of the common fixed points"""
    mod, fx, ext, pairs, mu, desc = AC.model_and_pairs(kind, n)
    D = json.load(open(path))
    idx = {(fx[i], ext[i]): i for i in range(len(mod))}
    tmap = {int(T): idx[(tuple(v["fixed"]), (v["ext"][0], tuple(v["ext"][1])))] for T, v in D["types"].items()}
    lin = {T for T, i in tmap.items() if kind == "D" and not mod[i]["blocks"]}
    ok = bad = 0
    for c in lin:
        row = D["koszul"].get(str(c), {})
        for T in lin:
            i, j = tmap[T], tmap[c]
            common = set(fx[i]) & set(fx[j])
            if not common:
                want = {}
            else:
                dM = len(common) - 1
                sh = mod[i]["dimK"] + mod[j]["dimK"] - 2 * dM
                want = {sh + 2 * k: 1 for k in range(dM + 1)}
            got = {int(h): m for h, m in row.get(str(T), {}).items()}
            if got == want:
                ok += 1
            else:
                bad += 1
                if bad <= 5:
                    print("   graded mismatch", desc[i], desc[j], got, want)
    print("graded check on pairs of linear-space types (%d types): %d equal, %d different" % (len(lin), ok, bad))


if __name__ == "__main__" and len(sys.argv) > 4 and sys.argv[4] == "--graded-linear":
    graded_linear(sys.argv[1], int(sys.argv[2]), sys.argv[3])
