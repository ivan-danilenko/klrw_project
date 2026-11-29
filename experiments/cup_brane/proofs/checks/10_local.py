"""
10 -- step-local (first-order) computation: S_k[shift] -> (sum of the envelopes covered by S_k).

    sage -python 10_local.py CASE STEP [STEP ...]      [--compare CHOICE]

The class: the adjacent components of the stored glued complex glue/data/<CASE>.json (klrw
representative over the Laurent ring, rescaled to the polynomial model); checked to be a chain map
into the local codomain.  Then the coordinate conditions of 10_nf.py (all components are adjacent
here) and the N-representative.  With --compare CHOICE the N-representative is compared with the
adjacent components of the full computation stored in 10_data/batch_<CASE>_<CHOICE>.json.
Writes 10_data/local_<CASE>_<STEP>.json.
"""
import sys
import os
import json
import importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("10_lib")
NF = importlib.import_module("10_nf")
B = importlib.import_module("10_batch")
from sage.all import QQ, vector  # noqa: E402


def run(case, k, C=None, compare=None):
    C = C or L.Case(case)
    covers = C.covers(k)
    gl = L.Glued.local(C, covers)
    st = L.Step(C, k, gl)
    dump = L.dump_terms(C, k, covers)
    missing = [kk for kk in dump if kk not in st.index]
    v = st.vec_of({kk: c for kk, c in dump.items() if kk in st.index})
    ok = st.is_cycle(v)
    L.log("  covers %s; dump class: %d terms (%d not in M), chain map: %s; null-homotopic: %s"
          % (covers, len(dump), len(missing), ok, v in st.Bmod if st.dimB else v.is_zero()))
    assert ok and not missing
    conds = [c for c in NF.standard_conditions() if "adjacent" not in c[0]]
    res, P = NF.analyse(st, v, conds, out=L.log)
    nf = res["(b1)+Xin5"][0]
    rec = dict(step=k, covers=covers, dimZ=st.dimZ, dimB=st.dimB, graded_maps=len(st.keys),
               conditions={name: (None if sol is None else dim) for name, (sol, dim) in res.items()},
               chosen="(b1)+Xin5" if nf is not None else "dump",
               rep_terms=B.term_list(st, nf if nf is not None else v))
    if compare:
        D = json.load(open(os.path.join(L.DATA10, "batch_%s_%s.json" % (case, compare))))
        full = [r for r in D["steps"] if r["step"] == k][0]
        fullterms = {}
        for t in full["rep_terms"]:
            if t["tgt_env"] in covers:
                kk = (t["tgt_env"], tuple(t["tgt_eps"]), tuple(t["src_eps"]), tuple(t["word"]),
                      tuple(sorted(t["params"].items())), tuple(sorted(t["dots"].items())))
                fullterms[kk] = QQ(t["coeff"])
        loc = {kk: QQ(c) for kk, c in st.terms(nf).items()} if nf is not None else {}
        ratio = set()
        for kk in set(loc) | set(fullterms):
            a, b = loc.get(kk, 0), fullterms.get(kk, 0)
            ratio.add(None if (a == 0 or b == 0) else a / b)
        L.log("  comparison with the full computation (%s): ratios %s (%d / %d terms)" % (
            compare, ratio, len(loc), len(fullterms)))
        rec["compare"] = sorted(str(x) for x in ratio)
    json.dump(rec, open(os.path.join(L.DATA10, "local_%s_%d.json" % (case, k)), "w"), indent=1,
              default=lambda o: int(o) if str(o).lstrip("-").isdigit() else str(o))
    return rec


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    compare = None
    if "--compare" in sys.argv:
        compare = sys.argv[sys.argv.index("--compare") + 1]
        args = [a for a in args if a != compare]
    case = args[0]
    C = L.Case(case)
    for k in [int(a) for a in args[1:]]:
        run(case, k, C, compare)
