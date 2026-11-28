"""
10 -- all steps of one case: dimensions and candidate normal-form conditions per step.

    sage -python 10_batch.py CASE [choice]      choice in {klrw, mono}  (default mono)

The codomain at step k is the full glued complex C_{<k}, built from the representatives chosen at
the earlier steps: 'klrw' = the klrw representative of the Ext class, 'mono' = the particular
strand-monotone solution of L.affine_solve (if one exists; else klrw).
Writes 10_data/batch_<CASE>_<choice>.json (summary + the chosen representatives as term lists).
"""
import sys
import os
import json
import time
import importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("10_lib")
NF = importlib.import_module("10_nf")
from sage.all import QQ  # noqa: E402


def term_list(st, v):
    out = []
    for i, c in sorted(v.dict().items()):
        if not c:
            continue
        kk = st.keys[i]
        ch, s = st.desc(kk)
        out.append(dict(tgt_env=kk[0], tgt_eps=list(kk[1]), src_eps=list(kk[2]), word=list(kk[3]),
                        params=dict(kk[4]), dots=dict(kk[5]), coeff=str(c), moves=ch, source=s))
    return out


def main(case, choice="mono", last=None):
    t0 = time.time()
    C = L.Case(case)
    L.log("case", case, "elements:", " ".join("%s:c%d" % (p, C.colour[p]) for p in C.elems))
    for j in range(C.nenv):
        L.log("  S_%d ideal %s" % (j, sorted(C.ideal[j], key=lambda x: int(x[1:]))))
    gl = L.Glued.start(C, 0)
    summary = []
    conds = NF.standard_conditions()
    nsteps = C.nenv - 1 if last is None else last
    for k in range(1, nsteps + 1):
        st = L.Step(C, k, gl)
        v0 = st.ext_rep()
        res, P = NF.analyse(st, v0, conds, out=L.log)
        rec = dict(step=k, covers=C.covers(k), moved=[sorted(C.ideal[k] - C.ideal[j]) for j in C.covers(k)],
                   graded_maps=len(st.keys), homotopy_coords=len(st.hkeys), dimZ=st.dimZ, dimB=st.dimB,
                   seconds=st.seconds,
                   conditions={name: (None if sol is None else dim) for name, (sol, dim) in res.items()})
        NAMES = {"mono": "(b1) strand-monotone", "nfmin": "(b1)+Xmin, adjacent only", "nfmax": "(b1)+Xmax, adjacent only",
                 "fullmin": "(b1)+Xmin", "fullmax": "(b1)+Xmax",
                 "nfin": "(b1)+Xin, adjacent only", "nfout": "(b1)+Xout, adjacent only",
                 "fullin": "(b1)+Xin", "fullout": "(b1)+Xout", "nfin2": "(b1)+Xin2", "nfin3": "(b1)+Xin3", "nfin5": "(b1)+Xin5", "nfout5": "(b1)+Xout5"}
        rep, rec["chosen"] = v0, "klrw"
        if choice in NAMES:
            for nm in ([NAMES[choice]] + ([NAMES["mono"]] if choice != "mono" else [])):
                if res[nm][0] is not None:
                    rep, rec["chosen"] = res[nm][0], nm
                    break
        assert st.is_cycle(rep)
        rec["rep_terms"] = term_list(st, rep)
        summary.append(rec)
        json.dump(dict(case=case, choice=choice, steps=summary), open(os.path.join(L.DATA10, "batch_%s_%s.json" % (case, choice)), "w"), indent=1, default=lambda o: int(o) if hasattr(o, "is_integer") or str(o).lstrip("-").isdigit() else str(o))
        if k < C.nenv - 1:
            gl = gl.cone(k, st.element(rep))
    L.log("done [%.1fs]" % (time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "mono", int(sys.argv[3]) if len(sys.argv) > 3 else None)
