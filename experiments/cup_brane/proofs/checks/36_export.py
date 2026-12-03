"""
36 -- export of 36's complex in the format of the stored minimal resolutions (26_data/kosz26*_CASE.json; read by front
28's loader 28_load.py), AT PARAMETERS 1: every element is written parameter-free (its KLRW-basis coefficients evaluated
at r = t = u = 1, Laurent exponents dropped).  So the file is a complex over the algebra at the parameter point 1 only
(26 Lemma 26.15 applies there); no Laurent lift (potential) is made.

The KLRW-basis expansion of Phi_TU = g_T psi_{i_1} ... psi_{j_1} ... g_U is computed in klrw one generator at a time (as
36_klrw.py / R32_klrw_lambda.py), through R26b_d2.Lau (read-only); each expansion is checked against 36's evaluation-form
operator of Phi_TU (36_lib.EvalRep) -- an independent check of the expansion.

Output 36_data/kosz36_CASE.json.gz: summands {id, type, h, koszul_index, state, idempotent}, differential {src, tgt,
arrow "T->U", element}; conventions as 26's files.

    sage -python 36_export.py CASE
"""
import os
import sys
import time
from fractions import Fraction
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib  # noqa: E402
X = importlib.import_module("36_lib")
GA = importlib.import_module("36_gauge")
KL = importlib.import_module("36_klrw")
log = X.log
from sage.all import QQ  # noqa: E402


def at_one_json(Kx, x):
    one = Kx.at_one(x)
    out = []
    for (b, de), c in one.items():
        out.append(dict(right_state=KL.json_state(b.right_state()), word=list(b.word()),
                        dots={nm: int(e) for nm, e in zip(Kx.L.DN, de) if e}, coeff=str(c), laurent={}))
    return out


def main():
    case = sys.argv[1]
    t0 = time.time()
    ty = X.jload(os.path.join(X.DATA, "types_%s.json.gz" % case))
    cart = X.jload(os.path.join(X.DATA, "cartan_%s.json.gz" % case))
    kz = X.jload(os.path.join(X.DATA, "kosz_%s.json.gz" % case))
    arrows = sorted(tuple(a) for a in cart["arrows"])
    Kx = KL.K(case, ty)
    E = X.EvalRep(case, X.parse_state(ty["states"][0]))
    A = GA.Arrows(case, ty, E)
    used = sorted(set((c[3], c[4]) for c in kz["components"]))
    aj = {}
    st = Counter()
    for n, (T, U) in enumerate(used):
        js = at_one_json(Kx, Kx.Phi(T, U))
        op = E.from_json(Kx.st[T], js)
        st["klrw expansion = 36's operator" if not ((op - A.Phi(T, U)) % E._mq).any() else "MISMATCH"] += 1
        aj[(T, U)] = js
        Kx.phi.pop((T, U), None)
        A.phi.pop((T, U), None)
        if n % 400 == 399:
            Kx.clear()
        if n % 2000 == 1999:
            log("   %d / %d arrows expanded; %s [%.0fs, %.2f GB]" % (n + 1, len(used), dict(st), time.time() - t0,
                                                                  X.rss_gb()))
    log("arrows: %d expanded in klrw at parameters 1; %s [%.0fs]" % (len(used), dict(st), time.time() - t0))
    assert st.get("MISMATCH", 0) == 0
    summ = []
    for i, (T, h, r) in enumerate(kz["summands"]):
        g = [dict(t, coeff="1", laurent={}) for t in ty["g_json"][T]]
        s = X.parse_state(ty["states"][T])
        summ.append(dict(id=i, type=T, h=h, koszul_index=r, state=" ".join(("W%d" % -a) if a < 0 else ("V%d" % a)
                                                                            for a in s), idempotent=g))
    diff = []
    for (s, t, c, T0, T1) in kz["components"]:
        cf = Fraction(c)
        el = [dict(x, coeff=str(QQ(Fraction(x["coeff"]) * cf))) for x in aj[(T0, T1)]]
        diff.append(dict(src=s, tgt=t, arrow="%d->%d" % (T0, T1), element=el))
    fn = os.path.join(X.DATA, "kosz36_%s.json.gz" % case)
    X.jdump(dict(source="36_export.py (36's end-to-end construction: types and C' from the states, arrows Phi_TU, relations "
                        "by joint propagation + gauge fixing, Koszul spaces from the relations; AT PARAMETERS 1)",
                 case=case,
                 conventions="klrw: products first-then, dots at the source (left), element = coeff * dots * braid; a "
                             "component a -> b is right multiplication P_a -> P_b; all parameters r, t, u = 1",
                 summands=summ, differential=diff), fn)
    log("RESULT %s: written %s (%d summands, %d components) [%.0fs, %.2f GB]" % (case, fn, len(summ), len(diff),
                                                                               time.time() - t0, X.rss_gb()))


if __name__ == "__main__":
    main()
