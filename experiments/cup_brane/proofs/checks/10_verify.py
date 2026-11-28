"""
10 -- re-verification of stored step-local normal-form maps: rebuild the map from the JSON term list
(10_data/local_<case>_<k>.json or local2_<case>_<k>.json), form the cone S_k[shift] -> (covered
envelopes) with klrw (its construction asserts d^2 = 0, a computation independent of the matrix Dn
used to find the map), and run a negative control (one coefficient doubled must break d^2 = 0).

    sage -python 10_verify.py local  A4_w2 1 2 ...
    sage -python 10_verify.py local2 D4_w3 1 2 ...
"""
import sys
import os
import json
import importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("10_lib")
from sage.all import QQ  # noqa: E402


def rebuild(C, kind, k):
    rec = json.load(open(os.path.join(L.DATA10, "%s_%s_%d.json" % (kind, C.case, k))))
    if kind == "local":
        gl = L.Glued.local(C, rec["covers"])
        st = L.Step(C, k, gl, verbose=False)
    else:
        L2 = importlib.import_module("10_local2")
        mult = {int(j): info.get("normalising_monomial") for j, info in rec["cover_info"].items()}
        st, _ = L2.setup(C, k, mult)
    terms = {}
    for t in rec["rep_terms"]:
        kk = (t["tgt_env"], tuple(t["tgt_eps"]), tuple(t["src_eps"]), tuple(t["word"]),
              tuple(sorted(t["params"].items())), tuple(sorted(t["dots"].items())))
        terms[kk] = QQ(t["coeff"])
    missing = [kk for kk in terms if kk not in st.index]
    return st, terms, missing


def cone_ok(st, terms):
    v = st.vec_of(terms)
    el = st.element(v)
    try:
        cone = el.cone()
        _ = cone.differential
        return True
    except Exception as e:  # klrw asserts d^2 = 0 in the Differential constructor
        return False


if __name__ == "__main__":
    kind, case = sys.argv[1], sys.argv[2]
    C = L.Case(case)
    for k in [int(a) for a in sys.argv[3:]]:
        st, terms, missing = rebuild(C, kind, k)
        ok = (not missing) and cone_ok(st, terms)
        bad = dict(terms)
        kk0 = next(iter(bad))
        bad[kk0] *= 2
        neg = cone_ok(st, bad)
        L.log("%s %s step %d: %d terms, missing %d, cone d^2 = 0: %s; negative control (one coefficient "
              "doubled) d^2 = 0: %s" % (kind, case, k, len(terms), len(missing), ok, neg))
