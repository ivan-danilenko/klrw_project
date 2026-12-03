"""
36 -- relation spaces from front 37's LOCAL RULE (36's copy 36_rule37.py; not refereed) instead of the propagation:
off-diagonal R(T, V) = the left kernel of the coordinate matrix X stored by 36_rule37.py (36_data/rule37_CASE.json.gz, Phi
normalisation, exact), diagonal D(T) from Rule 32.8 (36_data/rule_CASE.json.gz).  Written to 36_data/rel37_CASE.json.gz
in the format of 36_gauge.py's output, so that 36_koszul.py --rel rel37 builds the complex from it.
If 36_data/rel_CASE.json.gz (propagation + gauge) exists, the two are compared block by block (exact row spaces).

    sage -python 36_rel37.py CASE
"""
import os
import sys
import time
from fractions import Fraction
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib  # noqa: E402
X = importlib.import_module("36_lib")
log = X.log
from sage.all import QQ, matrix  # noqa: E402


def main():
    case = sys.argv[1]
    t0 = time.time()
    r37 = X.jload(os.path.join(X.DATA, "rule37_%s.json.gz" % case))
    rule = X.jload(os.path.join(X.DATA, "rule_%s.json.gz" % case))
    cart = X.jload(os.path.join(X.DATA, "cartan_%s.json.gz" % case))
    from collections import defaultdict
    out = defaultdict(list)
    for a, b in cart["arrows"]:
        out[a].append(b)
    mids, rel = {}, {}
    for T in range(cart["ntypes"]):
        for U in out[T]:
            for V in out[U]:
                mids.setdefault("%d,%d" % (T, V), set()).add(U)
    mids = {k: sorted(v) for k, v in mids.items()}
    st = Counter()
    for k, Us in mids.items():
        T, V = (int(x) for x in k.split(","))
        if T == V:
            e = rule["types"][str(T)]
            assert e["cert"] and e["nbrs"] == Us
            rel[k] = [[[e["nbrs"][i], c] for i, c in row] for row in e["ker"]]
            st["diagonal from Rule 32.8"] += 1
            continue
        rec = r37["rec"].get(k)
        if rec is None:
            st["off-diagonal pair MISSING in the 37 output"] += 1
            continue
        assert rec["U"] == Us
        Xm = [[QQ(Fraction(x)) for x in row] for row in rec["X"]]
        if not rec["X"] or not Xm[0]:
            rel[k] = [[[U, "1"]] for U in Us]
        else:
            K = matrix(QQ, Xm).left_kernel().basis()
            rel[k] = [[[Us[i], str(v[i])] for i in range(len(Us)) if v[i]] for v in K]
        st["off-diagonal from the local rule"] += 1
    X.jdump(dict(case=case, source="36_rel37.py: off-diagonal relations from front 37's local rule (36_rule37.py), diagonal "
                                   "from Rule 32.8", mids=mids, rel=rel), os.path.join(X.DATA, "rel37_%s.json.gz" % case))
    log("rel37 written: %s" % dict(st))
    fn = os.path.join(X.DATA, "rel_%s.json.gz" % case)
    if os.path.exists(fn):
        mine = X.jload(fn)
        cmp_ = Counter()
        for k, Us in mids.items():
            ui = {U: i for i, U in enumerate(Us)}
            A = mine["rel"].get(k) or []
            B = rel.get(k) or []
            Ma = matrix(QQ, len(A), len(Us), {(i, ui[int(U)]): QQ(Fraction(c)) for i, r in enumerate(A) for U, c in r})
            Mb = matrix(QQ, len(B), len(Us), {(i, ui[int(U)]): QQ(Fraction(c)) for i, r in enumerate(B) for U, c in r})
            same = Ma.rank() == Mb.rank() == (Ma.stack(Mb).rank() if (A or B) else 0)
            cmp_["equal" if same else "DIFFERENT"] += 1
        log("comparison with 36_data/rel_%s (propagation + gauge): %s" % (case, dict(cmp_)))
    log("done [%.0fs]" % (time.time() - t0))


if __name__ == "__main__":
    main()
