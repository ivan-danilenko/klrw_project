"""
12 section 3.5: interlaced pairs of type II.  The stored N-map of a side-L step, transported by sigma to
the mirrored (side-R) step, compared with the Y-side rules of 12_full there.

    python3 12_typeII.py A4_w2 9 8
"""
import sys, os, importlib
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("12_lib")
DA = importlib.import_module("12_data")
SG = importlib.import_module("12_sigma")
FG = importlib.import_module("12_full")
SH = importlib.import_module("12_show")
log = L.log

if __name__ == "__main__":
    case, k, j0 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    tree = case.endswith("_tree")
    for ci, ctx, kk, j, p, step, M, n in DA.load_case(case):
        if kk != k or j != j0:
            continue
        sg = SG.SigmaGen(step)
        ms = sg.mstep
        allE = sg.all
        # sigma(data): the mirrored-step map  V (in ms.S) -> W (in ms.T), V = all - U2, W = all - U
        sig = SG.Sigma(ctx)
        Mm = defaultdict(dict)
        for U, row in M.items():
            for U2, x in row.items():
                V, W = allE - U2, allE - U
                y = sig(x, step.S, U, step.T, U2, ms.S, V, ms.T, W) if False else None
        # sigma is an involution: apply the same formula with the roles of the envelopes exchanged
        for U, row in M.items():
            for U2, x in row.items():
                V, W = allE - U2, allE - U
                y = sig(x, step.S, U, step.T, U2, ms.S, V, ms.T, W)
                Mm[V][W] = y
        # vertex signs for the mirrored envelopes are irrelevant for supports; compare supports and |coeff|
        g = sg.gX
        Gm = {V: sg.ypart(g, V) for V in ms.S.vertices()}
        data = defaultdict(dict); mine = defaultdict(dict)
        for V, U2, mv, c, s_ in SH.terms_of(ms, Mm, False):
            data[mv][L.fmt_st(ms.S, V)] = c
        for V, U2, mv, c, s_ in SH.terms_of(ms, Gm, False):
            mine[mv][L.fmt_st(ms.S, V)] = c
        log("mirrored step: p=%s J=%s chains %s" % (ms.p, sorted(ms.J), ms.chains))
        log("pairs R:", [(d["a"], d["b"], d["zin"], d["zout"]) for d in g.pairs["R"]])
        for mv in sorted(set(data) | set(mine), key=lambda m: (len(m.split()), m)):
            if " BL>C" in mv and len(mv.split()) == 1:
                continue
            a, b = set(data[mv]), set(mine[mv])
            if a == b:
                continue
            log("[%s] data %d mine %d" % (mv, len(a), len(b)))
            for s_ in sorted(a | b):
                log("     %-50s data %-38s mine %s" % (s_.replace(ms.p + "=BL ", ""), str(data[mv].get(s_))[:38], str(mine[mv].get(s_))[:38]))
