"""
14 section 5.2: the (iii q) coefficients of an adjacent gluing component are the coefficients of the expansion of
c_0 (the constant part of the renormalised bigon of p) in the renormalised bigons Q_q of the block, times the
normalisation (lambda on the X side, mu on the Y side).  Compared with 12's sigma-generator at the base vertex
(p in B_L, every other element in its lowest state): the uncrossed terms  p: BL>BR, q one region right.

    python3 14_roles.py TYPE RANK NODE [--steps K,..]
"""
import os, sys, importlib, random
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
NM = importlib.import_module("14_norm")
WD = importlib.import_module("14_words")
L = importlib.import_module("12_lib")
SG = importlib.import_module("12_sigma")


def run(t, rank, node, which=None):
    P, pred = NM.predict(t, rank, node)
    Sy = NM.SY[0]
    _, steps = WD.step_words(t, rank, node)
    ctx = L.Ctx(P)
    tot = agree = absent = other = 0
    for i, (J, p) in enumerate(P.adjacent_steps()):
        if which is not None and i not in which:
            continue
        r = steps[i]
        d = pred[i]
        wr = [int(ch) for ch in r["rword"]]
        wl = [int(ch) for ch in r["lword"]]
        _, _, cY = NM.expansion(Sy, wr, r["kR"])
        _, _, cX = NM.expansion(Sy, wl, r["kL"])
        predq = {}
        for j, q in enumerate(r["right"][:-1]):
            if cY[j] != 0:
                predq[q] = Sy.K(d["mu"]) * cY[j]
        for j, q in enumerate(r["left"][:-1]):
            if cX[j] != 0:
                predq[q] = Sy.K(d["lam"]) * cX[j]
        step = L.StepData(ctx, J, p)
        sg = SG.SigmaGen(step, random.Random(1))
        U = frozenset([p])
        got = {}
        for U2, x in sg.G(U).items():
            if p in U2 or len(U2) != 1:
                continue
            (q,) = U2
            for mv, cf in L.show_element(step, U, U2, x):
                if "(" not in mv:
                    got[q] = cf
        line = []
        for q in sorted(set(predq) | set(got), key=lambda z: int(z[1:])):
            pq, gq = predq.get(q), got.get(q)
            tot += 1
            if pq is not None and gq is not None:
                ok = Sy.K(Sy.par(str(gq))) in (pq, -pq)
                agree += ok
                other += not ok
                line.append("%s:%s" % (q, "=" if ok else "DIFF(pred %s, 12 %s)" % (pq, gq)))
            elif pq is not None:
                absent += 1
                line.append("%s:pred %s, 12 none (crossed?)" % (q, pq))
            else:
                other += 1
                line.append("%s:12 %s, pred 0" % (q, gq))
        print("step %d p=%s: %s" % (i, p, "  ".join(line)), flush=True)
    print("SUMMARY %s%d w%d: %d coefficients, %d equal (up to sign), %d predicted but uncrossed term absent in 12, %d other" % (t, rank, node, tot, agree, absent, other))


if __name__ == "__main__":
    which = [int(x) for x in sys.argv[sys.argv.index("--steps") + 1].split(",")] if "--steps" in sys.argv else None
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), which)
