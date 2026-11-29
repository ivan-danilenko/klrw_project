"""
R16 -- the unlogged claim of 16 Sec. 5 item 1: "the stored two-twin edge is sigma-self-dual (eps sigma(R~) eps = R~ at
256/256 sources of 345234123; scratch check)".  Loads R~ = G_BC (one-stack, Y side) from 16_data, applies 16_sigma1's
sigma with the vertex signs of sigma(d) = eps d eps, compares; negative control: without eps.  Also re-checks that R~
is anti-chain (d_L R + R d_R = 0) on the cube.

    sage -python R16_twotwin_sigma.py FILE
"""
import os, sys, time, json, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
T = importlib.import_module("16_lib")
SG = importlib.import_module("16_sigma1")
log = T.log

if __name__ == "__main__":
    path = sys.argv[1]
    d = json.load(open(path))
    t0 = time.time()
    for r in d["results"]:
        if "maps" not in r:
            continue
        Y = r["record"]["Y"]
        word = [int(ch) for ch in Y["word"]]
        O = T.onestack(d["ct"], Y["red"], word)
        R = T.map_from_json(O, r["maps"]["Y"]["R"])
        srcs = sorted(R)
        anti = sum(1 for I in srcs if T.addrows(T.compose(T.as_fn(R), O.dR, I, O.zero), T.compose(O.dL, T.as_fn(R), I, O.zero)))
        Sg = SG.Sigma1(O)
        bad, inc = Sg.find_eps()
        sR = Sg.map(R)
        diff = sum(1 for I in srcs if T.addrows(sR.get(I, {}), R.get(I, {}), coeffs=[1, -1]))
        diff_out = sum(1 for I in sR if I not in R and sR[I])
        eps = Sg.eps
        Sg.eps = {I: 1 for I in eps}
        sR0 = Sg.map(R)
        diff0 = sum(1 for I in srcs if T.addrows(sR0.get(I, {}), R.get(I, {}), coeffs=[1, -1]))
        log("%s: Y word %s red %d N=%d: R~ on %d sources; anti-chain defects %d; sigma(d)=eps d eps: %d bad %d incons; "
            "eps sigma(R~) eps != R~ at %d sources (+%d outside); without eps: %d [%.1fs]" % (
                path.split("/")[-1], Y["word"], Y["red"], Y["N"], len(srcs), anti, bad, inc, diff, diff_out, diff0, time.time() - t0))
