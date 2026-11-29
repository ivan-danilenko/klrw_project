"""
R20 -- the ideal of normalisations, computed over the WHOLE polynomial ring (not only among the divisors of 12's lambda):
for an adjacent step S_J' -> S_J with generator G(0 -> 0) = lambda rho_p,
    I = { f in Q[r, t, u] : f rho_p is a module map Delta_J' -> Delta_J }
      = intersection over the one-element vertices w' of S_J' of  Ann( [d_J'(w' -> 0) rho_p] in e(s_w') Delta_J ) cap Q[params]
(Singular: quotient + eliminate of the dots).  The problem is homogeneous for the full multigrading and the parameter
degrees are independent, so I is a monomial ideal; 20's claim "lambda_min is the least monomial" is the statement
I = (lambda_min).

    sage -python R20_lambda.py brane 15_data/brane_A3_w2.json
    sage -python R20_lambda.py first 15_data/first_D5_w1_s0.json ...
"""
import os
import sys
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R20_lib as R  # noqa: E402
LD = importlib.import_module("15_load")
log = R.log


def one_step(K, S, T, gen, fast=True):
    D = K.base()
    (b, cf), = list(gen)
    rho = K.monomial(b)
    names = list(D.variable_names())
    pn = [n for n in names if not n.startswith("x_")]
    xn = [n for n in names if n.startswith("x_")]
    blocks = []
    nw = 0
    for wp in S.vertices():
        if len(wp) != 1:
            continue
        y = S.d(wp).get(frozenset())
        if y is None:
            continue
        nw += 1
        s1 = S.state(wp)
        vT = [U for U in T.vertices() if len(U) <= 1]
        E = R.FreeCx(K, vT, len, T.state, T.d, s1, fast=fast)
        v = y * rho
        coords = ["0"] * E.rank(0)
        for bb, c in v:
            h, j = E.idx[(frozenset(), bb)]
            coords[j] = R.poly_str(c, D, "formal")
        L = []
        r0, r1 = E.rank(0), E.rank(1)
        L.append("matrix N%d[%d][%d];" % (nw, r0, max(r1, 1)))
        for (i, j), sp in R.collect(E.mats[1], D, "formal").items():
            L.append("N%d[%d,%d] = %s;" % (nw, i + 1, j + 1, sp))
        L.append("vector v%d = [%s];" % (nw, ",".join(coords)))
        L.append("ideal A%d = quotient(module(N%d), module(v%d));" % (nw, nw, nw))
        L.append("ideal E%d = eliminate(A%d, %s);" % (nw, nw, "*".join(xn)))
        blocks.append("\n".join(L))
    scr = [R.ring_line(D, "formal"), "option(redSB);"] + blocks
    scr.append("ideal I = E1;")
    for i in range(2, nw + 1):
        scr.append("I = intersect(I, E%d);" % i)
    scr.append("I = std(I);")
    scr.append('print("IDEAL " + string(I));')
    for i in range(1, nw + 1):
        scr.append('print("VERTEX %d " + string(std(E%d)));' % (i, i))
    scr.append("quit;")
    res = R.run_singular("\n".join(scr), timeout=3000)
    out = dict(ideal=None, vertices=[])
    for line in res["raw"].splitlines():
        if line.startswith("IDEAL"):
            out["ideal"] = line[6:]
        if line.startswith("VERTEX"):
            out["vertices"].append(line.split(" ", 2)[2])
    if res.get("error"):
        out["error"] = res["error"][:500]
    return cf, out


def main():
    kind = sys.argv[1]
    if kind == "brane":
        br = LD.load_brane(sys.argv[2])
        K = br["ctx"].KLRW
        for (k, m), G in sorted(br["g"].items()):
            if len(br["ideal"][k] - br["ideal"][m]) != 1:
                continue
            cf, out = one_step(K, br["env"][k], br["env"][m], G[frozenset()][frozenset()], fast=False)
            log("S_%d -> S_%d: 12's lambda = %s; ideal of admissible normalisations I = (%s); per one-element vertex: %s %s" % (
                k, m, cf, out["ideal"], out["vertices"], out.get("error", "")))
    else:
        for path in sys.argv[2:]:
            rec = LD.load_first(path)
            K = rec["ctx"].KLRW
            st = rec["step"]
            cf, out = one_step(K, st.S, st.T, rec["G"][frozenset()][frozenset()], fast=True)
            log("%s: 12's lambda = %s; I = (%s); per one-element vertex: %s %s" % (
                os.path.basename(path), cf, out["ideal"], out["vertices"], out.get("error", "")))
    log("DONE")


if __name__ == "__main__":
    main()
