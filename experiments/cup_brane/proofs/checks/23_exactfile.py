"""
23, round 4 -- COPY of R21b_exact.py (the referee's exactness check of 21 section 7.3) with two changes only: the complex
is read from the file given on the command line (format of 21_data/minres_A3_w2.json) instead of the fixed path, and the
Singular script is written to 23_logs/exactfile_<tag>.sing.  Everything else (states, presentation, Singular commands,
negative control) is unchanged.  Original docstring:
R21b (referee of 21 section 7.3) -- exactness and H_0 of the stored minimal complex 21_data/minres_A3_w2.json, at
parameters 1, at EVERY state s of the block (all 180 arrangements of W2 W2 1 2 2 3), in ALL degrees, independently of
the brane and of the elimination maps.

    sage -python R21b_exact.py [--neg]

For a state s, e_s A e_t is a free left module over S_s = Q[x_1_1, x_2_1, x_2_2, x_3_1] (klrw stores the dots at the
left end, checked in R21b_minres / by hand) with basis the two klrw basis braids s -> t.  The summand A g_a gives
e_s A g_a = coker(R_{1-g_a} : S^2 -> S^2) (right multiplication), the component x_ab gives the S-linear map
R_{x_ab}.  So e_s P_. is a complex of finitely presented S-modules M_h = S^{r_h}/N_h with maps Phi_h, and Singular
computes, as for front 20 section 5,
    H_0 = S^{r_0} / (Phi_1 + N_0)          (vdim = its Q-dimension, -1 if infinite),
    H_h = modulo(Phi_h, N_{h-1}) / (Phi_{h+1} + N_h)   (zero iff reduce(...) = 0),
plus d^2 = 0 on the presented complex (Phi_h Phi_{h+1} in N_{h-1}).
Negative control (always run): H_7 recomputed without Phi_8 must be non-zero.  --neg: one component doubled.
Products: klrw (R21b_minres's Laurent objects), parameters evaluated at 1 afterwards.
"""
import os
import sys
import json
import time
import itertools
import subprocess
import importlib
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
M = importlib.import_module("R21b_minres")
from sage.all import QQ  # noqa: E402

log = M.log
K, A = M.K, M.A
SVAR = {"x_1_1": "x11", "x_2_1": "x21", "x_2_2": "x22", "x_3_1": "x31"}
SING = "/opt/anaconda3/envs/sage/bin/Singular"


def poly_str(terms):
    """terms: {dexp: coeff} -> Singular polynomial string"""
    out = []
    for de, c in sorted(terms.items()):
        if not c:
            continue
        mon = "*".join("%s^%d" % (SVAR[n], e) for n, e in zip(M.DN, de) if e)
        cs = str(QQ(c))
        out.append("(%s)" % cs + ("*" + mon if mon else ""))
    return "+".join(out) if out else "0"


def main(neg=False):
    d = json.load(open(FILE))
    S = {s["id"]: s for s in d["summands"]}
    ids = sorted(S)
    st = {a: M.state(S[a]["state"]) for a in ids}
    h = {a: S[a]["h"] for a in ids}
    g = {a: M.parse(S[a]["idempotent"]) for a in ids}
    dd = defaultdict(dict)
    for c in d["differential"]:
        dd[c["src"]][c["tgt"]] = M.parse(c["element"])
    if neg:
        a0 = sorted(dd)[3]
        b0 = sorted(dd[a0])[0]
        dd[a0][b0] = M.add(dd[a0][b0], dd[a0][b0])
        log("NEGATIVE CONTROL: component %d -> %d doubled" % (a0, b0))
    H = max(h.values())
    byh = defaultdict(list)
    for a in ids:
        byh[h[a]].append(a)
    zero_p = tuple([0] * len(M.PN))
    states = sorted(set(itertools.permutations(["W2", "W2", "1", "2", "2", "3"])))
    log("%d states; summands by h %s" % (len(states), {k: len(v) for k, v in sorted(byh.items())}))
    lines = ["ring R = 0,(x11,x21,x22,x31),dp;", "option(redSB);", "option(noredefine);",
             "matrix P; matrix N; module Z; module B; int v; int s;"]
    t0 = time.time()
    for si, stt in enumerate(states):
        s = A.state(" ".join(stt))
        rows = {}
        for hh in range(H + 1):
            rr = []
            for a in byh[hh]:
                for w in K.KLRWBraid.braids_by_states(s, st[a]):
                    rr.append((a, w))
            rows[hh] = rr
        ridx = {hh: {key: i for i, key in enumerate(rows[hh])} for hh in rows}

        def coords(z, hh):
            """params-1 element z (sum over summands b of degree hh: dict b -> element) -> column vector"""
            col = ["0"] * len(rows[hh])
            for b, el in z.items():
                one = M.at_one(el)
                bypos = defaultdict(dict)
                for (br, de), c in one.items():
                    bypos[ridx[hh][(b, br)]][de] = c
                for i, terms in bypos.items():
                    col[i] = poly_str(terms)
            return col
        mats = {}
        for hh in range(H + 1):
            # N_hh : columns (a, w) -> psi_w (1 - g_a)
            cols = []
            for (a, w) in rows[hh]:
                psi = {(w, tuple([0] * len(M.DN))): {zero_p: QQ(1)}}
                z = M.add(psi, M.mul(psi, g[a]), -1)
                cols.append(coords({a: z}, hh))
            mats[("N", hh)] = cols
            if hh >= 1:
                cols = []
                for (a, w) in rows[hh]:
                    psi = {(w, tuple([0] * len(M.DN))): {zero_p: QQ(1)}}
                    z = {b: M.mul(psi, x) for b, x in dd[a].items()}
                    cols.append(coords(z, hh - 1))
                mats[("P", hh)] = cols
        M._PC.clear()

        def mdef(name, cols, nrows):
            ncols = len(cols)
            ent = [cols[j][i] for i in range(nrows) for j in range(ncols)]
            return "matrix %s[%d][%d] = %s;" % (name, nrows, ncols, ", ".join(ent))
        L = ["// state %d %s" % (si, " ".join(stt))]
        for hh in range(H + 1):
            L.append(mdef("N%d" % hh, mats[("N", hh)], len(rows[hh])))
            if hh >= 1:
                L.append(mdef("P%d" % hh, mats[("P", hh)], len(rows[hh - 1])))
        out = ['"RES %d"' % si]
        L.append("B = std(module(P1) + module(N0)); v = vdim(B);")
        out.append("string(v)")
        for hh in range(1, H + 1):
            L.append("Z = modulo(module(P%d), module(N%d));" % (hh, hh - 1))
            if hh < H:
                L.append("B = std(module(P%d) + module(N%d));" % (hh + 1, hh))
            else:
                L.append("B = std(module(N%d));" % hh)
            L.append("int h%d = size(reduce(Z, B));" % hh)
            out.append("string(h%d)" % hh)
        for hh in range(1, H):
            L.append("int c%d = size(reduce(module(P%d*P%d), std(module(N%d))));" % (hh, hh, hh + 1, hh - 1))
            out.append("string(c%d)" % hh)
        # negative control: H_{H-1} without Phi_H
        L.append("Z = modulo(module(P%d), module(N%d)); B = std(module(N%d)); int ng = size(reduce(Z, B));" % (
            H - 1, H - 2, H - 1))
        out.append("string(ng)")
        L.append("print(" + " + \" \" + ".join(out) + ");")
        L.append("kill " + ", ".join(["N%d" % hh for hh in range(H + 1)] + ["P%d" % hh for hh in range(1, H + 1)] +
                                     ["h%d" % hh for hh in range(1, H + 1)] + ["c%d" % hh for hh in range(1, H)] + ["ng"]) + ";")
        lines.extend(L)
        if si % 20 == 0:
            log("  state %d/%d built (%.0fs)" % (si, len(states), time.time() - t0))
    lines.append("quit;")
    tag = "_neg" if neg else ""
    scr = os.path.join(HERE, "23_logs", "exactfile_%s%s.sing" % (os.path.basename(FILE).split(".")[0], tag))
    open(scr, "w").write("\n".join(lines) + "\n")
    log("Singular script written (%d lines, %.1f MB); running" % (len(lines), os.path.getsize(scr) / 1e6))
    res = subprocess.run([SING, "-q", scr], capture_output=True, text=True, timeout=3000)
    outl = [l for l in res.stdout.splitlines() if l.startswith("RES")]
    if res.stderr.strip() or len(outl) != len(states):
        log("Singular stderr / unexpected output:", res.stderr[-2000:], res.stdout[-2000:])
    H0 = Counter()
    nonexact = []
    d2bad = []
    negok = 0
    for l in outl:
        w = l.split()
        si = int(w[1])
        v = int(w[2])
        hs = [int(x) for x in w[3:3 + H]]
        cs = [int(x) for x in w[3 + H:3 + H + H - 1]]
        ng = int(w[-1])
        name = " ".join(states[si])
        if v:
            H0[(name, v)] += 1
        if any(hs):
            nonexact.append((name, hs))
        if any(cs):
            d2bad.append((name, cs))
        if ng:
            negok += 1
    log("states processed by Singular: %d of %d" % (len(outl), len(states)))
    log("d^2 = 0 on the presented complexes at every state: %s (bad %d)" % (not d2bad, len(d2bad)))
    log("exact in every homological degree h >= 1 at every state: %s (non-exact states %d) %s" % (
        not nonexact, len(nonexact), nonexact[:5]))
    log("H_0 non-zero at: %s (all other states: H_0 = 0)" % dict(H0))
    log("negative control (H_%d without Phi_%d) non-zero at %d of %d states" % (H - 1, H, negok, len(outl)))


if __name__ == "__main__":
    FILE = sys.argv[1]
    main(neg="--neg" in sys.argv)
