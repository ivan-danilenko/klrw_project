"""
23, round 5 -- exactness and H_0 of an explicit complex over the KLRW algebra at chosen states of the block, at parameters 1
over Q: the method of R21b_exact.py / 23_exactfile.py (unchanged: e_s A e_t is a free module over S_s = Q[dots at the left
state] with basis the klrw basis braids s -> t; e_s A g_a = coker(R_{1-g_a}); components act by right multiplication;
Singular computes H_0 = S^{r_0}/(Phi_1 + N_0) (vdim) and H_h = modulo(Phi_h, N_{h-1}) / (Phi_{h+1} + N_h), and d^2 = 0 on
the presented complex), generalised from sl_4 omega_2 to any case (algebra from 23_laur.init), and run on a SAMPLE of
states (all states of the block is too large for D_4 / sl_5: 5040 states).

    sage -python 23_exactD.py CASE FILE [--states support|random:N|all] [--neg] [--seed S]

FILE: complex in the format of 21_data/minres_A3_w2.json (23_data/kosz_CASE.json from 23_closedD.py).
--states support: the states where ch(L_cover) != 0 (where H_0 must be L) plus their ... ; random:N adds N random states.
Negative control (always): H_{H-1} recomputed without Phi_H must be non-zero; --neg: one component doubled.
"""
import os
import sys
import json
import time
import random
import subprocess
import importlib
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("23_laur")
CH = importlib.import_module("23_chars")
from sage.all import QQ  # noqa: E402

log = L.log
WORD = {"A3_w2": (["A", 3], "W2 2 1 3 2 W2"), "D4_w1": (["D", 4], "1 1 W1 2 3 4 2 W1"),
        "A4_w2": (["A", 4], "1 2 W2 2 3 W3 4 3")}
SING = "/opt/anaconda3/envs/sage/bin/Singular"


def main():
    a = sys.argv[1:]
    case, FILE = a[0], a[1]
    mode = a[a.index("--states") + 1] if "--states" in a else "support"
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 1
    neg = "--neg" in a
    ct, word = WORD[case]
    L.init(ct, word)
    SVAR = {nm: nm.replace("_", "") for nm in L.DN}
    d = json.load(open(FILE))
    S = {s["id"]: s for s in d["summands"]}
    ids = sorted(S)
    st = {x: L.state(S[x]["state"]) for x in ids}
    h = {x: S[x]["h"] for x in ids}
    g = {x: L.parse(S[x]["idempotent"]) for x in ids}
    dd = defaultdict(dict)
    for c in d["differential"]:
        dd[c["src"]][c["tgt"]] = L.parse(c["element"])
    if neg:
        a0 = sorted(dd)[3]
        b0 = sorted(dd[a0])[0]
        dd[a0][b0] = L.add(dd[a0][b0], dd[a0][b0])
        log("NEGATIVE CONTROL: component %d -> %d doubled" % (a0, b0))
    H = max(h.values())
    byh = defaultdict(list)
    for x in ids:
        byh[h[x]].append(x)
    chars = json.load(open(os.path.join(HERE, "23_data", "chars_%s.json" % case)))
    cover = [nm for nm, c in chars["components"].items() if c["codim"] == 0][0]
    supp = sorted(chars["chars"][cover])
    allst = CH.block_states(tuple(CH.FP.tok(x) for x in word.split()))
    allst = [" ".join(("W%d" % c) if k == "r" else str(c) for k, c in s) for s in allst]
    states = list(supp)
    rnd = random.Random(seed)
    if mode.startswith("random:"):
        others = [s for s in allst if s not in supp]
        states += rnd.sample(others, int(mode.split(":")[1]))
    elif mode == "all":
        states = sorted(set(allst))
    log("%s: %d summands (by h %s); %d states (support of L: %d)" % (
        case, len(ids), {k: len(v) for k, v in sorted(byh.items())}, len(states), len(supp)))

    def poly_str(terms):
        out = []
        for de, c in sorted(terms.items()):
            if not c:
                continue
            mon = "*".join("%s^%d" % (SVAR[nm], e) for nm, e in zip(L.DN, de) if e)
            out.append("(%s)" % str(QQ(c)) + ("*" + mon if mon else ""))
        return "+".join(out) if out else "0"
    lines = ["ring R = 0,(%s),dp;" % ",".join(SVAR[nm] for nm in L.DN), "option(redSB);", "option(noredefine);",
             "matrix P; matrix N; module Z; module B; int v;"]
    t0 = time.time()
    ZD = tuple([0] * len(L.DN))
    ZP = tuple([0] * len(L.PN))
    for si, sname in enumerate(states):
        s = L.state(sname)
        rows = {}
        for hh in range(H + 1):
            rr = []
            for x in byh[hh]:
                for w in L.K.KLRWBraid.braids_by_states(s, st[x]):
                    rr.append((x, w))
            rows[hh] = rr
        ridx = {hh: {key: i for i, key in enumerate(rows[hh])} for hh in rows}

        def coords(z, hh):
            col = ["0"] * len(rows[hh])
            for b, el in z.items():
                one = L.at_one(el)
                bypos = defaultdict(dict)
                for (br, de), c in one.items():
                    bypos[ridx[hh][(b, br)]][de] = c
                for i, terms in bypos.items():
                    col[i] = poly_str(terms)
            return col
        mats = {}
        for hh in range(H + 1):
            cols = []
            for (x, w) in rows[hh]:
                psi = {(w, ZD): {ZP: QQ(1)}}
                z = L.add(psi, L.mul(psi, g[x]), -1)
                cols.append(coords({x: z}, hh))
            mats[("N", hh)] = cols
            if hh >= 1:
                cols = []
                for (x, w) in rows[hh]:
                    psi = {(w, ZD): {ZP: QQ(1)}}
                    z = {b: L.mul(psi, y) for b, y in dd[x].items()}
                    cols.append(coords(z, hh - 1))
                mats[("P", hh)] = cols

        def mdef(name, cols, nrows):
            ncols = len(cols)
            if nrows == 0 or ncols == 0:
                return "matrix %s[%d][%d];" % (name, max(nrows, 1), max(ncols, 1))
            ent = [cols[j][i] for i in range(nrows) for j in range(ncols)]
            return "matrix %s[%d][%d] = %s;" % (name, nrows, ncols, ", ".join(ent))
        Ls = ["// state %d %s" % (si, sname)]
        for hh in range(H + 1):
            Ls.append(mdef("N%d" % hh, mats[("N", hh)], len(rows[hh])))
            if hh >= 1:
                Ls.append(mdef("P%d" % hh, mats[("P", hh)], len(rows[hh - 1])))
        out = ['"RES %d"' % si]
        Ls.append("B = std(module(P1) + module(N0)); v = vdim(B);")
        out.append("string(v)")
        for hh in range(1, H + 1):
            Ls.append("Z = modulo(module(P%d), module(N%d));" % (hh, hh - 1))
            if hh < H:
                Ls.append("B = std(module(P%d) + module(N%d));" % (hh + 1, hh))
            else:
                Ls.append("B = std(module(N%d));" % hh)
            Ls.append("int h%d = size(reduce(Z, B));" % hh)
            out.append("string(h%d)" % hh)
        for hh in range(1, H):
            Ls.append("int c%d = size(reduce(module(P%d*P%d), std(module(N%d))));" % (hh, hh, hh + 1, hh - 1))
            out.append("string(c%d)" % hh)
        Ls.append("Z = modulo(module(P%d), module(N%d)); B = std(module(N%d)); int ng = size(reduce(Z, B));" % (
            H - 1, H - 2, H - 1))
        out.append("string(ng)")
        Ls.append("print(" + " + \" \" + ".join(out) + ");")
        Ls.append("kill " + ", ".join(["N%d" % hh for hh in range(H + 1)] + ["P%d" % hh for hh in range(1, H + 1)] +
                                      ["h%d" % hh for hh in range(1, H + 1)] + ["c%d" % hh for hh in range(1, H)] +
                                      ["ng"]) + ";")
        lines.extend(Ls)
        L._PC.clear()
        log("  state %d/%d built (%.0fs)" % (si + 1, len(states), time.time() - t0))
    lines.append("quit;")
    tag = os.path.basename(FILE).split(".")[0] + ("_neg" if neg else "") + "_" + mode.replace(":", "")
    scr = os.path.join(HERE, "23_logs", "exactD_%s.sing" % tag)
    open(scr, "w").write("\n".join(lines) + "\n")
    log("Singular script %s (%d lines, %.1f MB); running" % (scr, len(lines), os.path.getsize(scr) / 1e6))
    res = subprocess.run([SING, "-q", scr], capture_output=True, text=True, timeout=20000)
    outl = [l for l in res.stdout.splitlines() if l.startswith("RES")]
    if res.stderr.strip() or len(outl) != len(states):
        log("Singular stderr / unexpected output:", res.stderr[-2000:], res.stdout[-2000:])
    H0, nonexact, d2bad, negok = Counter(), [], [], 0
    for l in outl:
        w = l.split()
        si, v = int(w[1]), int(w[2])
        hs = [int(x) for x in w[3:3 + H]]
        cs = [int(x) for x in w[3 + H:3 + H + H - 1]]
        ng = int(w[-1])
        if v:
            H0[(states[si], v)] += 1
        if any(hs):
            nonexact.append((states[si], hs))
        if any(cs):
            d2bad.append((states[si], cs))
        negok += 1 if ng else 0
    log("states processed by Singular: %d of %d" % (len(outl), len(states)))
    log("d^2 = 0 on the presented complexes: %s (bad %d)" % (not d2bad, len(d2bad)))
    log("exact in every degree h >= 1: %s (non-exact states %d) %s" % (not nonexact, len(nonexact), nonexact[:5]))
    log("H_0 non-zero at: %s; support of ch(L) (cover): %s" % (dict(H0), supp))
    log("negative control (H_%d without Phi_%d) non-zero at %d of %d states" % (H - 1, H, negok, len(outl)))


if __name__ == "__main__":
    main()
