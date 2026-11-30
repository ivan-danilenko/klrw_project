"""R24b: verbatim copy of 24_selfdual.py (author's script), ONLY the output paths moved from 24_logs/ to R24b_logs/
(rerun24_*), so that the rerun does not overwrite the author's files.  2 path occurrences replaced."""
"""
24 (round 2, section 8.4) -- is the minimal resolution of the cup SELF-DUAL?  Test of the prediction
    RHom_A(L, A) = L^dual [-2N]      (sl_4 w2: N = 4, so the dual complex should be exact except at its end),
which together with positivity would give linearity at every type (24 Prop. 24.21).

    sage -python 24_selfdual.py [--neg]

Input: the explicit minimal resolution of 23 section 16.1, `23_data/closed_A3_w2.json` (format of 21_data/minres_A3_w2.json:
summands A g_a, components a -> b = right multiplication by x_ab in g_a A g_b, Laurent coefficients).
Dual complex: Hom_A(A g_a, A) = g_a A, the dual of R_{x_ab} is left multiplication by x_ab : g_b A -> g_a A.  Turned into
left modules by the diagram-flip anti-involution * (reflection in a horizontal line; braid word reversed, dots carried
along; it is an anti-automorphism of the presentation over the Laurent ring: x_1 psi - psi x_2 = r  <->  psi x_1 - x_2 psi
= r, psi^2 relations and the braid defects are palindromic):
    Q_{8-h} = sum_{h(a) = h} A *(g_a),     component b' -> a' (h(b) = h(a) - 1) = right multiplication by *(x_ab).
Checks (exact, over Q at parameters 1, Singular as in 23_exactfile.py / R21b_exact.py, at EVERY state of the block, ALL
degrees): **(i)** * is an anti-involution on the data (** = id on every component; *(xy) = *(y)*(x) on all composable pairs
of components); **(ii)** d^2 = 0 for the dual complex; **(iii)** H_h(Q) = 0 for h >= 1; **(iv)** H_0(Q) and where it lives.
Prediction recorded in 24 section 8.4 BEFORE the run: (iii) holds and H_0(Q) is one-dimensional exactly at the states where
the cup lives (the 6 states W2 w W2, w a linear extension; = 23_exactfile's H_0 for the original complex).
Negative control (always): H_7 of Q without its last map is non-zero.  --neg: one component of Q doubled (d^2 must fail).
Copy of 23_exactfile.py's Singular part with the output paths moved to 24_logs/ (no other change of method).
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
ZD = tuple([0] * len(M.DN))
ZP = tuple([0] * len(M.PN))


def ident(s):
    return K.KLRWBraid._element_constructor_(s, ())


_SC = {}


def seq(st):
    return " ".join(str(v) for v in st).replace("V", "")


def to_laurent(z):
    """klrw element -> Laurent object {(braid, dot exps): {param exps: coeff}} (same conversion as R21b_minres.bprod)"""
    out = defaultdict(lambda: defaultdict(lambda: QQ(0)))
    for b, poly in z:
        for exp, c in poly.dict().items():
            out[(b, tuple(exp[i] for i in M.DIDX))][tuple(exp[i] for i in M.PIDX)] += QQ(c)
    return M.clean(out)


def star_key(b, de):
    """*(dots . b): the basis braid b = psi_{w_1}...psi_{w_k} read from its LEFT state s (checked: K.term(b, 1) =
    A.word(s, w)); its flip is psi_{w_k}...psi_{w_1} read from the right state t, followed by the dots, now at s."""
    key = (b, de)
    if key not in _SC:
        s, t = b.left_state(), b.right_state()
        w = tuple(b.word())
        rb = A.word(seq(t), tuple(reversed(w))) if w else A.e(seq(t))
        z = rb * K.term(ident(s), M.dmono(de))
        _SC[key] = to_laurent(z)
    return _SC[key]


def star(x):
    out = defaultdict(lambda: defaultdict(lambda: QQ(0)))
    for (b, de), P in x.items():
        y = star_key(b, de)
        for k, Q in y.items():
            for pe, c in Q.items():
                for p, cp in P.items():
                    out[k][tuple(a + bb for a, bb in zip(pe, p))] += c * cp
    return M.clean(out)


def to_terms(x):
    """Laurent object -> JSON terms (right_state, word, dots, coeff, laurent) as in closed_A3_w2.json"""
    out = []
    for (b, de), P in x.items():
        for p, c in P.items():
            out.append({"right_state": " ".join(str(v) for v in b.right_state()), "word": list(b.word()),
                        "dots": {n: e for n, e in zip(M.DN, de) if e}, "coeff": str(c),
                        "laurent": {n: e for n, e in zip(M.PN, p) if e}})
    return out


def poly_str(terms):
    out = []
    for de, c in sorted(terms.items()):
        if not c:
            continue
        mon = "*".join("%s^%d" % (SVAR[n], e) for n, e in zip(M.DN, de) if e)
        cs = str(QQ(c))
        out.append("(%s)" % cs + ("*" + mon if mon else ""))
    return "+".join(out) if out else "0"


def build_dual():
    d = json.load(open(os.path.join(HERE, "23_data", "closed_A3_w2.json")))
    S = {s["id"]: s for s in d["summands"]}
    H = max(s["h"] for s in S.values())
    g = {a: M.parse(S[a]["idempotent"]) for a in S}
    dd = defaultdict(dict)
    for c in d["differential"]:
        dd[c["src"]][c["tgt"]] = M.parse(c["element"])
    # (i) anti-involution on the data
    bad_inv = 0
    for a in dd:
        for b, x in dd[a].items():
            if M.add(star(star(x)), x, -1):
                bad_inv += 1
    for a in g:
        if M.add(star(star(g[a])), g[a], -1):
            bad_inv += 1
    log("(i) ** = id on all %d components and %d idempotents: %s (bad %d)" % (
        sum(len(v) for v in dd.values()), len(g), bad_inv == 0, bad_inv))
    bad_anti, npairs = 0, 0
    for a in dd:
        for b, x in dd[a].items():
            for c, y in dd.get(b, {}).items():
                npairs += 1
                if M.add(star(M.mul(x, y)), M.mul(star(y), star(x)), -1):
                    bad_anti += 1
    log("(i) *(xy) = *(y)*(x) on all %d composable pairs of components: %s (bad %d)" % (npairs, bad_anti == 0, bad_anti))
    # idempotents: *(g) is again idempotent at the same state
    for a in g:
        sg = star(g[a])
        assert not M.add(M.mul(sg, sg), sg, -1), "star(g) not idempotent"
    # dual complex
    summ = []
    for a in sorted(S):
        summ.append({"id": a, "h": H - S[a]["h"], "state": S[a]["state"], "type": S[a].get("type"),
                     "component": S[a].get("component"), "idempotent": to_terms(star(g[a]))})
    diff = []
    for a in dd:
        for b, x in dd[a].items():
            diff.append({"src": b, "tgt": a, "element": to_terms(star(x))})
    out = {"source": "24_selfdual.py: *-dual of 23_data/closed_A3_w2.json", "summands": summ, "differential": diff}
    fn = os.path.join(HERE, "R24b_logs", "rerun24_selfdual_dual_A3_w2.json")
    json.dump(out, open(fn, "w"), indent=0)
    log("dual complex written to %s" % fn)
    return out


def check(d, neg=False):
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
    states = sorted(set(itertools.permutations(["W2", "W2", "1", "2", "2", "3"])))
    log("%d states; dual summands by h %s" % (len(states), {k: len(v) for k, v in sorted(byh.items())}))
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
            cols = []
            for (a, w) in rows[hh]:
                psi = {(w, ZD): {ZP: QQ(1)}}
                z = M.add(psi, M.mul(psi, g[a]), -1)
                cols.append(coords({a: z}, hh))
            mats[("N", hh)] = cols
            if hh >= 1:
                cols = []
                for (a, w) in rows[hh]:
                    psi = {(w, ZD): {ZP: QQ(1)}}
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
        L.append("Z = modulo(module(P%d), module(N%d)); B = std(module(N%d)); int ng = size(reduce(Z, B));" % (
            H - 1, H - 2, H - 1))
        out.append("string(ng)")
        L.append("print(" + " + \" \" + ".join(out) + ");")
        L.append("kill " + ", ".join(["N%d" % hh for hh in range(H + 1)] + ["P%d" % hh for hh in range(1, H + 1)] +
                                     ["h%d" % hh for hh in range(1, H + 1)] + ["c%d" % hh for hh in range(1, H)] + ["ng"]) + ";")
        lines.extend(L)
        if si % 30 == 0:
            log("  state %d/%d built (%.0fs)" % (si, len(states), time.time() - t0))
    lines.append("quit;")
    scr = os.path.join(HERE, "R24b_logs", "rerun24_selfdual_A3_w2%s.sing" % ("_neg" if neg else ""))
    open(scr, "w").write("\n".join(lines) + "\n")
    log("Singular script written (%d lines, %.1f MB); running" % (len(lines), os.path.getsize(scr) / 1e6))
    res = subprocess.run([SING, "-q", scr], capture_output=True, text=True, timeout=3000)
    outl = [l for l in res.stdout.splitlines() if l.startswith("RES")]
    if res.stderr.strip() or len(outl) != len(states):
        log("Singular stderr / unexpected output:", res.stderr[-2000:], res.stdout[-2000:])
    H0 = Counter()
    nonexact, d2bad, negok = [], [], 0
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
    log("(ii) d^2 = 0 for the dual complex at every state: %s (bad %d)" % (not d2bad, len(d2bad)))
    log("(iii) dual complex exact in every homological degree h >= 1 at every state: %s (non-exact states %d) %s" % (
        not nonexact, len(nonexact), nonexact[:8]))
    log("(iv) H_0 of the dual complex non-zero at: %s (all other states: H_0 = 0)" % dict(H0))
    log("negative control (H_%d without Phi_%d) non-zero at %d of %d states" % (H - 1, H, negok, len(outl)))


if __name__ == "__main__":
    d = build_dual()
    check(d, neg="--neg" in sys.argv)
