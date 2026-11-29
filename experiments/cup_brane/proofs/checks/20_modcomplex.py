"""
20 -- Task E: the module-level complex  ... -> (+)_{l(k)=j} Delta_k -> (+)_{l(m)=j-1} Delta_m -> ...  (maps = H_0 of
the first-order components of a stored brane), at every class of states s, as a complex of finitely presented
Pol(s)-modules, and (option --whole) the whole stored brane (all orders) at every class of states as a complex of
free Pol(s)-modules.  Singular: exactness at every l >= 1 (all degrees), dimension and graded basis of H_0.

    sage -python 20_modcomplex.py 15_data/brane_A3_w2.json [--specs one,formal] [--whole] [--sample N]

Module complex at s: F_j = (+)_{l(k)=j} e(s) A e_0^k (free), N_j = relations (images of the one-element vertices),
Phi_j : F_j -> F_{j-1} right multiplication by G_km(0 -> 0).  H_j = modulo(Phi_j, N_{j-1}) / (Phi_{j+1} + N_j).
"""
import os
import sys
import json
import time
import random
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("20_lib")
LD = importlib.import_module("15_load")
MM = importlib.import_module("20_modmaps")
log = L.log


class BraneComplex:
    """the whole stored brane as one complex: vertices (k, U), hdeg = |J_k| + |U|"""

    def __init__(self, br, pot, sp):
        self.br = br
        self.env, self.g, self.ideal = br["env"], br["g"], br["ideal"]
        self.K = br["ctx"].KLRW
        self.D = self.K.base()
        self.reds = None
        self.pot = pot
        self.sp = sp
        self.C = {k: L.TwoStack(e) for k, e in self.env.items()}
        self.out = defaultdict(list)
        for (k, m) in self.g:
            self.out[k].append(m)

    def vertices(self):
        return [(k, U) for k in sorted(self.env) for U in self.env[k].vertices()]

    def hdeg(self, V):
        return len(self.ideal[V[0]]) + len(V[1])

    def state(self, V):
        return self.env[V[0]].state(V[1])

    def d(self, V):
        k, U = V
        res = {(k, U2): x for U2, x in self.env[k].d(U).items()}
        for m in self.out[k]:
            for U2, x in self.g[(k, m)].get(U, {}).items():
                res[(m, U2)] = x
        return res

    def shift(self, V):
        k, U = V
        return self.C[k].shift(U)          # internal shift up to the envelope potential (q-part only used)


def module_complex_script(br, s, spec, first, levels):
    """Singular script for the module complex at the state s"""
    env, ctx = br["env"], br["ctx"]
    K, D = ctx.KLRW, ctx.D
    vals, keep = L.specialisation(D, spec)
    F0 = {}
    for k in env:
        F0[k] = list(L.braids(K, s, env[k].state(frozenset())))
    idx0 = {k: {b: i for i, b in enumerate(F0[k])} for k in env}
    # level bases
    lv = defaultdict(list)
    for k in sorted(env):
        lv[levels[k]].append(k)
    off = {}
    rank = {}
    for j, ks in lv.items():
        o = 0
        for k in ks:
            off[k] = o
            o += len(F0[k])
        rank[j] = o
    lines = ["ring R = 0, (%s), dp;" % ",".join(keep), "option(redSB);", "option(noredefine);"]
    maxj = max(lv)
    # relations N_j
    for j in sorted(lv):
        cols = []
        for k in lv[j]:
            for w in env[k].vertices():
                if len(w) != 1:
                    continue
                dw = env[k].d(w).get(frozenset())
                if dw is None:
                    continue
                for b in L.braids(K, s, env[k].state(w)):
                    z = K.monomial(b) * dw
                    col = defaultdict(lambda: 0)
                    for b2, cf in z:
                        col[off[k] + idx0[k][b2]] += cf
                    cols.append(col)
        nr = max(rank[j], 1)
        if cols and rank[j]:
            lines.append("matrix N%d[%d][%d];" % (j, nr, len(cols)))
            for ci, col in enumerate(cols):
                for r, p in col.items():
                    t = L.poly_to_singular(p, D, vals, keep)
                    if t != "0":
                        lines.append("N%d[%d,%d] = %s;" % (j, r + 1, ci + 1, t))
            lines.append("module MN%d = N%d;" % (j, j))
        else:
            lines.append(("module MN%d;" % j) if rank[j] else "")
    # Phi_j : F_j -> F_{j-1}
    for j in sorted(lv):
        if j == min(lv) or not rank.get(j) or not rank.get(j - 1):
            continue
        lines.append("matrix P%d[%d][%d];" % (j, rank[j - 1], rank[j]))
        for k in lv[j]:
            for m in lv[j - 1]:
                if (k, m) not in first:
                    continue
                gx = first[(k, m)]
                for bi, b in enumerate(F0[k]):
                    z = K.monomial(b) * gx
                    col = defaultdict(lambda: 0)
                    for b2, cf in z:
                        col[off[m] + idx0[m][b2]] += cf
                    for r, p in col.items():
                        t = L.poly_to_singular(p, D, vals, keep)
                        if t != "0":
                            lines.append("P%d[%d,%d] = P%d[%d,%d] + %s;" % (j, r + 1, off[k] + bi + 1, j, r + 1, off[k] + bi + 1, t))
        lines.append("module MP%d = P%d;" % (j, j))
    js = sorted(j for j in lv if rank.get(j))
    # complex check: Phi_{j-1} Phi_j in N_{j-2}
    for j in js:
        if rank.get(j - 1) and rank.get(j - 2) and ("P%d" % j) and j - 1 > min(lv):
            lines.append('if (size(reduce(module(P%d*P%d), std(MN%d))) == 0) { print("CPLX %d 1"); } else { print("CPLX %d 0"); }' % (j - 1, j, j - 2, j, j))
    # exactness at j >= min+1
    for j in js:
        if j == min(lv):
            continue
        if not rank.get(j - 1):
            lines.append("module Z%d = freemodule(%d);" % (j, rank[j]))
        else:
            lines.append("module Z%d = modulo(MP%d, MN%d);" % (j, j, j - 1))
        if rank.get(j + 1):
            lines.append("module Bd%d = std(MP%d + MN%d);" % (j, j + 1, j))
        else:
            lines.append("module Bd%d = std(MN%d);" % (j, j))
        lines.append('if (size(reduce(Z%d, Bd%d)) == 0) { print("EXACT %d 1"); } else { print("EXACT %d 0"); }' % (j, j, j, j))
    j0 = min(lv)
    if rank.get(j0):
        lines.append("module H0 = std(%s);" % (("MP%d + MN%d" % (j0 + 1, j0)) if rank.get(j0 + 1) else "MN%d" % j0))
        lines.append("int vd = vdim(H0);")
        lines.append("if (size(H0) == 0 or rank(H0) < %d) { vd = -1; }" % rank[j0])
        lines.append('print("VDIM " + string(vd));')
        lines.append("if (vd >= 0 and vd < 5000) { module kb = kbase(H0); int i; int j;"
                     " for (i = 1; i <= size(kb); i++) { for (j = 1; j <= nrows(kb); j++) {"
                     " if (kb[i][j] != 0) { print(\"KB \" + string(j) + \" \" + string(deg(kb[i][j]))); } } } }")
        # also the dimension of each Delta_k at s (for the Euler characteristic)
        for j in js:
            lines.append('if (1) { module Dl = std(MN%d); int dd = vdim(Dl); if (size(Dl) == 0 or rank(Dl) < %d) { dd = -1; } print("DDIM %d " + string(dd)); kill Dl; kill dd; }' % (j, rank[j], j))
    lines.append("quit;")
    return "\n".join(l for l in lines if l), F0, off


if __name__ == "__main__":
    path = sys.argv[1]
    args = sys.argv[2:]
    specs = ["one", "formal"]
    whole = "--whole" in args
    sample = None
    for i, a in enumerate(args):
        if a == "--specs":
            specs = args[i + 1].split(",")
        if a == "--sample":
            sample = int(args[i + 1])
    tag = os.path.basename(path).replace(".json", "").replace("brane_", "")
    B = MM.BraneModules(path, "formal")
    br = B.br
    pl, pot, bad = B.placement()
    assert not bad
    levels = {k: len(br["ideal"][k]) for k in br["env"]}
    first = {(k, m): G[frozenset()][frozenset()] for (k, m), G in br["g"].items()
             if len(br["ideal"][k] - br["ideal"][m]) == 1}
    C0 = L.TwoStack(br["env"][0])
    reps, nall = L.state_classes(C0)
    sizes = None
    if sample and sample < len(reps):
        reps = random.Random(1).sample(reps, sample)
    log("== %s: module complex, %d states, %d classes tested, levels %s" % (tag, nall, len(reps), dict(sorted(levels.items()))))
    out = dict(case=tag, nstates=nall, nclasses=len(reps), rows=[])
    t0 = time.time()
    tot = defaultdict(int)
    for s in reps:
        row = dict(state=str(s))
        for spec in specs:
            scr, F0, off = module_complex_script(br, s, spec, first, levels)
            res = L.run_singular(scr, timeout=1800)
            cplx = [l for l in res["raw"].splitlines() if l.startswith("CPLX")]
            ddim = [l.split()[1:] for l in res["raw"].splitlines() if l.startswith("DDIM")]
            r = dict(exact=all(res["exact"].values()), failing=[j for j, v in res["exact"].items() if not v],
                     complex_ok=all(l.endswith(" 1") for l in cplx), vdim=res["vdim"],
                     delta_dims={a: int(b) for a, b in ddim})
            if res["vdim"] and res["vdim"] > 0 and spec != "formal":
                # graded H_0: component index -> envelope at level 0 and braid degree
                lv0 = [k for k in sorted(br["env"]) if levels[k] == min(levels.values())]
                degs = defaultdict(int)
                for jj, dg in res["kb"]:
                    for k in lv0:
                        if off[k] <= jj < off[k] + len(F0[k]):
                            b = F0[k][jj - off[k]]
                            q = L.qdeg_of(br["ctx"].KLRW.braid_degree(b))
                            degs[q + 2 * dg] += 1
                r["h0_graded"] = dict(sorted(degs.items()))
            if "singular_error" in res:
                r["error"] = res["singular_error"][:300]
            row[spec] = r
        out["rows"].append(row)
        flag = any(not row[sp]["exact"] or row[sp]["vdim"] or not row[sp]["complex_ok"] for sp in specs)
        if flag:
            log("   %-50s %s" % (row["state"], {sp: {k: v for k, v in row[sp].items() if k != "delta_dims"} for sp in specs}))
    for sp in specs:
        ne = sum(1 for r in out["rows"] if not r[sp]["exact"])
        nh = [(r["state"], r[sp]["vdim"], r[sp].get("h0_graded")) for r in out["rows"] if r[sp]["vdim"]]
        nc = sum(1 for r in out["rows"] if not r[sp]["complex_ok"])
        log("SUMMARY %s module complex [%s]: classes non-exact at some l >= 1: %d; phi^2 != 0 mod relations: %d; "
            "H_0 != 0 at %d classes: %s" % (tag, sp, ne, nc, len(nh), nh))
    log("[%.0fs]" % (time.time() - t0))
    json.dump(out, open(os.path.join(HERE, "20_data", "modcomplex_%s.json" % tag), "w"), indent=1, default=str)
    if whole:
        BC = BraneComplex(br, pot, B.sp)
        log("== %s: whole brane, %d vertices" % (tag, len(BC.vertices())))
        outw = dict(case=tag, rows=[])
        t0 = time.time()
        for s in reps:
            E = L.EComplex(BC, s)
            row = dict(state=str(s), ranks=list(E.ranks().values()))
            for spec in specs:
                res = L.run_singular(L.singular_script(E, spec), timeout=3600)
                row[spec] = dict(exact=all(res["exact"].get(h, True) for h in range(1, E.top + 1)),
                                 failing=[h for h, v in res["exact"].items() if not v],
                                 dsq=all(res.get("dsq", {}).values()), vdim=res["vdim"])
            outw["rows"].append(row)
            if any(not row[sp]["exact"] or row[sp]["vdim"] or not row[sp]["dsq"] for sp in specs):
                log("   %-50s %s" % (row["state"], {sp: row[sp] for sp in specs}))
        for sp in specs:
            ne = sum(1 for r in outw["rows"] if not r[sp]["exact"])
            nd = sum(1 for r in outw["rows"] if not r[sp]["dsq"])
            nh = [(r["state"], r[sp]["vdim"]) for r in outw["rows"] if r[sp]["vdim"]]
            log("SUMMARY %s whole brane [%s]: classes non-exact in degrees > 0: %d (degrees %s); D^2 != 0: %d; H_0 != 0 at %d classes: %s" % (
                tag, sp, ne, sorted(set(h for r in outw["rows"] for h in r[sp]["failing"])), nd, len(nh), nh))
        log("[%.0fs]" % (time.time() - t0))
        json.dump(outw, open(os.path.join(HERE, "20_data", "whole_%s.json" % tag), "w"), indent=1, default=str)
    log("DONE")
