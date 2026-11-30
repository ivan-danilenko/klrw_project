"""
23, round 2 -- rank-level test of P1 (23 section 9.2) on the envelopes of a brane22 cup, by probes (21 section 9.1;
21_probe.py imported unchanged; Probe.run copied below with one change: the top-complex ranks are computed for each
envelope S_k separately, using only the components internal to S_k).

    sage -python 23_envprobe.py BRANE22 A|D N --rows ROWS.json [--p P --seed S] [--workers W] [--max M] [--strict]

--strict (added in round 3, R23b E2): report how many types have a UNIQUE fitting candidate and whether the resulting
assignment types -> components is injective (the success count itself is unchanged: any fitting candidate counts).

ROWS.json: probe rows of an earlier 21_probe.py run on the same brane (one probe state per footprint is re-run; only
probes of the form T(t), i.e. rows with a 'probe' state and no 'block' entry).  For every probe type T and envelope k: the
minimal model of S_k at T, by (h, a); compared with t^{N-|J_k|} eta_{K_T, p_k} (23_hyp.py), with linearity (a - h = s_T).
"""
import os
import sys
import json
import gzip
import time
import importlib
import importlib.util
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PRB = importlib.import_module("21_probe")
FX = importlib.import_module("23_fixed")
spec = importlib.util.spec_from_file_location("hyp", os.path.join(HERE, "23_hyp.py"))
HY = importlib.util.module_from_spec(spec)
spec.loader.exec_module(HY)
from sage.all import matrix  # noqa: E402

_G = {}


def run_env(self, t, kof):
    """copy of 21_probe.Probe.run; returns {(k, h, a): (n0, mult)} for the envelopes S_k separately"""
    P, F = self.P, self.F
    self._basis = {}
    self._words = {}
    one = P.one()
    data = {}
    for v in self.verts:
        s = self.st[v]
        lo, hi = self.mbd(t, s), -self.mbd(s, t)
        for m in range(lo, hi + 1):
            if (m - lo) % 2:
                continue
            Y = self.basis(s, t, -m)
            if not Y:
                continue
            pmod = self.P.p
            piv = {}
            keep = []
            ny = len(Y)
            for x in self.basis_iter(t, s, m):
                f = P.act(t, x, one)
                if not f:
                    continue
                row = [0] * ny
                nz = False
                for j, y in enumerate(Y):
                    g = P.act(s, y, f)
                    if g:
                        row[j] = self.const(g)
                        nz = True
                if not nz:
                    continue
                for c, prow in piv.items():
                    if row[c]:
                        lam = row[c]
                        row = [(a - lam * b) % pmod for a, b in zip(row, prow)]
                lead = next((j for j in range(ny) if row[j]), None)
                if lead is None:
                    continue
                inv = pow(row[lead], pmod - 2, pmod)
                row = [(a * inv) % pmod for a in row]
                for c in list(piv):
                    if piv[c][lead]:
                        lam = piv[c][lead]
                        piv[c] = [(a - lam * b) % pmod for a, b in zip(piv[c], row)]
                piv[lead] = row
                keep.append(f)
                if len(piv) == ny:
                    break
            r = len(piv)
            if r:
                cols = sorted(piv)
                data[(v, m)] = (keep, [Y[j] for j in cols], r)
    blocks = defaultdict(lambda: defaultdict(list))
    for (v, m), (_, _, r) in data.items():
        blocks[(kof[v], self.dq[v] + m)][self.h[v]].append((v, m))
    res = {}
    for (k, a), byh in blocks.items():
        rk = {}
        for hh in byh:
            if hh - 1 not in byh:
                continue
            src, tgt = byh[hh], byh[hh - 1]
            tset = {w: mw for (w, mw) in tgt}
            cidx, c0 = {}, 0
            for (w, mw) in tgt:
                cidx[w] = c0
                c0 += data[(w, mw)][2]
            rows = []
            for (v, mv) in src:
                for f in data[(v, mv)][0]:
                    row = [F(0)] * c0
                    for (w, x) in self.out[v]:
                        if w not in tset:          # w in S_k at degree h-1 (tset is built from the block of S_k)
                            continue
                        g = P.act(self.st[v], self.dcomp(v, w, x), f)
                        if not g:
                            continue
                        for j, y in enumerate(data[(w, tset[w])][1]):
                            z = P.act(self.st[w], y, g)
                            if z:
                                row[cidx[w] + j] += self.const(z)
                    rows.append(row)
            rk[hh] = matrix(F, rows).rank() if rows and c0 else 0
        for hh, lst in byh.items():
            n0 = sum(data[q][2] for q in lst)
            mult = n0 - rk.get(hh, 0) - rk.get(hh + 1, 0)
            assert mult >= 0
            res[(k, hh, a)] = (n0, mult)
    return res


def _work(t):
    pb, kof = _G["pb"], _G["kof"]
    return t, run_env(pb, t, kof)


def main():
    a = sys.argv[1:]
    path, kind, n = a[0], a[1], int(a[2])
    rowsp = a[a.index("--rows") + 1]
    nw = int(a[a.index("--workers") + 1]) if "--workers" in a else 1
    mx = int(a[a.index("--max") + 1]) if "--max" in a else None
    t0 = time.time()
    pb, label = PRB.main_brane22(path, a)
    raw = json.load((gzip.open if path.endswith(".gz") else open)(path, "rt"))
    ct = raw["cartan"]
    ct = [ct[0], int(ct[1])]
    elements = {x: int(c) for x, c in raw["elements"]}
    wt = {int(k): FX.wlabel(FX.weight_of_ideal(ct, int(raw["kL"]), [elements[q] for q in J]), ct) for k, J in raw["ideals"].items()}
    lev = {int(k): len(J) for k, J in raw["ideals"].items()}
    kof = {v: int(raw["projectives"][v]["k"]) for v in pb.verts}
    comps, N = HY.gr_A(n) if kind == "A" else HY.gr_D(n)
    bykey = defaultdict(list)
    for ci, c in enumerate(comps):
        bykey[(tuple(sorted(c["per"])), c["codim"], tuple(c["ip"]))].append(ci)
    rows = json.load(open(rowsp))["rows"]
    reps = {}
    for r in rows:
        if r.get("block") or not r["surviving"] or r["footprint"] in reps:
            continue
        reps[r["footprint"]] = r
    pl = list(reps.values())
    if mx:
        pl = pl[:mx]
    PRB.log("23_envprobe %s: %d probe types to run (one probe per footprint, probes T(t) only); setup %.0fs" % (
        label, len(pl), time.time() - t0))
    _G["pb"], _G["kof"] = pb, kof
    states = [PRB.parse(r["probe"]) if hasattr(PRB, "parse") else tuple(int(x) if x.isdigit() else x for x in r["probe"].split())
              for r in pl]
    if nw > 1:
        import multiprocessing as mp
        pool = mp.get_context("fork").Pool(nw, maxtasksperchild=25)
        it = pool.imap(_work, states)
    else:
        it = map(_work, states)
    good = bad = nonlin = amb = 0
    tot = 0
    assign = {}
    for idx, (t, res) in enumerate(it):
        r = pl[idx]
        surv = [tuple(x) for x in r["surviving"]]
        sT = surv[0][1] - surv[0][0]
        cup = Counter()
        for (h, ap, m) in surv:
            cup[h] += m
        h0 = min(cup)
        co = [0] * ((max(cup) - h0) // 2 + 1)
        for h, m in cup.items():
            co[(h - h0) // 2] += m
        ks = set(k for (k, h, ap), (n0, m) in res.items() if n0)
        key = (tuple(sorted(wt[k] for k in ks)), h0, tuple(co))
        cand = bykey.get(key, [])
        got = defaultdict(Counter)
        lin = True
        for (k, h, ap), (n0, m) in res.items():
            if m:
                if ap - h != sT:
                    lin = False
                got[k][h - lev[k]] += m
                tot += m
        if not lin:
            nonlin += 1

        def ok(ci):
            for k in wt:
                pred = Counter()
                if wt[k] in comps[ci]["per"]:
                    Jp, eta = comps[ci]["per"][wt[k]]
                    pred = HY.lmul(HY.mono(N - Jp), eta)
                if Counter({e: v for e, v in got[k].items() if v}) != Counter(pred):
                    return False
            return True
        fit = [ci for ci in cand if ok(ci)]
        if len(fit) == 1:                  # round 3 (R23b E2): strict matching -- unique fit, injective assignment
            assign[r["footprint"]] = fit[0]
        if len(cand) > 1:
            amb += 1
        if fit:
            good += 1
        else:
            bad += 1
            PRB.log("   P1 FAILS for probe %s (model candidates %s): computed %s" % (
                r["probe"], [comps[ci]["desc"] for ci in cand], {wt[k]: HY.fmt(g) for k, g in got.items()}))
        if idx % 50 == 49 or idx == len(pl) - 1:
            PRB.log("  %d/%d probe types: P1 holds %d, fails %d, non-linear inside an envelope %d [%.0fs]" % (
                idx + 1, len(pl), good, bad, nonlin, time.time() - t0))
    PRB.log("RESULT %s: %d probe types; P1 (all envelopes, rank level) holds for %d, fails for %d; envelopes non-linear "
            "for %d types; ambiguous model keys resolved by the envelope data %d; envelope minimal summands of these types %d"
            % (label, len(pl), good, bad, nonlin, amb, tot))
    if "--strict" in a:
        PRB.log("STRICT %s: %d of %d probe types have exactly one fitting model candidate; the assignment of these types to "
                "components is injective: %s" % (label, len(assign), len(pl), len(set(assign.values())) == len(assign)))
    PRB.log("total %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
