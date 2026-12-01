#!/usr/bin/env python3
"""
29 (after R29, Part A) -- summary and checks of the D_6 omega_6 terms from the output of 29_thresh.py: the final file
(29_data/terms_D6_w6.json.gz) if it exists, else the per-level checkpoint (….partial.gz).  Reads stored data only.

Checks (levels h <= hc computed, N = 15, 2N = 30):
  * no negative Ext coefficient at any computed level;
  * one parity of h per type;
  * cover column (type 32805) = coefficients of P(OGr(6,12))(t^2) = prod_{i=1}^{5} (1 + t^{2i}) at every computed level;
  * if hc >= N + 1: E_{N-1} = E_{N+1} type by type (the palindromic symmetry tested at the first pair of levels it relates);
  * if hc >= N: the totals by h for h = 0..2N completed by the palindromic symmetry E_{U,h} = E_{U,2N-h}
    (30 Cor. 30.10(d); 26 Prop. 26.13(b)), the total number of summands, the types that occur, first levels.

    python3 29_termsum.py [PATH]          (log: 29_logs/termsum_D6_w6.log)
"""
import gzip
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))


def poly_prod(n):
    """coefficients of prod_{i=1}^{n} (1 + x^i)"""
    p = [1]
    for i in range(1, n + 1):
        q = [0] * (len(p) + i)
        for d, c in enumerate(p):
            q[d] += c
            q[d + i] += c
        p = q
    return p


def main():
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    if args:
        path = args[0]
    else:
        final = os.path.join(HERE, "29_data", "terms_D6_w6.json.gz")
        path = final if os.path.exists(final) else final + ".partial.gz"
    d = json.load(gzip.open(path, "rt"))
    N = d["N"]
    c = d["cover_type"]
    ext = d["ext"]
    nT = len(ext)
    hc = len(ext[0]) - 1
    assert all(len(e) == hc + 1 for e in ext)
    print("file %s: case %s, N = %d, cover type %d, %d types, levels 0..%d computed" % (
        os.path.basename(path), d["case"], N, c, nT, hc))
    tot = [sum(e[h] for e in ext) for h in range(hc + 1)]
    print("terms by h (computed, h = 0..%d): %s" % (hc, tot))
    neg = sum(1 for e in ext for x in e if x < 0)
    print("negative Ext coefficients: %d" % neg)
    par = sum(1 for e in ext if len(set(h % 2 for h in range(hc + 1) if e[h])) > 1)
    print("types with both parities of h: %d  -> one parity per type: %s" % (par, par == 0))
    P = poly_prod(5)                       # P(OGr(6,12)) in x = t^2
    assert d["case"] == "D6_w6" and N == 15 and len(P) == 16
    pexp = [P[h // 2] if h % 2 == 0 and h // 2 < len(P) else 0 for h in range(2 * N + 1)]
    cov = [ext[c][h] for h in range(hc + 1)]
    print("cover column (h = 0..%d): %s;  P(OGr(6,12))(t^2): %s  -> %s" % (
        hc, cov, pexp[:hc + 1], "EQUAL" if cov == pexp[:hc + 1] else "DIFFERENT"))
    if hc >= N + 1:
        bad = [U for U in range(nT) if ext[U][N - 1] != ext[U][N + 1]]
        print("E_%d = E_%d type by type: %s (%d types differ)" % (N - 1, N + 1, not bad, len(bad)))
    else:
        print("E_%d = E_%d type by type: NOT TESTED (level %d not computed)" % (N - 1, N + 1, N + 1))
    if hc >= N:
        full = [tot[h] if h <= N else tot[2 * N - h] for h in range(2 * N + 1)]
        print("terms by h, h = 0..%d, completed by E_h = E_{2N-h} (30 Cor. 30.10(d)) above h = %d: %s" % (2 * N, N, full))
        print("total number of summands: %d" % sum(full))
        print("summands at h = 0 and h = 2N: %d, %d" % (full[0], full[2 * N]))
        print("cover column completed: %s (= P(OGr(6,12))(t^2): %s)" % (
            [ext[c][h] if h <= N else ext[c][2 * N - h] for h in range(2 * N + 1)],
            [ext[c][h] if h <= N else ext[c][2 * N - h] for h in range(2 * N + 1)] == pexp))
        occ = [U for U in range(nT) if any(ext[U][h] for h in range(N + 1))]
        print("types that occur (E_U != 0 at some h, i.e. at some h <= N by the symmetry): %d of %d; never: %d" % (
            len(occ), nT, nT - len(occ)))
        n0 = 32788
        print("  of the 160 new types (index >= %d): %d occur; of the 18 Laurent (index >= 32930): %d occur" % (
            n0, sum(1 for U in occ if U >= n0), sum(1 for U in occ if U >= 32930)))
        first = Counter(next(h for h in range(N + 1) if ext[U][h]) for U in occ)
        print("first level with E_U != 0, by number of types: %s" % dict(sorted(first.items())))
        mid = tot[N]
        print("middle level h = N = %d: %d terms (%d types)" % (N, mid, sum(1 for e in ext if e[N])))
        polys = Counter(tuple(ext[U][h] if h <= N else ext[U][2 * N - h] for h in range(2 * N + 1)) for U in occ)
        print("distinct Ext polynomials among the occurring types: %d" % len(polys))
    else:
        print("palindromic completion NOT possible: levels up to N = %d needed, %d computed" % (N, hc))
    if "--schubert" in sys.argv:
        # P26.4(v) / 24 Prop. 24.6: the 2|W/W_P| - 1 Schubert types have Ext = t^{codim X_mu} IP(X_mu)(t^2); the test of
        # 26_schubert.py (imported read-only: ip_polys), applied to the completed polynomials (h <= 2N) if hc >= N, else to
        # the computed levels h <= hc.  Multiplicity >= 2 required, >= 1 for the top cell (as in 26).
        sys.path.insert(0, HERE)
        import importlib
        SB = importlib.import_module("26_schubert")
        WH = importlib.import_module("26_whole")
        ips = SB.ip_polys(WH.Case(d["case"]))
        H = 2 * N if hc >= N else hc
        comp = [tuple(e[h] if h <= hc else e[2 * N - h] for h in range(H + 1)) for e in ext]
        mult = Counter(comp)
        ok, fails = 0, []
        for mu, (l, Pl) in ips.items():
            poly = [0] * (H + 1)
            for i, x in enumerate(Pl):
                if N - l + 2 * i <= H:
                    poly[N - l + 2 * i] += x
            need = 1 if l == N else 2
            if mult.get(tuple(poly), 0) >= need:
                ok += 1
            else:
                fails.append((l, Pl, mult.get(tuple(poly), 0)))
        print("Schubert test (24 Prop. 24.6; P26.4(v)) on levels h <= %d: t^codim IP(X_mu)(t^2) occurs with multiplicity >= 2 "
              "(top cell >= 1) for %d of %d Schubert varieties%s" % (H, ok, len(ips), ("; FAILS %s" % fails[:4]) if fails else ""))
    if "level_stats" in d:
        print("level stats: %s" % d["level_stats"])


if __name__ == "__main__":
    main()
