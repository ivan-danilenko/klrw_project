"""
23 -- targeted probes (method of 21 section 9.1, 21_probe.py imported unchanged) on a brane22 file, to test the
predictions of the model of 23_minres_combinatorics.md: which types exist beyond those found by 21's probe sets.

    sage -python 23_probe.py BRANE22 --old CERT.json [--families left,right,mirror] [--p P --seed S] [--workers W]
                             [--json OUT] [--max N]

Probe families (commutation classes, minus the classes already probed in CERT.json):
  left    states W_L w_1 W_R w_2 (no black strand left of the left red strand);
  right   states w_1 W_L w_2 W_R (no black strand right of the right red strand);
  mirror  the images sigma(t) of the probes t of CERT.json, sigma = reverse the word and apply the diagram automorphism
          that exchanges the two red strands (type A: c -> n+1-c, W_k -> W_{n+1-k}; type D omega_1: identity).
Each probe gives one type T(t) with its Ext polynomial and its envelope set (spans).  Output rows in the format of 21.
[After R23 (R8):] 21_probe.py was being edited by another agent during the 16:44 run; the exact version used is not
recoverable.  At the R23 revision (2026-11-29) its sha256 begins 60c0d0414445b118; rerunning with that version reproduces
the stored rows only if the probe code path (Probe.run, canon_class) was unchanged, which was not checked.
[After R23c (R7):] the 60c0d04... version is stored nowhere (R23c checked the hashes: working tree = commit 39be485 =
b591b800...; 49428d7 = 8c9b97ef...), so it cannot be rerun; a rerun against the committed version is still open (R23b E3).
"""
import os
import sys
import json
import gzip
import time
import importlib
import itertools

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PRB = importlib.import_module("21_probe")


def parse(s):
    return tuple(int(x) if x.isdigit() else x for x in s.split())


def sigma_factory(ct, kL, kR):
    t, n = ct
    if t == "A":
        def col(c):
            return n + 1 - c
    else:
        def col(c):
            return c

    def red(r):
        k = int(r[1:])
        if t == "A":
            return "W%d" % (n + 1 - k)
        return r

    def sig(s):
        return tuple(red(a) if isinstance(a, str) else col(a) for a in reversed(s))
    return sig


def main():
    a = sys.argv[1:]
    path = a[0]
    old = a[a.index("--old") + 1]
    fams = a[a.index("--families") + 1].split(",") if "--families" in a else ["left", "right", "mirror"]
    nw = int(a[a.index("--workers") + 1]) if "--workers" in a else 1
    out = a[a.index("--json") + 1] if "--json" in a else None
    mx = int(a[a.index("--max") + 1]) if "--max" in a else None
    t0 = time.time()
    pb, label = PRB.main_brane22(path, a)
    pb.want_span = True
    raw = json.load((gzip.open if path.endswith(".gz") else open)(path, "rt"))
    ct = raw["cartan"]
    import ast
    ct = ast.literal_eval(ct) if isinstance(ct, str) else ct
    ct = [ct[0], int(ct[1])]
    kL, kR = int(raw["kL"]), int(raw["kR"])
    sig = sigma_factory(ct, kL, kR)
    adj = pb.P.adj
    canon = lambda s: PRB.canon_class(s, adj)
    oldrows = json.load(open(old))["rows"]
    done = set(canon(parse(r["probe"])) for r in oldrows)
    s0 = pb.st[pb.verts[0]]
    blacks = sorted(x for x in s0 if not isinstance(x, str))
    WL, WR = "W%d" % kL, "W%d" % kR
    probes = {}
    if "left" in fams or "right" in fams:
        for w in set(itertools.permutations(blacks)):
            for k in range(len(w) + 1):
                if "left" in fams:
                    c = canon((WL,) + w[:k] + (WR,) + w[k:])
                    if c not in done:
                        probes.setdefault(c, c)
                if "right" in fams:
                    c = canon(w[:k] + (WL,) + w[k:] + (WR,))
                    if c not in done:
                        probes.setdefault(c, c)
    if "mirror" in fams:
        for r in oldrows:
            c = canon(sig(parse(r["probe"])))
            if c not in done:
                probes.setdefault(c, c)
    if "--states" in a:
        # explicit states (';'-separated), and with --mirror-states their mirror images instead
        for st in a[a.index("--states") + 1].split(";"):
            s = parse(st.strip())
            if "--mirror-states" in a:
                s = sig(s)
            c = canon(s)
            if c not in done:
                probes.setdefault(c, c)
    pl = sorted(probes.values(), key=lambda z: tuple(map(str, z)))
    if mx:
        pl = pl[:mx]
    PRB.log("23_probe: families %s; %d already probed classes; %d new probes (setup %.0fs)" % (
        fams, len(done), len(pl), time.time() - t0))
    PRB.analyse(pb, pl, label + "_23", out, workers=nw)
    PRB.log("total %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
