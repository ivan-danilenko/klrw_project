"""
R16 -- my text implementation of Rule D (R16_ruled.py) on a list of words, with options and negative controls.

    sage -python R16_batch_ruled.py LISTNAME [emode=Q] [a2mode=keep] [a1kids=0] [neg=1]
LISTNAME: testset | new | FILE (lines "TYPE RANK RED WORD")
"""
import os, sys, time, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RD = importlib.import_module("R16_ruled")
log = RD.log

TESTSET = """A 3 2 2132
A 4 3 3243
A 4 3 3423
A 5 4 4534
A 4 3 32143
D 4 1 12432
D 4 3 32142
A 4 3 34213
A 5 4 45324
A 4 3 321432
A 4 3 342312
D 4 1 124321
D 4 3 321423
D 5 1 123543
A 5 4 432543
A 5 4 453214
D 5 1 1235432
A 5 4 4325143
D 5 1 12354321
A 5 4 43251432
A 5 3 34523412
A 5 3 34523124
D 5 4 43215342
D 5 4 43215324
A 6 5 5432651432"""


def words(name):
    if name == "testset":
        txt = TESTSET
    else:
        txt = open(name).read()
    out = []
    for line in txt.strip().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        t, r, red, w = line.split()[:4]
        out.append(([t, int(r)], int(red), [int(ch) for ch in w]))
    return out


if __name__ == "__main__":
    o = RD.parse_opts(sys.argv[2:])
    ws = words(sys.argv[1])
    summ = []
    for ct, red, word in ws:
        wd = "".join(map(str, word))
        t0 = time.time()
        try:
            W = RD.MyRuleD(ct, red, word, emode=o.get("emode", "Q"), a2mode=o.get("a2mode", "keep"),
                           a1kids=o.get("a1kids", "0") == "1", degfilter=o.get("deg", "0") == "1",
                           a2only=o.get("a2only", "0") == "1")
        except AssertionError as ex:
            log("%-11s %s red %d: not covered (%s)" % (wd, ct, red, str(ex)[:60]))
            continue
        bad = W.check()
        nA1 = nA2 = 0
        for I in W.O.CL():
            for (_, _, _, tag) in W.terms(I):
                nA1 += "A1" in tag
                nA2 += "A2" in tag
        line = "%-11s %s%d red %d: a=%d z=%d z'=%d  fails at %d of %d  (A1 terms %d, A2 terms %d) [%.1fs]" % (
            wd, ct[0], ct[1], red, W.a, W.z, W.zp, len(bad), len(W.O.CL()), nA1, nA2, time.time() - t0)
        if W.degfilter:
            line += " [deg filter dropped %d: %s]" % (len(W.dropped), ",".join(sorted(set(t[3] for _, t in W.dropped))))
        if o.get("neg") == "1":
            negs = []
            for tag in ("D1", "D2", "D3", "D4", "A1", "A2"):
                if (tag == "A1" and not nA1) or (tag == "A2" and not nA2):
                    continue
                Wn = RD.MyRuleD(ct, red, word, emode=o.get("emode", "Q"), a2mode=o.get("a2mode", "keep"),
                                a1kids=o.get("a1kids", "0") == "1", neg=tag, O=W.O,
                                degfilter=o.get("deg", "0") == "1", a2only=o.get("a2only", "0") == "1")
                Wn.Rd = W.Rd
                negs.append("%s:%d" % (tag, len(Wn.check())))
            line += "  negctrl " + " ".join(negs)
        log(line)
        summ.append((wd, len(bad)))
    log("SUMMARY %s opts %s: %d words, exact %d" % (sys.argv[1], o, len(summ), sum(1 for _, b in summ if b == 0)))
