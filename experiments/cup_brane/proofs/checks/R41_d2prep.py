"""
R41 -- the distinct non-zero d^2 coefficient vectors of the complex 39_data/kosz_CASE.json.gz at the blocks of a sample
(own code): for every source summand x of level >= 2 whose type T0 is the first type of a sampled block and every
target z two levels down with (T0, type(z)) sampled, v(T1) = sum_{y of type T1} c_xy c_yz.  Written to a small file
read by R41_check.py (so that the check processes need not hold the whole complex).

    python3 R41_d2prep.py CASE SAMPLEFILE OUTFILE
"""
import os
import sys
import json
import gzip
from fractions import Fraction
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R41_eng as E  # noqa: E402


def main():
    case, sp, outp = sys.argv[1:4]
    samp = E.jload(sp)
    want = set(tuple(b) for b in samp["blocks"])
    T0s = set(T for T, V in want)
    kp = os.path.join(HERE, "39_data", "kosz_%s.json.gz" % case)
    E.log("complex %s SHA-256 %s; sample %s (%d blocks)" % (kp, E.sha(kp), sp, len(want)))
    kz = E.jload(kp)
    typ = [s[0] for s in kz["summands"]]
    lev = [s[1] for s in kz["summands"]]
    outc = defaultdict(list)
    ncomp = 0
    for (s, t, c, Ts, Tt) in kz["components"]:
        assert typ[s] == Ts and typ[t] == Tt and lev[t] == lev[s] - 1
        outc[s].append((t, Fraction(c)))
        ncomp += 1
    del kz
    E.log("components %d, summands %d" % (ncomp, len(typ)))
    d2 = defaultdict(set)
    ncomp2 = 0
    for x in range(len(typ)):
        if typ[x] in T0s and lev[x] >= 2:
            acc = defaultdict(lambda: defaultdict(Fraction))
            for (y, c1) in outc[x]:
                for (z, c2) in outc[y]:
                    acc[z][typ[y]] += c1 * c2
            for z, v in acc.items():
                if (typ[x], typ[z]) in want:
                    ncomp2 += 1
                    v = tuple(sorted((U, str(c)) for U, c in v.items() if c != 0))
                    if v:
                        d2["%d,%d" % (typ[x], typ[z])].add(v)
    out = {k: sorted(v) for k, v in d2.items()}
    E.log("(source, target) components at the sampled blocks: %d; distinct non-zero vectors: %d at %d blocks" % (
        ncomp2, sum(len(v) for v in out.values()), len(out)))
    with gzip.open(outp, "wt") as f:
        json.dump(dict(case=case, sample=sp, components=ncomp2, d2=out), f)
    E.log("wrote %s" % outp)


if __name__ == "__main__":
    main()
