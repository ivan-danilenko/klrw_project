"""
R23g -- referee's comparison (allowed to the referee, not to the author) of 23's partial geometric data with front 26's
brane-free type lists: is the multiset of (codim K, IP(K)) over 23's components with IP a sub-multiset of 26's multiset
of Ext polynomials t^z P(t^2) (z = codim, P = IP)?  And the distribution by dim K (= N - z).

    python3 R23g_vs26.py
"""
import json
import gzip
import os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))


def ext26(path):
    d = json.load(open(path))
    c = Counter()
    N = d.get("N") or (len(d["terms_by_h"]) - 1) // 2
    for T in d["types"]:
        e = list(T["ext"])
        if len(e) < 2 * N + 1:            # stored up to h = hmax only: complete by palindromicity about N (26, Prop. 26.13)
            e = e[:N + 1] + [e[2 * N - h] for h in range(N + 1, 2 * N + 1)]
        e = e[:2 * N + 1]
        lo = next(i for i, x in enumerate(e) if x)
        assert all(x == 0 for x in e[lo + 1::2])
        P = list(e[lo::2])
        while P and P[-1] == 0:
            P.pop()
        c[(lo, tuple(P))] += 1
    return c, d.get("N")


def ip23(path):
    op = gzip.open if path.endswith(".gz") else open
    d = json.load(op(path, "rt"))
    c = Counter()
    nip = 0
    dims = Counter()
    for o in d["comps"]:
        dims[int(o["dimK"])] += 1
        if o.get("IP") is None:
            continue
        IP = o["IP"] if isinstance(o["IP"], list) else json.loads(o["IP"])
        c[(int(o["codim"]), tuple(int(x) for x in IP))] += 1
        nip += 1
    return c, nip, len(d["comps"]), dims


def main():
    for case, f26, f23 in [("D6_w1", "terms_D6_w1.json", "ip_Dq_6.json"),
                           ("D5_w5", "types_D5_w5.json", "ip_Dspin_5_combined.json"),
                           ("A6_w3 (sl_7 omega_3)", "terms_A6_w3.json", "ip_A_3_7_combined.json.gz")]:
        c26, N = ext26(os.path.join(HERE, "26_data", f26))
        c23, nip, ncomp, dims = ip23(os.path.join(HERE, "23_data", f23))
        excess = c23 - c26
        d26 = Counter()
        for (z, P), m in c26.items():
            d26[len(P) - 1] += m
        print("%s: 26 has %d types (%d Ext classes); 23 has %d components, %d with IP (%d classes)" % (
            case, sum(c26.values()), len(c26), ncomp, nip, len(c23)))
        print("   23's (codim, IP) multiset is a sub-multiset of 26's: %s; classes where 23 exceeds 26: %s" % (
            not excess, dict(excess) if excess else "none"))
        print("   dims K: 26 %s" % [d26.get(i, 0) for i in range(max(d26) + 1)])
        print("           23 %s" % [dims.get(i, 0) for i in range(max(d26) + 1)])
        full = [i for i in range(max(d26) + 1) if dims.get(i, 0) == d26.get(i, 0)]
        print("   dims where 23's count equals 26's: %s" % full)
        # per class: for dims where 23 is complete, are the classes equal?
        for dd in full:
            a = Counter({k: v for k, v in c23.items() if len(k[1]) - 1 == dd})
            b = Counter({k: v for k, v in c26.items() if len(k[1]) - 1 == dd})
            allip = sum(a.values()) == dims.get(dd, 0)
            print("     dim %d: all 23 components have IP: %s; Ext classes equal: %s" % (dd, allip, a == b if allip else "n/a"))


if __name__ == "__main__":
    main()
