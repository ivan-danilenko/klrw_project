"""
23, round 7 -- combine the IP data of a case from (a) the components inherited from a smaller minuscule Schubert variety
(Lemma 23.2: same K, same IP, codim in the big X = N - dim K) and (b) the components of the new cells; write the terms of the
minimal resolution predicted by the model (t^{codim K} IP(K; t^2), summed) for the components with IP.

    python3 23_combine.py N OUT  SUB_IP.json [SUB_IP.json ...] -- NEW_IP.json [...]
    e.g. python3 23_combine.py 12 23_data/ip_A_3_7_combined.json 23_data/ip_A_3_6.json -- 23_data/ip_A_3_7.json
"""
import sys
import json
from collections import Counter


def main():
    a = sys.argv[1:]
    N = int(a[0])
    outp = a[1]
    k = a.index("--")
    subs, news = a[2:k], a[k + 1:]
    comps = []
    for f in subs:
        for c in json.load(open(f))["comps"]:
            comps.append(dict(c, inherited_from=f))
    for f in news:
        comps.extend(json.load(open(f))["comps"])
    byh = Counter()
    tot = 0
    noip = 0
    for c in comps:
        if c.get("IP") is None:
            noip += 1
            continue
        codim = N - c["dimK"]
        c["codim"] = codim
        for j, m in enumerate(c["IP"]):
            byh[codim + 2 * j] += m
        tot += sum(c["IP"])
    terms = [byh[h] for h in range(2 * N + 1)]
    json.dump(dict(comps=comps, terms_by_h=terms, total=tot, N=N), open(outp, "w"), indent=0)
    print("components %d (inherited %d), with IP %d, without %d; total summands over those with IP %d" % (
        len(comps), sum(1 for c in comps if "inherited_from" in c), len(comps) - noip, noip, tot))
    print("terms by h: %s" % terms)


if __name__ == "__main__":
    main()
