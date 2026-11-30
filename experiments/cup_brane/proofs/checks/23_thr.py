"""
23, round 7 -- write the geometric prediction for a cup to 23_data/thr_<case>.json, with the time of writing (blind
comparison protocol with front 26): number of components found (per cell, against the per-cell prediction of
23_cellpred.py), by dim K, Ext polynomials t^codim IP(K) where computed, the terms of the minimal resolution by h and their
total over the components with IP, the components without IP, the singular factor kinds.

    python3 23_thr.py CASE THRNAME IPFILE [--expected-total T] [--note TEXT]
    e.g. python3 23_thr.py Dspin_5 D5_w5 23_data/ip_Dspin_5.json --expected-total 1630
"""
import sys
import json
import time
from collections import Counter


def main():
    a = sys.argv[1:]
    case, name, ipf = a[0], a[1], a[2]
    d = json.load(open(ipf))
    comps = d["comps"]
    N = (len(d["terms_by_h"]) - 1) // 2
    pred = {}
    cur = None
    for line in open("23_logs/pred_cells.log"):
        if ":" in line and not line.startswith(" ") and not line.startswith("recorded"):
            cur = line.split(":")[0].strip()
            continue
        w = line.split()
        if cur == (a[a.index("--pred-case") + 1] if "--pred-case" in a else case) and len(w) == 3 and w[0].isdigit():
            pred[w[1]] = int(w[2])
    percell = Counter(c["cell"] for c in comps)
    noip = [c for c in comps if c.get("IP") is None]
    ext = Counter()
    for c in comps:
        if c.get("IP") is not None:
            ext[(c["codim"], tuple(c["IP"]))] += 1
    out = dict(case=name, chart_case=case, N=N, recorded=time.strftime("%Y-%m-%d %H:%M:%S"),
               source="geometry only (23_cells7.py / 23_gtstrat2.py cells mod 32003, 23_ipcomp.py: hyperbolic stalks by "
                      "Lemma 20.1 / small resolutions / Lemma 23.1, Lemma 23.3 completion)",
               components_found=len(comps),
               expected_total=int(a[a.index("--expected-total") + 1]) if "--expected-total" in a else None,
               per_cell={k: [percell[k], pred.get(k)] for k in sorted(set(percell) | set(pred), key=lambda x: str(x))},
               by_dimK=[sum(1 for c in comps if c["dimK"] == q) for q in range(N + 1)],
               components_with_IP=len(comps) - len(noip), components_without_IP=len(noip),
               terms_by_h_over_components_with_IP=d["terms_by_h"], total_summands_over_components_with_IP=d["total"],
               ext_classes=[[c_, list(ip), m] for (c_, ip), m in sorted(ext.items())],
               without_IP=[dict(cell=c["cell"], dimK=c["dimK"], fixed=c["fixed"], bad=c.get("bad")) for c in noip],
               singular_factor_kinds=d.get("kinds"),
               note=a[a.index("--note") + 1] if "--note" in a else "")
    json.dump(out, open("23_data/thr_%s.json" % name, "w"), indent=0)
    print("%s: %d components (expected %s), IP for %d, total over those %d; recorded %s" % (
        name, len(comps), out["expected_total"], out["components_with_IP"], d["total"], out["recorded"]))
    print("terms by h: %s" % d["terms_by_h"])
    miss = {k: v for k, v in out["per_cell"].items() if v[0] != v[1]}
    print("cells differing from the prediction (found, predicted): %s" % miss)


if __name__ == "__main__":
    main()
