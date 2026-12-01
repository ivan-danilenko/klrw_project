#!/usr/bin/env python3
"""
29 (after R29, E3) -- at which labels is the D_6 omega_6 test of Conjecture 29.A circular?

For each of the 160 new classes (indices >= n0 = 32788 of 29_data/types_D6_w6.json.gz) compare its SOURCE state (the
candidate whose residual it was, as stored in the type list) with the V2 leading state (natural order) of the label that
the unit-triangularity test 29_tri2.py assigns to it (29_data/tri2_D6_w6.json.gz, rows[i]['state'], rows[i]['type']).
Also: whether the source is the leading state of SOME label, and the shape of pi at the assigned label (multiplicity-free,
a repeated root, empty).  Reads stored data only (no kernel, no KLRW product).

    python3 29_circ.py            (log: 29_logs/circ_D6_w6.log)
"""
import gzip
import json
import os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "29_data")


def main():
    t = json.load(gzip.open(os.path.join(D, "types_D6_w6.json.gz"), "rt"))
    tr = json.load(gzip.open(os.path.join(D, "tri2_D6_w6.json.gz"), "rt"))
    nwhole = t["nwhole"]
    classes = [("whole", s) for s in t["whole"]] + [("new", b["source"]) for b in t["new"]] + \
              [("laurent", b["source"]) for b in t["new_laurent"]]
    nT = len(classes)
    n0 = 32788
    assert nT == 32948 and nwhole == 22764
    rows, labels = tr["rows"], tr["labels"]
    assert len(rows) == nT == len(labels)
    type2row = {}
    lead2row = {}
    for i, r in enumerate(rows):
        assert r["type"] not in type2row
        type2row[r["type"]] = i
        lead2row.setdefault(r["state"], []).append(i)
    assert len(type2row) == nT
    print("tri2: %d labels, bijective onto %d types" % (len(rows), len(type2row)))

    def pishape(pi):
        if not pi:
            return "empty"
        return "multfree" if len(set(pi)) == len(pi) else "repeated"

    stat = Counter()
    lines = []
    for U in range(n0, nT):
        kind, src = classes[U]
        i = type2row[U]
        lead = rows[i]["state"]
        own = (src == lead)
        other = [j for j in lead2row.get(src, []) if j != i]
        shp = pishape(labels[i][2])
        stat[(own, bool(other), shp)] += 1
        lines.append("type %5d (%s) label %s K=%s  source %s  %s" % (
            U, kind, labels[i][:2] + [shp], rows[i]["K"], src,
            "= OWN leading state" if own else ("= leading state of label row %s" % other if other else
                                               "not a natural-order leading state")))
    for ln in lines:
        print(ln)
    print("summary (own leading state?, leading state of another label?, pi shape): count")
    for k, v in sorted(stat.items(), key=str):
        print("  %s: %d" % (k, v))
    own = sum(v for k, v in stat.items() if k[0])
    print("new classes whose source is the leading state of their own (tri2) label: %d of %d" % (own, nT - n0))
    # the old 32788: how many of their sources are leading states (own / other)?
    o_own = o_other = 0
    for U in range(n0):
        kind, src = classes[U]
        if kind == "whole":
            continue
        i = type2row[U]
        if src == rows[i]["state"]:
            o_own += 1
        elif src in lead2row:
            o_other += 1
    print("26's 10024 complements: source = own leading state %d, = another label's leading state %d" % (o_own, o_other))
    w_own = sum(1 for U in range(nwhole) if classes[U][1] == rows[type2row[U]]["state"])
    w_any = sum(1 for U in range(nwhole) if classes[U][1] in lead2row)
    print("22764 whole classes: representative = own leading state %d, = some leading state %d" % (w_own, w_any))
    shp_all = Counter(pishape(labels[type2row[U]][2]) for U in range(n0, nT))
    print("pi shape at the labels of the 160: %s" % dict(shp_all))
    shp_old = Counter(pishape(labels[type2row[U]][2]) for U in range(n0))
    print("pi shape at the labels of the 32788 classes from 26: %s" % dict(shp_old))
    # sl_7 omega_3: the family was built by 26 (Algorithm 26.9', <= 2-defect candidates), not from leading states
    ta = json.load(gzip.open(os.path.join(D, "tri2_A6_w3.json.gz"), "rt"))
    print("sl_7 omega_3 (tri2_A6_w3): stats %s; pi shape over all %d labels: %s" % (
        ta["stats"], len(ta["labels"]), dict(Counter(pishape(l[2]) for l in ta["labels"]))))


if __name__ == "__main__":
    main()
