"""
10 -- sign rule for the uncrossed (iii y) terms of the N-representatives (pure Python, reads
10_data/annotated_terms.json written by 10_annotate.py).

Hypothesis (Koszul rule): coeff(iii y at source v) = const(component, y) * (-1)^{n_y(v) + n_p(v)},
n_y = number of elements of the stack of y lying outside y (greater depth) that are in the upper state
(BL or C) at v, n_p = the same for the mover p in its stack of the source envelope.
"""
import json, os, sys, importlib.util
from collections import defaultdict, Counter
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("ann", os.path.join(HERE, "10_annotate.py"))
A = importlib.util.module_from_spec(spec)
sys.argv = ["x"]
spec.loader.exec_module(A)


def main():
    recs = A.load_all()
    cds = {}
    for case, nf, r in recs:
        cd = A.case_data_from_record(r)
        if cd is not None:
            cds[case + "#%d" % r["step"]] = cd
        elif case not in cds:
            cds[case] = A.case_data(case)
    T = json.load(open(os.path.join(HERE, "10_data", "annotated_terms.json")))
    by = defaultdict(list)
    for t in T:
        if t["kind"]["order"] == 1:
            by[(t["case"], t["step"], t["tgt_env"])].append(t)
    res = Counter()
    bad = []
    up = lambda s: 1 if s in ("BL", "C") else 0
    for key, terms in sorted(by.items()):
        cd = cds[terms[0]["cdkey"]]
        p = terms[0]["movers"][0]
        chain, nl = cd.chain[key[1]]
        side = {x: ("L" if i < nl else "R") for i, x in enumerate(chain)}
        depth = {x: ((i + 1) if i < nl else (len(chain) - i)) for i, x in enumerate(chain)}
        rows = defaultdict(list)
        for t in terms:
            if t["kind"]["p"] == "BL>BR" and not t["exchanges"]:
                qs = [x for x in t["source"] if t["target_labels"][x] != t["source"][x] and x != p]
                if len(qs) == 1:
                    rows[qs[0]].append((t["source"], int(t["coeff"])))
        Sp = [x for x in chain if x != p and side[x] == side[p] and depth[x] > depth[p]]
        for y, rr in rows.items():
            Sy = [x for x in chain if x not in (p, y) and side[x] == side[y] and depth[x] > depth[y]]
            mags = Counter(abs(c) for _, c in rr)
            ok = False
            for tw in (0, 1):
                vals = set(c * (-1) ** (sum(up(src[x]) for x in Sy) + sum(up(src[x]) for x in Sp if x != y)
                                        + tw * sum(up(v) for v in src.values())) for src, c in rr)
                if len(vals) == 1:
                    ok = True
                    res["twist (-1)^hdeg" if tw else "no twist"] += 1
                    break
            res[ok] += 1
            if not ok:
                bad.append((key, p, y, dict(mags)))
    print("Koszul sign rule for (iii y): holds %d, fails %d" % (res[True], res[False]))
    for b in bad:
        print("   fails:", b)


if __name__ == "__main__":
    main()
