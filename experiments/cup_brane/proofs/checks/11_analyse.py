"""
Statistics over the stored comparison maps 11_data/G_*.jsonl (written by 11_solve.py):

  * support: in every labelled-basis term [tau]_{I->J}: no strand crosses W (tau(I) = J); every strand
    starting on the right moves weakly down (tau(b) <= b), every strand on the left weakly up;
  * coefficients: polynomial or not; denominators only (x_a - x_b) with a, b both on the left of I;
    product form (unit * parameters * linear factors (x_a - x_b)^{+-1} * bigon polynomials Q);
    the non-product terms are listed with their bijections;
  * the uniqueness data of the header.

    sage -python 11_analyse.py [GLOB]          (default 11_data/G_*.jsonl)
"""
import sys, os, glob, json, importlib
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L7 = importlib.import_module("07_lab")


def factor_kind(f, word):
    xs = sorted(int(str(v)[1:]) for v in f.variables() if str(v).startswith("x"))
    ps = [v for v in f.variables() if not str(v).startswith("x")]
    if not xs:
        return "par"
    if f.degree() == 1 and len(xs) == 2 and not ps and word[xs[0] - 1] == word[xs[1] - 1]:
        return "lin"
    if len(xs) == 2 and len(ps) == 2 and f.total_degree() == 2:
        return "Q"
    if len(xs) == 1 and len(ps) == 1 and f.total_degree() == 2:
        return "u"
    return "other"


def main(pattern):
    files = sorted(glob.glob(pattern))
    tot = Counter()
    nonprod_examples = []
    rows = []
    for path in files:
        lines = open(path).read().splitlines()
        head = json.loads(lines[0])["header"]
        ct, red, word = head["type"], head["red"], tuple(int(c) for c in head["word"])
        Lb = L7.Lab(ct, red, word)
        F = Lb.F
        st = Counter()
        recs = [json.loads(line) for line in lines[1:]]
        if recs and "tau" in recs[0]:            # 11_scan format: one record per bracket term
            grouped = defaultdict(list)
            for rec in recs:
                grouped[(tuple(rec["I"]), tuple(rec["J"]))].append(rec)
            recs = [{"I": list(k[0]), "J": list(k[1]), "brackets": v} for k, v in grouped.items()]
        for rec in recs:
            I, J = frozenset(rec["I"]), frozenset(rec["J"])
            st["components"] += 1
            for br in rec["brackets"]:
                tau = br["tau"]
                st["terms"] += 1
                if any((s in I) != (tau[s - 1] in J) for s in range(1, len(word) + 1)):
                    st["W_crossing"] += 1
                if any((s in I and tau[s - 1] > s) or (s not in I and tau[s - 1] < s) for s in range(1, len(word) + 1)):
                    st["not_monotone_support"] += 1
                f = F(br["coeff"])
                if not br["poly"]:
                    st["nonpoly"] += 1
                    for fac, e in f.denominator().factor():
                        xs = [int(str(v)[1:]) for v in fac.variables() if str(v).startswith("x")]
                        if any(x in I for x in xs):
                            st["denominator_with_right_strand"] += 1
                kinds = [factor_kind(fac, word) for fac, e in list(f.numerator().factor()) + list(f.denominator().factor())]
                if "other" in kinds:
                    st["nonproduct"] += 1
                    if len(nonprod_examples) < 40:
                        nonprod_examples.append((head["word"], red, sorted(I), sorted(J), br["cycles"], br["coeff"][:160]))
        for k, v in st.items():
            tot[k] += v
        rows.append((head, st))
        print("{}{} red {} {:<8} cyclic {} chain maps {} null-htpic {} G {:<12} | comps {} terms {} nonpoly {} nonproduct {} W-cross {} nonmonotone {} den-right {}".format(
            ct[0], ct[1], red, head["word"], head.get("cyclic"), head.get("chain_map_dim"), head.get("null_homotopic_dim"), head.get("G_from", head.get("source")),
            st["components"], st["terms"], st["nonpoly"], st["nonproduct"], st["W_crossing"], st["not_monotone_support"],
            st["denominator_with_right_strand"]), flush=True)
    print("TOTAL over {} words: {}".format(len(files), dict(tot)))
    print("non-product terms (first 40):")
    for ex in nonprod_examples:
        print("   ", ex)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "11_data", "G_*.jsonl"))
