"""
15 -- print the correction terms C = N - G_12 of a 15_first record, grouped by move pattern, with source
states, dots, parameter monomial, the coefficient of N and of the generator, and kappa = coeff * strand_sign.
Pure Python.

    python3 15_show.py 15_data/first_A5_w2_s0.json [--all] [--pattern SUBSTRING] [--N]   (--N: the N terms)
"""
import sys
import json
from collections import defaultdict


def mono(d):
    return " ".join(k if v == 1 else "%s^%d" % (k, v) for k, v in sorted(d.items())) or "1"


def main():
    path = sys.argv[1]
    R = json.load(open(path))
    key = "N_terms" if "--N" in sys.argv else "corrections"
    recs = R.get(key) or []
    pat = sys.argv[sys.argv.index("--pattern") + 1] if "--pattern" in sys.argv else None
    print("%s: p=%s J=%s chains=%s" % (R["tag"], R["p"], R["J"], R["chains"]))
    groups = defaultdict(list)
    for r in recs:
        g = r["moves"] + (" [dots on %s]" % ",".join(sorted(r["dots_on"])) if r["dots_on"] else "")
        groups[g].append(r)
    for g, rs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        if pat and pat not in g:
            continue
        print("\n## %s   (%d)" % (g, len(rs)))
        for r in rs[: (None if "--all" in sys.argv else 8)]:
            src = " ".join("%s=%s" % (q, r["source"][q]) for q in sorted(r["source"], key=lambda z: int(z[1:])))
            extra = ("N=%s gen=%s" % (r.get("N_coeff"), r.get("gen_coeff"))) if "N_coeff" in r else "coeff=%s" % r["coeff"]
            print("   %s | %s | %s %s | kappa=%s" % (src, extra, mono(r["params"]), mono(r["dots"]), r["kappa"]))


if __name__ == "__main__":
    main()
