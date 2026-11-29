"""
10 -- compare the dump-free step-local N-representatives (10_data/local2_<case>_<k>.json) with the
dump-based ones (10_data/local_<case>_<k>.json): per cover, proportional up to a monomial?

    python3 10_cmp_local.py CASE STEP ...
"""
import sys, os, json
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))


def key(t):
    return (t["tgt_env"], tuple(t["tgt_eps"]), tuple(t["src_eps"]), tuple(t["word"]), tuple(sorted(t["dots"].items())))


def load(path):
    out = {}
    for t in json.load(open(path))["rep_terms"]:
        out[key(t)] = (int(t["coeff"]) if str(t["coeff"]).lstrip("-").isdigit() else t["coeff"], t["params"])
    return out


if __name__ == "__main__":
    case = sys.argv[1]
    for k in sys.argv[2:]:
        a = load(os.path.join(HERE, "10_data", "local2_%s_%s.json" % (case, k)))
        b = load(os.path.join(HERE, "10_data", "local_%s_%s.json" % (case, k)))
        res = Counter()
        for kk in set(a) | set(b):
            if kk not in a or kk not in b:
                res["only in " + ("dump-free" if kk in a else "dump")] += 1
                continue
            (ca, pa), (cb, pb) = a[kk], b[kk]
            ratio = {x: pa.get(x, 0) - pb.get(x, 0) for x in set(pa) | set(pb)}
            ratio = tuple(sorted((x, e) for x, e in ratio.items() if e))
            res[(kk[0], ca / cb, ratio)] += 1
        print("step %s:" % k, dict(res))
