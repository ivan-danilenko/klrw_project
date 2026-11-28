"""
10 -- compare step-local N-representatives built on tree-formula envelopes
(10_data/local2_<case>_tree_<k>.json) with those on klrw's envelopes (local2_<case>_<k>.json):
same support, same |coefficients|, signs = eps(source) eps(target) for a vertex sign eps.

    python3 10_cmp_tree.py CASE STEP ...
"""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    out = {}
    for t in json.load(open(path))["rep_terms"]:
        k = (t["tgt_env"], tuple(t["tgt_eps"]), tuple(t["src_eps"]), tuple(t["word"]),
             tuple(sorted(t["params"].items())), tuple(sorted(t["dots"].items())))
        out[k] = int(t["coeff"])
    return out


def coboundary(edges):
    parent, par = {}, {}

    def find(x):
        if x not in parent:
            parent[x], par[x] = x, 0
        if parent[x] == x:
            return x, 0
        r, p = find(parent[x])
        parent[x], par[x] = r, par[x] ^ p
        return r, par[x]
    for v, w, b in edges:
        (rv, pv), (rw, pw) = find(v), find(w)
        if rv == rw:
            if pv ^ pw != b:
                return False
        else:
            parent[rv], par[rv] = rw, pv ^ pw ^ b
    return True


if __name__ == "__main__":
    case = sys.argv[1]
    for k in sys.argv[2:]:
        a = load(os.path.join(HERE, "10_data", "local2_%s_tree_%s.json" % (case, k)))
        b = load(os.path.join(HERE, "10_data", "local2_%s_%s.json" % (case, k)))
        same_support = set(a) == set(b)
        same_abs = same_support and all(abs(a[x]) == abs(b[x]) for x in a)
        # within one component several terms: their relative signs must agree too
        edges = [(("s", x[2]), ("t", x[0], x[1]), 0 if a[x] == b[x] else 1) for x in a if x in b]
        print("step %s: %d / %d terms, same support %s, same |coeff| %s, signs a vertex coboundary %s"
              % (k, len(a), len(b), same_support, same_abs, coboundary(edges)))
