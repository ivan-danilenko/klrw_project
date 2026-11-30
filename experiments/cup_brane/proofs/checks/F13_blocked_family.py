"""
F13 extension: for a piece whose stored N_T^mon has a kernel with unstored vectors, rule (B) (F13_blocked.py) on the
piece, and then 08's family test on the sources (as 13_lib.nt_family_check, reimplemented): a component fails the test
if (d - tree formula) has a term of r-degree <= 2, or if d has a non-monotone term (a strand from the left side ending
on the right side).  Also: which components differ from the stored N_T^mon, and whether the difference is a
combination of the components' terms of r-degree >= 3 only (printed).

    sage -python F13_blocked_family.py PIECEFILE [rule=B|none]
"""
import sys, os, importlib, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
FB = importlib.import_module("F13_blocked")
F = importlib.import_module("F13_rec")
L6 = importlib.import_module("06_lib")


def main(argv):
    opts = dict(a.split("=", 1) for a in argv if "=" in a)
    pos = [a for a in argv if "=" not in a]
    FB.RULE["rule"] = opts.get("rule", "B")
    F.OPT["shortcut"] = 1
    F.OPT["checkT"] = 0
    t0 = time.time()
    data = json.load(open(pos[0]))
    ct, red, word = list(data["cartan_type"]), data["red"], tuple(data["word"])
    R = FB.BRec(ct, red, word, shortcut=True)
    m = R.m
    verts = [frozenset(v) for v in data["vertices"]]
    srcs = [I for I in verts if m in I]
    for I in sorted(srcs, key=lambda I: (-len(I), sorted(I))):
        R.D(m, I)
    nd = {k: len(v) for k, v in R.nondiv.items() if v}
    rnames = {i for i, nm in enumerate(R.S.D.variable_names()) if nm.startswith("r_")}
    n_low = n_nonmon = 0
    for I in srcs:
        row = R.D(m, I)
        tree = R.tree_D(m, I)
        for K in set(row) | set(tree):
            diff = row.get(K, R.zero) - tree.get(K, R.zero)
            if any(sum(ex[i] for i in rnames) <= 2 for _, _, cf in L6.terms_of(R.S, I, K, diff) for ex in cf.dict()):
                n_low += 1
            if any(any(x not in I and sg[x - 1] in K for x in range(1, m + 1))
                   for sg, _, _ in L6.terms_of(R.S, I, K, row.get(K, R.zero))):
                n_nonmon += 1
    _, ref, _ = F.load_json(R, pos[0])
    diffs = []
    for I in srcs:
        mine = R.D(m, I)
        for K in set(mine) | set(ref[I]):
            if m in K:
                continue
            d = mine.get(K, R.zero) - ref[I].get(K, R.zero)
            if not d.is_zero():
                mind = min(sum(ex[i] for i in rnames) for _, _, cf in L6.terms_of(R.S, I, K, d) for ex in cf.dict())
                diffs.append((sorted(I), sorted(K), mind))
    print("== F13_blocked_family %s rule %s: nondiv %s; family test: components with a non-tree term of r-degree <= 2: %d,"
          " with a non-monotone term: %d; differ from stored: %d (kernel dim %s, vectors stored: %s)  [%.0fs]"
          % (os.path.basename(pos[0]), FB.RULE["rule"], nd or 0, n_low, n_nonmon, len(diffs), data.get("kernel_dim"),
             bool(data.get("kernel_terms")), time.time() - t0), flush=True)
    for I, K, mind in diffs[:12]:
        print("   differs: %s -> %s, lowest r-degree of the difference %d" % (I, K, mind), flush=True)
    print("RESULT family %s rule %s: nondiv %s, low %d, nonmon %d, differ %d" % (os.path.basename(pos[0]), FB.RULE["rule"],
          nd or 0, n_low, n_nonmon, len(diffs)), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
