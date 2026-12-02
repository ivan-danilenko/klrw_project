"""
R32 -- scope of Rule 32.8 (pure combinatorics, plain python3; own code R32_lib).  Per case:
  * types, whole types, complements; COVERED = whole with all neighbours (in the arrow quiver) whole;
  * covered types all of whose arrows are inversion-free (where Rule 32.8 is the closed formula of Prop. 32.4 for every
    2-cycle) vs covered types with at least one arrow whose move has a same-colour inversion;
  * arrows between whole types with / without inversion; with inversion: does the class of U (26_data/iso) contain a whole
    state s' with an inversion-free move from s_T (the case of P32.3 / P32.3')?
  * uncovered types: how many have ALL neighbours covered (32 §6(iv): "none")?

    python3 R32_scope.py CASE
"""
import os
import sys
import json
import gzip
import pickle
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R32_lib as L  # noqa: E402


def main():
    case = sys.argv[1]
    P0, whole = L.load_case(case)
    adj = L.edges(L.CT[case])
    st = [L.parse_state(x) for x in P0["states"]]
    arrows = sorted(tuple(a) for a in P0["arrows"])
    aset = set(arrows)
    assert all((b, a) in aset for (a, b) in arrows)
    nb = defaultdict(set)
    for (a, b) in arrows:
        nb[a].add(b)
    n = len(st)
    W = [T for T in range(n) if whole[T]]
    cov = set(T for T in W if all(whole[U] for U in nb[T]))
    unc = [T for T in range(n) if T not in cov]
    iso = L.jload(os.path.join(HERE, "26_data", "iso_%s.json.gz" % case))
    cls = {}
    for i, c in enumerate(iso["classes"]):
        for m in c:
            cls[m] = i
    inv = {}
    alt = Counter()
    for (a, b) in arrows:
        if whole[a] and whole[b]:
            cos = L.double_cosets(adj, st[a], st[b])
            one = [c for c in cos if c["delta"] == 1]
            assert len(one) == 1 and min(c["delta"] for c in cos) >= 1
            d = one[0]["d"]
            s = st[a]
            ncc = sum(1 for p in range(len(s)) for q in range(p + 1, len(s)) if s[p] > 0 and s[p] == s[q] and d[p] > d[q])
            inv[(a, b)] = ncc
            if ncc:
                found = 0
                for m in iso["classes"][cls[L.state_text(st[b])]]:
                    s2 = L.parse_state(m)
                    cos2 = L.double_cosets(adj, s, s2)
                    one2 = [c for c in cos2 if c["delta"] == 1]
                    if len(one2) != 1:
                        continue
                    d2 = one2[0]["d"]
                    if not any(s[p] > 0 and s[p] == s[q] and d2[p] > d2[q] for p in range(len(s)) for q in range(p + 1, len(s))):
                        found += 1
                alt["ncc=%d: %s" % (ncc, "has %d inversion-free alternative state(s)" % found if found else "no alternative")] += 1
    covfree = sum(1 for T in cov if all(inv[(T, U)] == 0 for U in nb[T]))
    allnbcov = sum(1 for T in unc if all(U in cov for U in nb[T]))
    print("%s: %d types (%d whole, %d complements); covered %d; uncovered %d (%d complements, %d whole with a complement "
          "neighbour)" % (case, n, len(W), n - len(W), len(cov), len(unc), n - len(W), len(unc) - (n - len(W))))
    print("   covered types with only inversion-free arrows: %d; with at least one inversion arrow: %d" % (covfree, len(cov) - covfree))
    print("   arrows between whole types: %d, with same-colour inversions: %d (%s)" % (
        len(inv), sum(1 for v in inv.values() if v), dict(Counter(v for v in inv.values() if v))))
    print("   inversion arrows by alternative states: %s" % sorted(alt.items()))
    print("   uncovered types all of whose neighbours are covered: %d" % allnbcov)
    print("   2-cycles at covered types: %d, of them through inversion arrows: %d" % (
        sum(len(nb[T]) for T in cov), sum(1 for T in cov for U in nb[T] if inv[(T, U)])))


if __name__ == "__main__":
    main()
