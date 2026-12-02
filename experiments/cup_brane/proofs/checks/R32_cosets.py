"""
R32 -- 32 §1 (ii), (iii): the braid terms of the stored 2-cycles (R26b's klrw products of the rep arrows, read-only) at
whole types: the double coset (contingency matrix of runs) of the permutation of every basis braid, its delta, dots.
Claims checked: every braid term lies in the identity coset or in a coset with delta = 2; every delta = 2 coset of s_T
occurs in some 2-cycle at T; each such coset contributes a single basis braid, without dots; classification of the
delta = 2 cosets (one-colour exchange of facing end strands of consecutive runs c^(a) u c^(b) with wt_c(u) = a + b, or
several such exchanges in several colours).  Pure combinatorics + reading of the products.

    python3 R32_cosets.py CASE
"""
import os
import sys
import pickle
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R32_lib as L  # noqa: E402


def perm_of(s, word):
    pos = list(range(len(s)))          # pos[p] = current position of the strand that started at p
    where = list(range(len(s)))        # where[q] = strand at position q
    for i in word:
        a, b = where[i - 1], where[i]
        where[i - 1], where[i] = b, a
        pos[a], pos[b] = i, i - 1
    return pos


def main():
    case = sys.argv[1]
    P0, whole = L.load_case(case)
    adj = L.edges(L.CT[case])
    st = [L.parse_state(x) for x in P0["states"]]
    pref, nch = L.R26B[case]
    cyc = defaultdict(dict)
    for ch in range(nch):
        z = pickle.load(open(os.path.join(L.SCRATCH, "R26b_full", "%s_chunk_%03d_of_%03d.pkl" % (pref, ch, nch)), "rb"))
        for (T, U, W), terms in z["res"].items():
            if T == W and whole[T]:
                cyc[T][U] = terms
        del z
    c = Counter()
    kinds = Counter()
    for T in sorted(cyc):
        s = st[T]
        rid = L.run_id(s)
        cos = L.double_cosets(adj, s, s)
        d2 = {c_["mat"]: c_ for c_ in cos if c_["delta"] == 2}
        seen = defaultdict(set)
        dots = defaultdict(bool)
        bad = 0
        for U, terms in cyc[T].items():
            for (rs, w, de), pe, cc in terms:
                p = perm_of(s, w)
                mat = tuple(sorted(Counter((rid[q], rid[p[q]]) for q in range(len(s)) if s[q] > 0).items()))
                # identify the coset by its contingency data; compare with the run-minimal construction's matrices
                key = None
                for m_, c_ in [(m_, c_) for m_, c_ in ((x["mat"], x) for x in cos)]:
                    dd = c_["d"]
                    mm = tuple(sorted(Counter((rid[q], rid[dd[q]]) for q in range(len(s)) if s[q] > 0).items()))
                    if mm == mat:
                        key = (m_, c_["delta"])
                        break
                if key[1] == 0:
                    continue
                if key[1] != 2:
                    bad += 1
                seen[key[0]].add(w)
                dots[key[0]] |= any(de)
        c["types"] += 1
        c["types with a braid term outside identity / delta=2 cosets"] += (bad > 0)
        c["types where every delta=2 coset occurs"] += (set(seen) >= set(d2))
        c["types where some delta=2 coset does not occur"] += (not set(seen) >= set(d2))
        c["delta=2 cosets occurring with exactly one basis braid"] += sum(1 for m_ in seen if len(seen[m_]) == 1)
        c["delta=2 cosets occurring with several basis braids"] += sum(1 for m_ in seen if len(seen[m_]) > 1)
        c["delta=2 cosets occurring with dots"] += sum(1 for m_ in seen if dots[m_])
        for m_, c_ in d2.items():
            d = c_["d"]
            moved = [q for q in range(len(s)) if s[q] > 0 and rid[q] != rid[d[q]]]
            cols = Counter(s[q] for q in moved)
            lens = tuple(sorted(Counter(L.runs(s)[rid[q]][2] for q in moved).items()))
            kinds["moved strands per colour %s, colours %d, run lengths of moved strands %s" % (
                sorted(cols.values()), len(cols), lens)] += 1
    print(case)
    for k, v in sorted(c.items()):
        print("   %s: %d" % (k, v))
    for k, v in sorted(kinds.items()):
        print("   delta=2 coset kind: %s: %d" % (k, v))


if __name__ == "__main__":
    main()
