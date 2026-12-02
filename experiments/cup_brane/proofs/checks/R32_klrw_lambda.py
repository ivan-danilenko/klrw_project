"""
R32 -- P32.4 ("the canonical arrow equals Phi_TU, scalar 1") checked at the level of ELEMENTS of A, with klrw products
(through R26b's Laurent wrapper R26b_d2.Lau over alg.py), no polynomial representation:
    Phi_TU := g_T * psi_{i_1} * ... * psi_{i_k} * psi_{j_1} * ... * g_U      (one generator at a time; d, w^U from R32_lib,
                                                                               bubble-sort words)
compared with the stored canonical arrow arrow_json (31 / 26_koszul4 part files, read-only): equal as elements over
Q[params^{+-1}]?  Also lambda if proportional.  Sample: all arrows with same-colour inversions + K random others.

    sage -python R32_klrw_lambda.py CASE K
"""
import os
import sys
import time
import random
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R32_lib as L  # noqa: E402
from R26b_d2 import Lau  # noqa: E402

T0 = time.time()


def main():
    case, K = sys.argv[1], int(sys.argv[2])
    P0, whole = L.load_case(case)
    st = [L.parse_state(x) for x in P0["states"]]
    adj = L.edges(L.CT[case])
    arrows = sorted(tuple(a) for a in P0["arrows"] if whole[a[0]] and whole[a[1]])
    info = {}
    for (T, U) in arrows:
        cos = L.double_cosets(adj, st[T], st[U])
        one = [c for c in cos if c["delta"] == 1][0]
        d = one["d"]
        s = st[T]
        ncc = sum(1 for p in range(len(s)) for q in range(p + 1, len(s)) if s[p] > 0 and s[p] == s[q] and d[p] > d[q])
        info[(T, U)] = (d, ncc)
    inv = [a for a in arrows if info[a][1]]
    rnd = random.Random(4242)
    if len(inv) > 2 * K:
        inv = sorted(rnd.sample(inv, 2 * K))
    rest = rnd.sample([a for a in arrows if not info[a][1]], K)
    sample = inv + rest
    E = Lau(list(L.CT[case]), L.state_text(st[0]))
    gel = {}

    def g(X):
        if X not in gel:
            gel[X] = E.parse(P0["g_json"][X])
        return gel[X]

    def letters(s, word, x):
        for i in word:
            t = L.apply_word_state(s, [i])
            x = E.mul(x, E.parse([{"right_state": L.state_text(t), "word": [i], "dots": {}, "coeff": "1", "laurent": {}}]))
            s = t
        return x, s
    out = Counter()
    for (T, U) in sample:
        d, ncc = info[(T, U)]
        s, t = st[T], st[U]
        wU = L.block_reversal(t, d, s)
        x, s1 = letters(s, L.bubble(d), g(T))
        assert s1 == t
        x, s2 = letters(t, L.bubble(wU), x)
        assert s2 == t
        x = E.mul(x, g(U))
        a = E.parse(P0["arrow_json"]["%d->%d" % (T, U)])
        if x == a:
            out["ncc=%d: Phi_TU == canonical arrow (exact, Laurent)" % ncc] += 1
        else:
            # proportional?
            ks = set()
            for k in set(x) | set(a):
                vx, va = x.get(k, {}), a.get(k, {})
                if set(vx) != set(va) or len(vx) != 1:
                    ks.add("not proportional")
                    continue
                (px, cx), = vx.items()
                (pa, ca), = va.items()
                ks.add((tuple(i - j for i, j in zip(pa, px)), ca / cx))
            out["ncc=%d: Phi_TU != canonical arrow: %s" % (ncc, sorted(map(str, ks))[:3])] += 1
        E.pc.clear()
        E.clear_klrw()
    print("[%6.1fs] %s: %d arrows (%d with inversions + %d random others)" % (time.time() - T0, case, len(sample), len(inv), K))
    for k, v in sorted(out.items()):
        print("   %s: %d" % (k, v))
    # negative control: Phi with the two block-reversal words omitted must differ where f_U > 0
    det = tot = 0
    for (T, U) in sample:
        d, ncc = info[(T, U)]
        s, t = st[T], st[U]
        wU = L.block_reversal(t, d, s)
        if wU == list(range(len(t))) or tot >= 40:
            continue
        x, _ = letters(s, L.bubble(d), g(T))
        x = E.mul(x, g(U))
        a = E.parse(P0["arrow_json"]["%d->%d" % (T, U)])
        tot += 1
        det += (x != a)
    print("   control (psi_{w^U} omitted, arrows with a merge): differs from the canonical arrow at %d of %d" % (det, tot))


if __name__ == "__main__":
    main()
