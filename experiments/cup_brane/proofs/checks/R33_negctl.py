#!/usr/bin/env python3
"""
R33 -- negative controls for the certification of cuspidal characters (33 Lemma 33.9, 33_lib.serre_check,
33_lib.integrality_unit_check, the assertions in 33_lib.System.compute_cuspidal) and for R33_lib.cusp_char_q1.
33_lib is imported READ-ONLY; nothing is written anywhere.
Plants:
  P1  one coefficient perturbed (a word's polynomial + 1)           -> Serre relations must fail
  P2  the whole character multiplied by [2] = q + 1/q                -> unit condition (iv) must fail
  P3  the whole character multiplied by q                            -> palindromic (v) / unit (iv) must fail
  P4  one word deleted                                               -> Serre must fail
  P5  the character of L(g) for the good NON-Lyndon word g = l(b1) l(b2) of the same weight (a genuine dual canonical
      basis element: passes Serre, integrality, unit, palindromic)  -> only the max-word test (ii) can catch it
  P6  a Lyndon word of the right content that is not the good one, fed to 33_lib's System and to R33_lib
  P7  a q=1 character with one value changed, fed to R33_lib's exact checker
    python3 R33_negctl.py
"""
import sys, os, importlib, itertools, copy
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("33_lib")
R = importlib.import_module("R33_lib")


def cert33(S, E, l):
    """33's certificate (i)-(v) as used in 33_sweep / 33_minuscule; returns list of failed conditions"""
    fails = []
    try:
        L.serre_check(S, E)
    except AssertionError:
        fails.append("(i) Serre")
    if max(E, key=S.A.key) != l:
        fails.append("(ii) max word")
    try:
        units = L.integrality_unit_check(E)
        if not units:
            fails.append("(iv) unit")
    except ArithmeticError:
        fails.append("(iii) integrality")
    if not all(L.is_palindromic(p) and all(c > 0 for c in p.values()) for p in E.values()):
        fails.append("(v) palindromic/positive")
    return fails


def main():
    t, n, o = "D", 5, (2, 4, 5, 1, 3)
    S = L.System(t, n, o)
    S.compute_all()
    r = (1, 2, 2, 1, 1)
    l = S.lyn[r]
    E = S.cusp[r]
    print("control: genuine ch L_gamma, %s order %s root %s l=%s: failures %s" % (t + str(n), o, r, l, cert33(S, E, l)))
    w0 = sorted(E, key=S.A.key)[len(E) // 2]
    E1 = copy.deepcopy(E)
    E1[w0] = L.padd(E1[w0], {0: 1})
    print("P1 perturb one coefficient at %s: failures %s" % (w0, cert33(S, E1, l)))
    E2 = {w: L.pmul(p, {1: 1, -1: 1}) for w, p in E.items()}
    print("P2 times [2]: failures %s" % cert33(S, E2, l))
    E3 = {w: L.pshift(p, 1) for w, p in E.items()}
    print("P3 times q: failures %s" % cert33(S, E3, l))
    E4 = {w: p for w, p in E.items() if w != w0}
    print("P4 delete word %s: failures %s" % (w0, cert33(S, E4, l)))
    # P5: dual canonical basis element of a good non-Lyndon word of weight r: L(l(b1) l(b2)) with b1 > b2, computed
    # as the head of L_{b1} o L_{b2}?  Simpler and exact: the q=1 null space with support <= g contains b*_g; we use
    # 33_lib's own shuffle of cuspidals  E*_g = E*_{b1} (sh) E*_{b2} (a dual PBW element; for a two-factor good word
    # with nothing in between it can differ from b*_g, so we only use it as a plant that satisfies Serre)
    found = None
    for b1 in S.roots:
        b2 = tuple(x - y for x, y in zip(r, b1))
        if b2 in S.lyn and S.A.lt(S.lyn[b2], S.lyn[b1]):
            found = (b1, b2)
            break
    b1, b2 = found
    g = S.lyn[b1] + S.lyn[b2]
    P = S.shuffle(S.cusp[b1], S.cusp[b2])
    print("P5 plant = E*_{l(b1)} (sh) E*_{l(b2)}, b1=%s b2=%s, max word %s (good, not Lyndon): failures %s" % (
        b1, b2, max(P, key=S.A.key), cert33(S, P, l)))
    # P6: a non-good Lyndon word of content r
    lw = [w for w in set(itertools.permutations(l)) if S.A.is_lyndon(w) and w != l]
    lw.sort(key=S.A.key)
    small = [w for w in lw if S.A.lt(w, l)]
    large = [w for w in lw if S.A.lt(l, w)]
    print("P6 Lyndon words of content %s: %d, smaller than l: %d, larger: %d" % (r, len(lw), len(small), len(large)))
    C = R.cartan(t, n)
    O = R.Order(o)
    for tag, w in (("smaller", small[-1] if small else None), ("larger", large[0] if large else None)):
        if w is None:
            continue
        # R33_lib
        try:
            d, info = R.cusp_char_q1(C, n, O, r, w)
            res = "nullity %d" % info["nullity"] if d is None else "NOT DETECTED d(l)=%s" % d.get(w)
        except AssertionError as e:
            res = "assertion: %s" % (str(e)[:80],)
        print("P6-R33 %s non-good Lyndon word %s: %s" % (tag, w, res))
        # 33_lib: replace the word of r
        S2 = L.System(t, n, o)
        S2.lyn[r] = w
        S2.root_of = {ww: rr for rr, ww in S2.lyn.items()}
        try:
            S2.compute_cuspidal(r)
            E6 = S2.cusp[r]
            res = "computed; certificate failures %s" % cert33(S2, E6, w)
        except (AssertionError, ArithmeticError, KeyError, ValueError) as e:
            res = "%s: %s" % (type(e).__name__, str(e)[:100])
        print("P6-33  %s non-good Lyndon word %s: %s" % (tag, w, res))
    # P7: R33 exact checker on a planted q=1 character (call the exact-check part by re-running with a modified
    # null vector is not exposed; instead verify the Serre relation residual directly)
    d, info = R.cusp_char_q1(C, n, O, r, l)
    d7 = dict(d)
    d7[w0] += 1
    bad = 0
    for w in d7:
        for p in range(len(w) - 2):
            t3 = w[p:p + 3]
            for i in set(t3):
                if t3.count(i) == 2:
                    j = [x for x in t3 if x != i][0]
                    if C[i, j] == -1:
                        s = (d7.get(w[:p] + (i, i, j) + w[p + 3:], 0) - 2 * d7.get(w[:p] + (i, j, i) + w[p + 3:], 0)
                             + d7.get(w[:p] + (j, i, i) + w[p + 3:], 0))
                        bad += s != 0
        for p in range(len(w) - 1):
            a, b = w[p], w[p + 1]
            if a != b and C[a, b] == 0:
                bad += d7.get(w, 0) != d7.get(w[:p] + (b, a) + w[p + 2:], 0)
    print("P7 q=1 character with d(%s)+1: violated relations %d (0 would mean undetected)" % (w0, bad))
    print("R33 info for the genuine root:", {k: v for k, v in info.items()})


if __name__ == "__main__":
    main()
