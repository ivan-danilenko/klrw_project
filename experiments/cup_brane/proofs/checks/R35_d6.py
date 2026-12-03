"""
R35 -- independent recomputation of front 35 §7 (the cover idempotent of the cup at D_6 w6) with the referee's own code.

  s_c = W6 6 4 3 2 1 5 4 3 2 6 4 3 5 4 6 W6 (no runs), t = W6 2 1 4 6 6 4 3 3 3 2 5 5 4 4 6 W6 (whole state of type 17033).
  (1) own double cosets: [q^0]G_{s_c s_c}, [q^0]G_{s_c t}, [q^0]G_{tt} (with the delta <= 0 cosets listed);
      the delta = 0 coset s_c -> t, its run-minimal d, ncc; the cosets with delta = 2.
  (2) lambda := 1.(b a), b = g_t psi_{d^-1} e, a = e psi_d psi_{w^t} g_t, ALL PARAMETERS KEPT, for three reduced words of d:
      front 35's bubble-sort words (as printed in 35 §7), the referee's right-insertion words, and a random reduced word;
      checks that b a acts as lambda on test polynomials of M_t (so b a = lambda g_t).
  (3) eps = a b / lambda: idempotent on random polynomials of V_{s_c} (parameters 1 and kept); g = e - eps idempotent,
      g eps = 0; controls: lambda -> -lambda; a delta = 2 coset in place of the delta = 0 one.

    sage -python R35_d6.py
"""
import os
import sys
import time
import random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import R35_lib as L  # noqa: E402
import R35_idem as I  # noqa: E402

T0 = time.time()


def log(*a):
    import resource
    print("[%7.1fs]" % (time.time() - T0), *a,
          "{%.2f GB}" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30), flush=True)


def random_reduced_word(d, rnd):
    """a random reduced word of d: repeatedly swap a random adjacent inverted pair (first letter first)"""
    L_ = len(d)
    arr = list(range(L_))       # arr[q] = strand at position q
    word = []
    while True:
        cand = [i for i in range(L_ - 1) if d[arr[i]] > d[arr[i + 1]]]
        if not cand:
            break
        i = rnd.choice(cand)
        arr[i], arr[i + 1] = arr[i + 1], arr[i]
        word.append(i + 1)
    assert len(word) == len(L.inv_pairs(d))
    return word


def main():
    ct = ("D", 6)
    adj = L.dynkin_adj(ct)
    sc = L.parse("W6 6 4 3 2 1 5 4 3 2 6 4 3 5 4 6 W6")
    t = L.parse("W6 2 1 4 6 6 4 3 3 3 2 5 5 4 4 6 W6")
    for nm, (u, v) in [("s_c s_c", (sc, sc)), ("s_c t", (sc, t)), ("t t", (t, t))]:
        q0, cos = I.q0pair(adj, u, v)
        log("[q^0]G_{%s} = %d; cosets with delta <= 0: %s" % (nm, q0, sorted((c["delta"], c["ncc"]) for c in cos)))
    cos = L.double_cosets(adj, sc, t)
    log("cosets s_c -> t: %d; delta histogram %s" % (len(cos), sorted(__import__("collections").Counter(c["delta"] for c in cos).items())[:6]))
    D0 = [c for c in cos if c["delta"] == 0]
    assert len(D0) == 1
    d = D0[0]["d"]
    log("delta = 0 coset: d = %s, ncc = %d, length %d, N_d = %d" % (list(d), D0[0]["ncc"], D0[0]["len"], D0[0]["Nd"]))
    w35 = [4, 5, 7, 8, 9, 10, 12, 13, 3, 4, 6, 9, 11, 2, 3, 5, 8, 10, 4, 7, 6]
    w35inv = [4, 6, 7, 8, 10, 11, 13, 3, 5, 6, 9, 10, 12, 2, 4, 5, 9, 3, 4, 8, 7]
    log("front 35's printed words: psi_d word gives t: %s; = bubble sort of d: %s; psi_{d^-1} word gives s_c: %s; = bubble of d^-1: %s"
        % (L.state_after(sc, w35) == t, w35 == L.word_bubble(d), L.state_after(t, w35inv) == sc,
           w35inv == L.word_bubble(L.inverse(d))))
    wt = L.block_rev(t, d, sc)
    log("w^t word (bubble) %s; front 35 printed psi_5 psi_8 psi_9 psi_12 psi_14 psi_8" % L.word_bubble(wt))
    rnd = random.Random(6)
    dinv = L.inverse(d)
    words = {"35 bubble": (L.word_bubble(d), L.word_bubble(dinv)),
             "right insertion": (L.word_right_insertion(d), L.word_right_insertion(dinv)),
             "random": (random_reduced_word(d, rnd), random_reduced_word(dinv, rnd))}
    for keep in (True, False):
        P = L.Poly(ct, len(sc), keep=keep)
        testsT = L.run_symmetric_tests(P, t, nrand=2, deg=2)
        lams = {}
        for nm, (wd, wdi) in words.items():
            a = P.pushpull(sc, t, d, word=wd)
            b = P.pushpull(t, sc, dinv, word=wdi)
            lam = a(b(P.R(1)))
            okc = P.is_const(lam) is not None
            ok = okc and all(a(b(f)) == lam * f for f in testsT[:4])
            lams[nm] = lam
            log("params %s, words %-16s: lambda = %s   (constant %s; b a = lambda g_t on %d tests: %s)" % (
                "kept" if keep else "1", nm, lam if not keep else lam.factor(), okc, len(testsT[:4]), ok))
        if not keep:
            a = P.pushpull(sc, t, d)
            b = P.pushpull(t, sc, dinv)
            lam = lams["right insertion"]
            fs = [P.R(sum(rnd.randint(-2, 2) * P.y[rnd.choice([p for p in range(len(sc)) if sc[p] > 0])] ** rnd.randint(0, 2)
                          for _ in range(4))) for _ in range(4)] + [P.R(1)]
            fs += [b(f) for f in testsT[:3]]          # h = f.b satisfies h.eps = h: makes the tests see eps
            fs += [fs[0] + fs[-1], fs[1] - 2 * fs[-2]]

            def eps(f, lam=lam):
                return b(a(f)) / lam
            idem = all(eps(eps(f)) == eps(f) for f in fs)
            orth = all(eps(f - eps(f)) == 0 for f in fs)
            log("parameters 1: eps = a b / lambda idempotent on %d random polys of V_{s_c}: %s; (e - eps) eps = 0: %s; "
                "eps != 0 and e - eps != 0 on tests: %s, %s" % (len(fs), idem, orth, any(eps(f) != 0 for f in fs),
                                                                any(f - eps(f) != 0 for f in fs)))
            ctl1 = all(b(a(b(a(f)))) / lam ** 2 == -b(a(f)) / lam for f in fs)
            log("control lambda -> -lambda: still idempotent? %s (detected = %s)" % (ctl1, not ctl1))
            D2 = [c for c in cos if c["delta"] == 2]
            det = 0
            for c in D2:
                a2 = P.pushpull(sc, t, c["d"])
                b2 = P.pushpull(t, sc, L.inverse(c["d"]))
                h = a2(b2(P.R(1)))
                scalar = P.is_const(h) is not None and all(a2(b2(f)) == h * f for f in testsT[:4])
                det += int(not scalar or h == 0)
            log("control delta = 2 cosets in place of the delta = 0 one: b'a' not a non-zero multiple of g_t at %d of %d"
                % (det, len(D2)))
    log("done")


if __name__ == "__main__":
    main()
