"""
F18 -- (star) for (M2) words with prefix pairs, via the factorisation  G(u) = diag(G'x1, 1xG') . Gamma_H
(18 Prop. 3.0(b), post-referee).  For a one-twin (M2) word u = u'.n:
  (0) sanity: 06 Thm 6.2 for my implementation of Def. 6.2:  d_Phi G = G d  at every source;
  (1) my h_H (hanging rooted forests, the (M2), N = 1 case of 06 Conjecture H) = 06_lib.step_formula_row (06's own
      implementation of Conjecture H) at every source of C_R;
  (2) G(u) = E . Gamma_H at every source (E = 06 Def. 6.2 with the prefix pairs only, extended by the spectator n;
      Gamma_H = (zeta on C_R, 1 on C_L, h_H); first E, then Gamma_H);
  (3) (star) Phi_n = zeta F + h d_L - d_R h  for h = h_H;
  controls: h = -r_c E^ alone (forest terms dropped), and h_H with the sign eps_p of every forest term flipped:
  (2) and (3) must fail whenever the word has a prefix pair linked to the arc (a, n).

    sage -python F18_factor.py TYPE RANK RED WORD [WORD ...]
    sage -python F18_factor.py random TYPE RANK MAXLEN COUNT SEED
"""
import sys, os, random, itertools
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from F18_lib import One, log, parse_word, L6  # noqa


def run(t, n, red, word):
    O = One([t, n], red, word)
    w = "".join(map(str, word))
    if not O.M2 or O.a is None:
        log(w, "not (M2) with one twin at the top: skipped"); return
    S, m, a = O.S, O.m, O.a
    pairs_all = O.pp + [(a, m)]
    G = O.G_def62(pairs_all)
    E = O.G_def62(O.pp)
    hH = O.h_H()
    # (0) sanity
    bad0 = sum(1 for I in O.V if O.add((1, O.comp(S.dPhi, G, I)), (-1, O.comp(G, O.d, I))))
    # (1) compare with 06's implementation of Conjecture H
    bad1 = 0
    for I in O.CR:
        row06 = L6.step_formula_row(S, I)
        row06 = O.add((1, row06), (-1, O.at_source(I, O.zeta(I), {I: S.eI(I)})))
        bad1 += bool(O.add((1, row06), (-1, hH(I))))

    def Gam(h):
        def g(I):
            I = frozenset(I)
            if m not in I:
                return {I: S.eI(I)}
            return O.add((1, O.at_source(I, O.zeta(I), {I: S.eI(I)})), (1, h(I)))
        return g
    bad2 = sum(1 for I in O.V if O.add((1, G(I)), (-1, O.comp(E, Gam(hH), I))))
    bad3 = len(O.star_defect(hH))
    # controls
    hF1 = O.h_F1()
    c2 = sum(1 for I in O.V if O.add((1, G(I)), (-1, O.comp(E, Gam(hF1), I))))
    c3 = len(O.star_defect(hF1))

    def h_flip(I):
        """h_H with every forest term (F'' non-empty) sign-flipped"""
        return O.add((1, hF1(I)), (-1, O.add((1, hH(I)), (-1, hF1(I)))))
    c4 = len(O.star_defect(h_flip))
    linked = [p for p in O.pp if p[0] < a < p[1] and O.adj(O.col(p[0]), O.c)]
    log("%s (%s%d red %d) prefix pairs %s, linked to (a,n): %s | Thm6.2 fails %d; h_H vs 06 %d/%d; "
        "G = E.Gamma_H fails %d/%d; (star) h_H fails %d/%d | controls: -r E^ only: factor %d, star %d; "
        "forest signs flipped: star %d"
        % (w, t, n, red, O.pp, linked, bad0, bad1, len(O.CR), bad2, len(O.V), bad3, len(O.CR), c2, c3, c4))


def random_words(t, n, maxlen, count, seed):
    """random (M2) words with a twin at the last slot and at least one prefix pair"""
    rng = random.Random(seed)
    out = set()
    tries = 0
    while len(out) < count and tries < 100000:
        tries += 1
        L = rng.randint(4, maxlen)
        w = [rng.randint(1, n) for _ in range(L)]
        cnt = Counter(w)
        if max(cnt.values()) > 2 or cnt[w[-1]] != 2:
            continue
        if not any(v == 2 for c, v in cnt.items() if c != w[-1]):
            continue
        out.add((tuple(w), rng.randint(1, n)))
    return sorted(out)


if __name__ == "__main__":
    if sys.argv[1] == "random":
        t, n, maxlen, count, seed = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
        for w, red in random_words(t, n, maxlen, count, seed):
            run(t, n, red, w)
    else:
        t, n, red = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
        for w in sys.argv[4:]:
            run(t, n, red, parse_word(w))
