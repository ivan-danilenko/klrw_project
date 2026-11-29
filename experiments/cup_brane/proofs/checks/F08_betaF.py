"""
F08 (fixer of R08_11): the hypothesis (D') of 11 Prop. 4.6 -- the word beta_F of 11 Def. 4.5 (leftmost
bubble sort from the state s_1 after the left slide LS_j to s_2 = sigma^{-1} std J) and the klrw basis braid
of the same permutation from s_1 (01 Def. B.10 = klrw.stable_envelopes.braid_from_marked_state, as used in
07 Prop. 9.2 via 07_lab.basis_braid) give the same element of the algebra.

For every vertex I containing the last slot m, every j in Same \\ I and every forest F of the single arc
(j, m) (11_transport.forests, = 11 Def. 4.5 item 3) the two psi-words are multiplied out in klrw from the
idempotent of s_1 and compared as elements.  Every step k is covered by running every prefix w_{<=k} whose
last colour occurs earlier (spectator strands of slots > k sit at the ends and are crossed by neither word;
adding a strand that is not crossed is an injective algebra map).

Counts printed: triples (I, j, F), those with F non-empty, those where the two words are literally equal,
and those where the elements differ (the hypothesis would fail there).

    sage -python F08_betaF.py TYPE RANK RED WORD [RED WORD ...]        (every prefix as last step)
    sage -python F08_betaF.py --last TYPE RANK RED WORD [...]           (last step only)
"""
import sys, os, time, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L6 = importlib.import_module("06_lib")
L7 = importlib.import_module("07_lab")
TR = importlib.import_module("11_transport")


def check_last(ct, red, word):
    S = L6.Setup(ct, red, word)
    m = S.m
    c = S.col(m)
    same = [a for a in range(1, m) if S.col(a) == c]
    n = nF = lit = bad = 0
    for I in L6.subsets(m):
        if m not in I:
            continue
        lab = S.labels(I)
        for j in same:
            if j in I:
                continue
            p = lab.index(j) + 1
            nn = sum(1 for y in range(j + 1, m) if y not in I)
            lab1 = S.word_el(lab, tuple(range(p - 1, p - 1 - nn, -1)))[1]
            for F in TR.forests(S, I, j, m):
                sigma = list(range(1, m + 1))
                sigma[m - 1], sigma[j - 1] = j, m
                img = {m: j}
                for a, b in F:
                    sigma[a - 1], sigma[b - 1] = b, a
                    img[b] = a
                J = frozenset(img.get(x, x) for x in I)
                tgt = L6.relabelled_state(S, J, tuple(sigma))
                w1 = L6.reduced_word(lab1, tgt)                    # 11 Def. 4.5: leftmost bubble sort
                w2 = L7.basis_braid(list(lab1), list(tgt))        # klrw basis braid (07 Prop. 9.2)
                n += 1
                nF += bool(F)
                if tuple(w1) == tuple(w2):
                    lit += 1
                    continue
                e1, t1 = S.word_el(lab1, w1)
                e2, t2 = S.word_el(lab1, w2)
                assert t1 == t2 == tgt
                if not (e1 - e2).is_zero():
                    bad += 1
                    print("   DIFFERENT  I={} j={} F={}".format(L6.fmt_set(I), j, F), flush=True)
    return n, nF, lit, bad


def run(ct, red, word, every=True):
    t0 = time.time()
    tot = [0, 0, 0, 0]
    steps = []
    for k in range(1, len(word) + 1):
        if not every and k < len(word):
            continue
        if word[k - 1] not in word[:k - 1]:
            continue
        r = check_last(ct, red, word[:k])
        steps.append(k)
        tot = [a + b for a, b in zip(tot, r)]
    print("RESULT {}{} red {} word {} steps {}: (I,j,F) {}, with F non-empty {}, words literally equal {}, "
          "elements different {}  [{:.0f}s]".format(ct[0], ct[1], red, "".join(map(str, word)),
                                                     ",".join(map(str, steps)), *tot, time.time() - t0), flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    every = True
    if args and args[0] == "--last":
        every = False
        args = args[1:]
    ct = [args[0], int(args[1])]
    for r, w in zip(args[2::2], args[3::2]):
        run(ct, int(r), tuple(int(x) for x in w), every)
