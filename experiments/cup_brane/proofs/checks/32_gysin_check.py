"""
32 -- Lemma 32.C (Gysin formula for the merge into a run), checked with the operators of 32_loc.py (01 Def. A.2).

One run of n strands of colour c, split into consecutive blocks B_1, ..., B_m (sizes k_1..k_m).  w = the bijection that
reverses the order of the blocks and keeps the order inside each block (strand at position p goes to w(p)); a reduced word
is obtained by bubble sort.  Claim: for every h symmetric in each block,
      h . psi_w  =  r_c^{l(w)} * sum_{v in S_n / S_K} v( h / e_K ),     e_K = prod_{p<q, different blocks} (y_p - y_q),
where v runs over the arrangements of the block labels (v(g) = g with the variables of the blocks re-assigned).
Checked as an identity of operators restricted to block-symmetric inputs (components summed over cosets), for all
compositions of n <= 5 (and as a negative control: the wrong block order, i.e. the inverse bijection, must fail when the
composition is not palindromic).

    sage -python 32_gysin_check.py
"""
import os
import sys
import itertools
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
LOC = importlib.import_module("32_loc")
W = importlib.import_module("26_whole")


def bubble_word(w):
    """reduced word (1-based letters, first letter first) of the bijection w (strand at p goes to w[p])"""
    arr = list(range(len(w)))     # arr[q] = strand at position q
    word = []
    changed = True
    while changed:
        changed = False
        for i in range(len(arr) - 1):
            if w[arr[i]] > w[arr[i + 1]]:
                arr[i], arr[i + 1] = arr[i + 1], arr[i]
                word.append(i + 1)
                changed = True
    assert all(w[arr[q]] == q for q in range(len(w)))
    return word


def compositions(n):
    if n == 0:
        yield ()
        return
    for k in range(1, n + 1):
        for rest in compositions(n - k):
            yield (k,) + rest


def main():
    C = W.Case("A3_w2")
    tot = bad = ctl = ctl_det = 0
    for n in range(2, 6):
        Lc = LOC.Loc(C, n, ["r_2"], keep_params=True)
        s = tuple([2] * n)
        for comp in compositions(n):
            if len(comp) < 2:
                continue
            blocks, p = [], 0
            for k in comp:
                blocks.append(list(range(p, p + k)))
                p += k
            # w: reverse the block order
            newpos = {}
            q = 0
            for b in reversed(blocks):
                for p_ in b:
                    newpos[p_] = q
                    q += 1
            w = [newpos[p_] for p_ in range(n)]
            winv = [None] * n
            for p_, q_ in enumerate(w):
                winv[q_] = p_
            y = Lc.y
            eK = Lc.F(1)
            lab = {}
            for i, b in enumerate(blocks):
                for p_ in b:
                    lab[p_] = i
            for a in range(n):
                for b in range(a + 1, n):
                    if lab[a] != lab[b]:
                        eK *= (y[a] - y[b])
            ell = sum(1 for a in range(n) for b in range(a + 1, n) if w[a] > w[b])
            # Gysin as an operator on block-symmetric inputs: sum over arrangements of the labels
            labels = [lab[p_] for p_ in range(n)]
            gys = defaultdict(lambda: Lc.F(0))
            for arr in set(itertools.permutations(labels)):
                slots = defaultdict(list)
                for j, lb in enumerate(arr):
                    slots[lb].append(j)
                it = {lb: iter(v) for lb, v in slots.items()}
                sub = [None] * n
                for p_ in range(n):
                    sub[p_] = next(it[labels[p_]])
                sub = tuple(sub)
                gys[sub] += Lc.sub_apply(1 / eK, sub) * Lc.P["r_2"] ** ell
            gys = Lc.on_symmetric_blocks(dict(gys), blocks) if hasattr(Lc, "on_symmetric_blocks") else dict(gys)
            for ww, is_ctl in ((w, False), (winv, True)):
                op, _ = Lc.word_op(s, bubble_word(ww))
                # restrict to block-symmetric inputs: sum components over sigma o tau, tau in S_K
                red = defaultdict(lambda: Lc.F(0))
                for sg, c in op.items():
                    rep = list(sg)
                    for b in blocks:
                        ims = sorted(sg[p_] for p_ in b)
                        for p_, q_ in zip(b, ims):
                            rep[p_] = q_
                    red[tuple(rep)] += c
                red = {k: v for k, v in red.items() if v}
                gred = defaultdict(lambda: Lc.F(0))
                for sg, c in gys.items():
                    rep = list(sg)
                    for b in blocks:
                        ims = sorted(sg[p_] for p_ in b)
                        for p_, q_ in zip(b, ims):
                            rep[p_] = q_
                    gred[tuple(rep)] += c
                gred = {k: v for k, v in gred.items() if v}
                same = Lc.add(red, gred, -1) == {}
                if not is_ctl:
                    tot += 1
                    bad += (not same)
                    if not same:
                        print("FAIL", comp)
                elif comp != tuple(reversed(comp)):
                    ctl += 1
                    ctl_det += (not same)
    print("Lemma 32.C: %d compositions (n <= 5), failures %d; control (inverse bijection, non-palindromic compositions): "
          "detected %d of %d" % (tot, bad, ctl_det, ctl))


if __name__ == "__main__":
    main()
