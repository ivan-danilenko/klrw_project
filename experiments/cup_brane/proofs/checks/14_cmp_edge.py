"""
14: compare the division edge R (14_rdiv, innermost free linker) of the right stack K'.p with 12's G_BC (the
components b' -> c of the sigma-generator), term by term: (source states, target states, strand bijection) and
|coefficient| / mu, signs ignored.

    python3 14_cmp_edge.py TYPE RANK NODE STEP
"""
import os, sys, importlib, random
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
O14 = importlib.import_module("14_onestack")
RD = importlib.import_module("14_rdiv")
WD = importlib.import_module("14_words")
L = importlib.import_module("12_lib")
SG = importlib.import_module("12_sigma")


def key_of_onestack(O, word_elems, I, K, b):
    S = O.S
    lab = list(S.labels(I))
    for letter in b.word():
        lab[letter - 1], lab[letter] = lab[letter], lab[letter - 1]
    sig = {a: t for a, t in zip(lab, S.labels(K)) if a != "W"}
    el = lambda s: word_elems[s - 1]
    src = tuple(sorted((el(s), "u" if s in I else "d") for s in range(1, S.m + 1)))
    tgt = tuple(sorted((el(s), "u" if s in K else "d") for s in range(1, S.m + 1)))
    bij = tuple(sorted((el(s), el(sig[s])) for s in range(1, S.m + 1) if sig[s] != s))
    return (src, tgt, bij)


def run(t, rank, node, stepno):
    P, steps = WD.step_words(t, rank, node)
    r = steps[stepno]
    word = [int(ch) for ch in r["rword"]]
    O = O14.OneStack([t, rank], r["kR"], word)
    Rd = RD.Rdiv(O)
    mine = {}
    for I in O.CL():
        q, bad = Rd.R(I)
        assert not bad
        for K, el in q.items():
            for b, cf in el:
                mine[key_of_onestack(O, r["right"], I, K, b)] = cf
    ctx = L.Ctx(P)
    J, p = P.adjacent_steps()[stepno]
    step = L.StepData(ctx, J, p)
    sg = SG.SigmaGen(step, random.Random(1))
    T = step.T
    theirs = {}
    mu = None
    for U in step.S.vertices():
        if p not in U or any(q in U for q in step.J):     # p in BL, X elements at A (the X block is a spectator)
            continue
        for U2, x in sg.G(U).items():
            if p not in U2:
                continue
            for b, cf in x:
                sigma = L.term_sigma(step.S, U, T, U2, b)
                src = tuple(sorted((q, "u" if (q in U and q != p) else "d") for q in r["right"]))
                tgt = tuple(sorted((q, "u" if q in U2 else "d") for q in r["right"]))
                bij = tuple(sorted((q, sigma[q]) for q in r["right"] if sigma[q] != q))
                theirs[(src, tgt, bij)] = cf
                if not bij and all(s_ == "d" for q_, s_ in src) and all(s_ == "d" for q_, s_ in tgt if q_ != p):
                    mu = cf
    D = O.S.D
    ratio_ok, diffs = 0, []
    for k in set(mine) | set(theirs):
        a, b2 = mine.get(k), theirs.get(k)
        if a is None or b2 is None:
            diffs.append((k, a, b2))
            continue
        if D(str(b2)) in (D(str(mu)) * a, -D(str(mu)) * a):
            ratio_ok += 1
        else:
            diffs.append((k, a, b2))
    print("%s%d w%d step %d (right stack %s): mu = %s; terms: division %d, 12 %d; equal up to sign after x mu: %d; differing %d"
          % (t, rank, node, stepno, r["rword"], mu, len(mine), len(theirs), ratio_ok, len(diffs)))
    for k, a, b2 in diffs[:6]:
        print("   ", k[2], "src", [s for s in k[0]], "division:", a, " 12:", b2)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
