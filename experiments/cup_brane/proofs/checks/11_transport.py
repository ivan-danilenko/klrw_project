"""
The transport formula for the one-step homotopy (11 §4.5, Definition 4.5): for the step k (colour c = c(k)),

    h_k(I) = sum_{j < k, c(j) = c, j not in I}  sum_{F}  eps(I; j, F) (-r_c) kappa_F *
             Z_j * LS_j * W_j * beta_F,

F running over the forests hanging from the SINGLE arc (j, k) (= the forests of the tree terms of the
prefix with mover j, 11 Lemma 4.5' -- called Lemma 4.7, later Lemma 4.5, in earlier versions), kappa_F = prod_p r_p t_{c_p, c(x_p)} eps_p (06 §7.2), and
  LS_j   the psi-word in which the strand of j slides out past all left slots in (j, k),
  W_j    = prod_{y in Same, y not in I, j < y < k} (x_y - x_k), read after LS_j,
  Z_j    = prod_{other s in Same} (x_s - x_k), read at the source,
  beta_F a reduced psi-word (leftmost bubble sort) of the remaining permutation (strand k slides to +j,
         the pairs of F are exchanged); by 11 Lemma 4.5'' this is the klrw basis braid word (01 Def. B.10).
No chain, no shared pair, no exclusion: the longer chains of H, the shared pairs of H+ and the terms of
11 §4.6 (blind repair) are meant to come out of the product LS_j W_j beta_F.  This is 07 Prop. 9.2 without the
restriction to the compatible chains.

    sage -python 11_transport.py check TYPE RANK RED WORD [RED WORD ...]      chain map at every step
    sage -python 11_transport.py compare TYPE RANK RED WORD                   transport - H+ at the last step
    sage -python 11_transport.py local FILE [prefix=FILE]                     division on the sources of FILE
"""
import sys, os, time, json, importlib, itertools
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L6 = importlib.import_module("06_lib")
from formula import perm_sign  # noqa: E402


def forests(S, I, j, k):
    """forests hanging from the single arc (j, k) at the vertex I (pairs a < b, a not in I, b in I, b < k,
    avoiding j and k), with their parents (06_lib._hanging_parents)."""
    pairs = [(a, b) for a, b in L6.pairs_of(S) if b < k and a not in I and b in I and a != j and b != j]
    arcs = [(j, k)]
    found = {(): {}}
    frontier = [()]
    while frontier:
        new = []
        for F in frontier:
            used = {j, k} | {x for p in F for x in p}
            for p in pairs:
                if p in F or p[0] in used or p[1] in used:
                    continue
                Gp = tuple(sorted(F + (p,)))
                if Gp in found:
                    continue
                par = L6._hanging_parents(S, arcs, Gp)
                if par is None:
                    continue
                found[Gp] = par
                new.append(Gp)
        frontier = new
    return found


PERTURB = os.environ.get("TR_PERTURB", "")
WORDMODE = os.environ.get("TR_WORD", "leftmost")      # "random": a random reduced word for beta_F
import random as _random
_RNG = _random.Random(int(os.environ.get("TR_SEED", "1")))      # negative controls: "sign" (forest terms * -1), "W" (W_j at the source)


def transport_row(S, I, k=None):
    k = S.m if k is None else k
    I = frozenset(I)
    if k not in I:
        return {I: S.eI(I)}
    c = S.col(k)
    lab = S.labels(I)
    same = [a for a in range(1, k) if S.col(a) == c]
    out = defaultdict(lambda: S.KLRW.zero())
    # diagonal
    z = S.eI(I)
    for a in same:
        z = z * (S.dot_of(lab, a) - S.dot_of(lab, k))
    out[I] += z
    for j in same:
        if j in I:
            continue
        # LS_j: j passes the left slots in (j, k)
        p = lab.index(j) + 1
        n = sum(1 for y in range(j + 1, k) if y not in I)
        LS, lab1 = S.word_el(lab, tuple(range(p - 1, p - 1 - n, -1)))
        Lam = [y for y in same if y not in I and j < y < k]
        Zj = S.eI(I)
        for s in same:
            if s != j and s not in Lam:
                Zj = Zj * (S.dot_of(lab, s) - S.dot_of(lab, k))
        Wj = S.e(lab1)
        for y in Lam:
            Wj = Wj * (S.dot_of(lab1, y) - S.dot_of(lab1, k))
        if PERTURB == "W":          # read W_j at the source instead of after LS_j (= exclude all hand-overs)
            W0 = S.eI(I)
            for y in Lam:
                W0 = W0 * (S.dot_of(lab, y) - S.dot_of(lab, k))
            head = Zj * W0 * LS
        else:
            head = Zj * LS * Wj
        for F, par in forests(S, I, j, k).items():
            sigma = list(range(1, S.m + 1))
            sigma[k - 1], sigma[j - 1] = j, k
            img = {k: j}
            for a, b in F:
                sigma[a - 1], sigma[b - 1] = b, a
                img[b] = a
            J = frozenset(img.get(x, x) for x in I)
            eps = perm_sign([img.get(x, x) for x in sorted(I)])
            coeff = S.D(eps) * (-S.r(c))
            if PERTURB == "sign" and F:
                coeff = -coeff
            for q, conn in par.items():
                coeff *= S.r(S.col(q[0])) * S.t(S.col(q[0]), S.col(conn))
                if conn in I:
                    coeff *= -1
            tgt = L6.relabelled_state(S, J, tuple(sigma))
            beta, lab2 = S.word_el(lab1, L6.reduced_word(lab1, tgt, _RNG if WORDMODE == "random" else None))
            assert lab2 == tgt
            out[J] += coeff * (head * beta)
    return {J: el for J, el in out.items() if not el.is_zero()}


def check(ct, red, word):
    t0 = time.time()
    S = L6.Setup(ct, red, word)
    res = []
    for k in range(1, S.m + 1):
        cache = {}
        def G(I, k=k, cache=cache):
            if I not in cache:
                cache[I] = transport_row(S, I, k)
            return cache[I]
        res.append(not L6.is_chain_map(S, L6.d_mixed(S, k - 1), G, L6.d_mixed(S, k)))
    from cyclefree import find_cycle
    cyc = find_cycle(S.stack, max_pairs=4) is not None
    print("{}{} red {} word {}: cyclic {}, transport steps OK: {}  [{:.0f}s]".format(
        ct[0], ct[1], red, "".join(map(str, word)), cyc, "".join("Y" if r else "N" for r in res), time.time() - t0), flush=True)


def compare(ct, red, word):
    S = L6.Setup(ct, red, word)
    L6.SHARED = True
    nd = 0
    for I in L6.subsets(S.m):
        if S.m not in I:
            continue
        A = transport_row(S, I)
        B = L6.step_formula_row(S, I)
        for J in set(A) | set(B):
            dif = A.get(J, S.KLRW.zero()) - B.get(J, S.KLRW.zero())
            if not dif.is_zero():
                nd += 1
                for sigma, w, coeff in L6.terms_of(S, I, J, dif):
                    print("   transport - H+ {:>14} -> {:<14} sigma {:<24} len {:2d}  {}".format(
                        L6.fmt_set(I), L6.fmt_set(J), L6.cycles_str(sigma), len(w), coeff.factor()))
    print("components where transport != H+:", nd)


def local(path, prefix=None, word_spec=None):
    """division at the last step with the transport formula, on the sources of a stored differential
    (compared with it), or (word_spec = (ct, red, word)) on every source I containing m (exactness only)."""
    LOC = importlib.import_module("11_local")
    t0 = time.time()
    if word_spec is None:
        data = json.load(open(path))
        ct, red, word = data["cartan_type"], data["red"], tuple(data["word"])
    else:
        ct, red, word = word_spec
        data = {"terms": [[sorted(I), [], [], {}, 0] for I in L6.subsets(len(word)) if len(word) in I]}
        path = "".join(map(str, ct)) + "_W%d_%s (all sources, exactness only)" % (red, "".join(map(str, word)))
    S = L6.Setup(ct, red, word)
    m = S.m
    piece = defaultdict(lambda: defaultdict(lambda: S.KLRW.zero()))
    for src, tgt, sg, mono, cf in data["terms"]:
        if not tgt and not sg:
            piece[frozenset(src)]
            continue
        e = S.D(int(cf))
        for nm, pw in mono.items():
            e *= S.D(nm) ** pw
        piece[frozenset(src)][frozenset(tgt)] += e * S.term_element(frozenset(src), frozenset(tgt), tuple(sg))
    dpre = LOC.extended_prefix(S, prefix) if prefix else None
    hc, dc = {}, {}
    def h(I):
        if I not in hc:
            hc[I] = transport_row(S, I)
        return hc[I]
    def d(I):
        if I not in dc:
            dc[I] = S.d(I) if dpre is None else dpre.get(I, {})
        return dc[I]
    ok = bad = nd = 0
    for I in sorted([I for I in piece if m in I], key=lambda I: (-len(I), sorted(I))):
        z = LOC.poly_of_diag(S, h(I)[I])
        R = defaultdict(lambda: S.KLRW.zero())
        R[I - {m}] += S.Phi(I, m)
        for J, a in d(I).items():
            if m in J:
                for K, g in h(J).items():
                    if m not in K:
                        R[K] += a * g
        for J, g in h(I).items():
            if J == I:
                continue
            for K, b in d(J).items():
                R[K] -= g * b
        for K in sorted(set(K for K in R if not R[K].is_zero()) | set(K for K in piece[I] if m not in K), key=sorted):
            F = LOC.divide_el(S, R[K], z)
            if F is None:
                nd += 1
                print("   NOT DIVISIBLE  {} -> {}".format(L6.fmt_set(I), L6.fmt_set(K)), flush=True)
            elif word_spec is not None:
                ok += 1
            elif (F - piece[I].get(K, S.KLRW.zero())).is_zero():
                ok += 1
            else:
                bad += 1
                print("   differs from N_T  {} -> {}".format(L6.fmt_set(I), L6.fmt_set(K)), flush=True)
    print("RESULT {} [transport]: components equal to N_T {}, different {}, not divisible {}  [{:.0f}s]".format(
        os.path.basename(path), ok, bad, nd, time.time() - t0), flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "checkfile":
        for line in open(sys.argv[2]):
            if line.strip() and not line.startswith("#"):
                t, n, r, w = line.split()[:4]
                try:
                    check([t, int(n)], int(r), tuple(int(c) for c in w))
                except Exception as e:
                    print(t, n, r, w, "ERROR", repr(e), flush=True)
    if mode == "check":
        ct = [sys.argv[2], int(sys.argv[3])]
        for r, w in zip(sys.argv[4::2], sys.argv[5::2]):
            check(ct, int(r), tuple(int(c) for c in w))
    elif mode == "wordtest":
        # transport rows with the leftmost and with random reduced words for beta_F: equal as elements?
        ct = [sys.argv[2], int(sys.argv[3])]
        for r, w in zip(sys.argv[4::2], sys.argv[5::2]):
            S = L6.Setup(ct, int(r), tuple(int(c) for c in w))
            pass
            nd = nt = 0
            for I in L6.subsets(S.m):
                if S.m not in I:
                    continue
                WORDMODE = "leftmost"; A = transport_row(S, I)
                for seed in range(3):
                    WORDMODE = "random"; B = transport_row(S, I)
                    for J in set(A) | set(B):
                        nt += 1
                        if not (A.get(J, S.KLRW.zero()) - B.get(J, S.KLRW.zero())).is_zero():
                            nd += 1
            print("{}{} red {} word {}: transport rows, leftmost vs 3 random reduced words for beta_F: {} of {} components differ".format(ct[0], ct[1], r, w, nd, nt), flush=True)
    elif mode == "compare":
        compare([sys.argv[2], int(sys.argv[3])], int(sys.argv[4]), tuple(int(c) for c in sys.argv[5]))
    elif mode == "exact":
        for r, w in zip(sys.argv[4::2], sys.argv[5::2]):
            local(None, None, ([sys.argv[2], int(sys.argv[3])], int(r), tuple(int(c) for c in w)))
    elif mode == "local":
        pre = [a[7:] for a in sys.argv[3:] if a.startswith("prefix=")]
        local(sys.argv[2], pre[0] if pre else None)
