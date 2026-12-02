"""
R32 -- Rule 32.8 recomputed with the referee's own code and compared with the relation spaces D(T) of the referee of 31
(R31_data/rel_CASE.json.gz, computed from R26b's klrw products, canonical normalisation; read-only).

For every COVERED type T (whole, all neighbours whole):
  * Id_U := r^{f_T+f_U} pi^s_*(E_TU / e^U_K) for inversion-free moves (closed formula), and
          := identity component of the operator of Phi_TU Phi_UT (own operators) for moves with same-colour inversions;
  * the vectors (Id_U(p_1), ..., Id_U(p_m)) at m = |N(T)| + 8 random integer points (exact over Q; points redrawn at poles);
  * rank r_id of these vectors, and dim B_2(T,T) by Lemma 32.0 (#runs + #{self double cosets with delta = 2}, own code);
    CERTIFICATE: r_id == dim B_2(T,T)  (then the 2-cycles span B_2(T,T), Id is injective on it, and D(T) = kernel);
  * D_rule(T) := kernel  vs  D_R31(T):  equal as subspaces of Q^{N(T)}?
Negative controls (at every type where they apply): (n1) one Id_U multiplied by -1 (U chosen in the support of D(T));
(n2) for an inversion arrow, the closed formula used although it does not apply.
With --wholeall: also the whole types with complement neighbours: there the 2-cycles through complements are read from
R26b's products (operators of stored elements), and only the rank test (injectivity of Id on B_2(T,T)) is made.

    sage -python R32_rule.py CASE [--types a:b] [--wholeall] [--sample K]
"""
import os
import sys
import time
import random
import pickle
from collections import Counter, defaultdict
from fractions import Fraction
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R32_lib as L  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def rank_and_kernel(cols):
    """cols: list of column vectors (lists of Fractions), one per neighbour. Returns rank and a basis of
    {mu : sum_U mu_U col_U = 0} (list of dicts index -> Fraction)."""
    from sage.all import matrix, QQ
    if not cols:
        return 0, []
    M = matrix(QQ, [list(c) for c in cols]).transpose()     # rows = points, columns = neighbours
    K = M.right_kernel().basis()
    return M.rank(), [{i: Fraction(int(v[i].numerator()), int(v[i].denominator())) for i in range(len(v)) if v[i]} for v in K]


def same_space(A, B, n):
    from sage.all import matrix, QQ
    def mat(X):
        return matrix(QQ, [[QQ(x.get(i, 0)) for i in range(n)] for x in X]) if X else matrix(QQ, 0, n)
    a, b = mat(A), mat(B)
    if a.rank() != b.rank():
        return False
    if a.nrows() == 0:
        return True
    return a.stack(b).rank() == a.rank()


def lemma320(adj, s):
    cos = L.double_cosets(adj, s, s)
    nid = sum(1 for c in cos if c["delta"] == 0)
    n2 = sum(1 for c in cos if c["delta"] == 2)
    return len(L.runs(s)) + n2, nid, min(c["delta"] for c in cos if c["delta"] != 0) if len(cos) > 1 else None


def main():
    case = sys.argv[1]
    P0, whole = L.load_case(case)
    st = [L.parse_state(x) for x in P0["states"]]
    arrows = sorted(tuple(a) for a in P0["arrows"])
    aset = set(arrows)
    nb = defaultdict(list)
    for (a, b) in arrows:
        if (b, a) in aset:
            nb[a].append(b)
    rel = L.jload(os.path.join(HERE, "R31_data", "rel_%s.json.gz" % case))
    types = [T for T in range(len(st)) if whole[T]]
    covered = [T for T in types if all(whole[U] for U in nb[T])]
    log("%s: %d types, %d whole, %d covered (whole with all neighbours whole)" % (case, len(st), len(types), len(covered)))
    wholeall = "--wholeall" in sys.argv
    todo = types if wholeall else covered
    if "--types" in sys.argv:
        a, b = sys.argv[sys.argv.index("--types") + 1].split(":")
        todo = [T for T in todo if int(a) <= T < int(b)]
    if "--sample" in sys.argv:
        K = int(sys.argv[sys.argv.index("--sample") + 1])
        todo = sorted(random.Random(3232).sample(todo, min(K, len(todo))))
    R = L.Rep(case, len(st[0]), keep=False)
    gop = {}

    def G(X):
        if X not in gop:
            gop[X] = R.from_json(st[X], P0["g_json"][X])
        return gop[X]
    phic = {}

    def Phi(T, U, M):
        if (T, U) not in phic:
            opd, _ = R.word(st[T], L.bubble(M.d))
            opw, _ = R.word(st[U], L.bubble(M.wU))
            phic[(T, U)] = R.comp(R.comp(G(T), opd), R.comp(opw, G(U)))
            if len(phic) > 4000:
                phic.clear()
        return phic[(T, U)]
    prods = {}
    DN = PN = None
    if wholeall:
        want = set((T, U, T) for T in todo for U in nb[T] if not whole[U])
        pref, nch = L.R26B[case]
        for ch in range(nch):
            z = pickle.load(open(os.path.join(L.SCRATCH, "R26b_full", "%s_chunk_%03d_of_%03d.pkl" % (pref, ch, nch)), "rb"))
            PN = z["PN"]
            for k in want & set(z["res"]):
                prods[k] = z["res"][k]
            del z
        from alg import Alg
        A = Alg(list(L.CT[case]), L.state_text(st[0]))
        DN = [str(g) for g in A.D.gens() if str(g).startswith("x_")]
        log("loaded %d 2-cycles through complements" % len(prods))
    stat = Counter()
    ctrl = Counter()
    fails = []
    rnd = random.Random(32)
    for T in todo:
        s = st[T]
        Us = sorted(nb[T])
        n = len(Us)
        dimB2, nid, mind = lemma320(R.adj, s)
        assert nid == 1
        ids = []
        wrong = {}
        ninv = 0
        for U in Us:
            if whole[U]:
                M = L.Move(R, s, st[U])
                assert M.ok
                if not M.ncc:
                    ids.append(M.id_formula())
                else:
                    ninv += 1
                    MU = L.Move(R, st[U], s)
                    cyc = R.sym(R.comp(Phi(T, U, M), Phi(U, T, MU)), s)
                    ids.append(cyc.get(R.ident, R.zero))
                    # (n2) the closed formula applied although d has inversions: compute it with the same-colour
                    # inversions ignored in E (as LR would be written)
                    wrong[len(ids) - 1] = None
            else:
                op = R.sym(R.from_r26b(s, prods[(T, U, T)], DN, PN), s)
                ids.append(op.get(R.ident, R.zero))
        # evaluation points
        m = n + 8
        pts = []
        while len(pts) < m:
            p = [rnd.randint(-10 ** 6, 10 ** 6) for _ in range(len(s))]
            if all(f.denominator()(p) != 0 for f in ids):
                pts.append(p)
        cols = []
        for f in ids:
            num, den = f.numerator(), f.denominator()
            cols.append([Fraction(int(num(p))) / Fraction(int(den(p))) if f else Fraction(0) for p in pts])
        rid, ker = rank_and_kernel(cols)
        cert = (rid == dimB2)
        cov = all(whole[U] for U in Us)
        tag = "covered" if cov else "complement neighbours"
        stat["%s: certificate rank(Id) = dim B_2(T,T) (Lemma 32.0) %s" % (tag, "holds" if cert else "FAILS")] += 1
        key = "%d,%d" % (T, T)
        r31 = rel["rel"].get(key, [])
        mids = rel["mids"].get(key, [])
        assert sorted(mids) == Us or (not mids and not Us), (T, mids, Us)
        D31 = [{Us.index(int(u)): Fraction(c) for u, c in row} for row in r31]
        stat["%s: rank(Id) = |N(T)| - dim D_R31(T)" % tag if rid == n - len(D31) else "%s: rank(Id) != |N(T)| - dim D_R31" % tag] += 1
        if not cov:
            continue
        eq = same_space(ker, D31, n)
        stat["covered: D_rule(T) = D_R31(T)" if eq else "covered: D_rule(T) != D_R31(T)"] += 1
        stat["covered types with inversion arrows" if ninv else "covered types without inversion arrows"] += 1
        if not eq and len(fails) < 5:
            fails.append((T, ker, D31))
        # (n1) one Id_U times -1, U in the support of D(T)
        supp = sorted(set(i for row in D31 for i in row))
        if supp:
            i = supp[0]
            cols2 = list(cols)
            cols2[i] = [-x for x in cols2[i]]
            _, k2 = rank_and_kernel(cols2)
            ctrl["(n1) sign of one 2-cycle flipped: " + ("detected" if not same_space(k2, D31, n) else "NOT detected")] += 1
        # (n2) inversion arrow with the closed formula (computed with s_U, ignoring that d has inversions)
        for i in wrong:
            U = Us[i]
            M = L.Move(R, s, st[U])
            Rw = R
            E = Rw.one
            for p in range(len(s)):
                for q in range(p + 1, len(s)):
                    if M.d[p] > M.d[q] and not (s[p] > 0 and s[p] == s[q]):
                        E *= Rw.Q(s[p], s[q], Rw.y[p] if s[p] > 0 else None, Rw.y[q] if s[q] > 0 else None)
            eU = Rw.one
            for p in range(len(s)):
                for q in range(p + 1, len(s)):
                    if s[p] > 0 and s[p] == s[q] and M.piece[p][1] == M.piece[q][1] and M.piece[p] != M.piece[q]:
                        eU *= (Rw.y[p] - Rw.y[q]) if M.d[p] < M.d[q] else (Rw.y[q] - Rw.y[p])
            out = M.push(s, M.blocks_s(), {R.ident: E / eU})
            wf = sum(out.values(), R.zero)
            if not wf or any(wf.denominator()(p) == 0 for p in pts):
                ctrl["(n2) closed formula at an inversion arrow: zero or pole, skipped"] += 1
                continue
            cols2 = list(cols)
            cols2[i] = [Fraction(int(wf.numerator()(p))) / Fraction(int(wf.denominator()(p))) for p in pts]
            _, k2 = rank_and_kernel(cols2)
            ctrl["(n2) closed formula at an inversion arrow: " + ("detected" if not same_space(k2, D31, n) else "NOT detected")] += 1
            break
    log("RESULT %s:" % case)
    for k, v in sorted(stat.items()):
        log("   %s: %d" % (k, v))
    for k, v in sorted(ctrl.items()):
        log("   control %s: %d" % (k, v))
    for f in fails:
        log("   mismatch", f)


if __name__ == "__main__":
    main()
