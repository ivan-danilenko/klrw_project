"""
38 -- tests for statement (b) (the push-pull arrow Phi_TU = g_T psi_d psi_{w^U} g_U between whole types).

For arrow pairs (T, U) of whole types (stored states, idempotents and canonical arrows of the part files, read-only via
R32_lib.load_case), with d the run-minimal representative of the delta = 1 coset (R32_lib.Move), on M_{s_T}:
  (B1) coefficient of the class [d] of Phi_TU = r^{f_U} top(d)/e_K, non-zero  [38 Lemma 38.1(a); inversions allowed];
  (B2) Phi_TU with a second reduced word of d (R32_lib.other_reduced_word) = Phi_TU   [38 Prop. 38.8];
  (B3) stored canonical arrow = lambda Phi_TU: lambda (expected 1, 32 Finding 32.3);
  (B4) x_0 := w^U o d; g_T psi_{canon(x_0)} g_U = Phi_TU, with canon = klrw's canonical reduced word (26_koszul.canon_word,
       re-implemented here: strand j added at the right end and moved left past the earlier strands with larger target);
  (B5) with --lower: every colour-preserving bijection x with l(x) < l(d) + f_U, deg psi_x <= m (arrow degree) and the
       right parity, and every dot monomial beta of degree (m - deg psi_x)/2 on the left state: is g_T x^beta psi_x g_U
       zero?  ("x_0 has the fewest crossings among the basis elements with a non-zero sandwich".)  Small cases only.

    sage -python 38_test_b.py CASE [--max N] [--seed S] [--keep] [--inv-only] [--lower]
"""
import os
import sys
import time
import random
import itertools
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R32_lib as L  # noqa: E402
import importlib  # noqa: E402
M = importlib.import_module("38_lib")
TA = importlib.import_module("38_test_a")

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def canon_word(w):
    """klrw canonical reduced word (26_koszul.canon_word) of the bijection w (0-based, strand p -> w[p]); 1-based letters"""
    pi = [x + 1 for x in w]
    out = []
    for j in range(1, len(pi) + 1):
        m = sum(1 for i in range(1, j) if pi[i - 1] > pi[j - 1])
        out += list(range(j - 1, j - 1 - m, -1))
    return out


def main():
    case = sys.argv[1]
    mx = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else None
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 38
    keep = "--keep" in sys.argv
    P0, whole = L.load_case(case)
    st = [L.parse_state(x) for x in P0["states"]]
    R = L.Rep(case, len(st[0]), keep=keep)
    arrows = [tuple(a) for a in P0["arrows"] if whole[a[0]] and whole[a[1]]]
    if "--inv-only" in sys.argv:
        arrows = [a for a in arrows if L.Move(R, st[a[0]], st[a[1]]).ncc]
    if mx and mx < len(arrows):
        arrows = sorted(random.Random(seed).sample(arrows, mx))
    log("%s: %d arrows between whole types (seed %d, parameters %s)" % (case, len(arrows), seed, "kept" if keep else "1"))
    G = {}

    def g(T):
        if T not in G:
            G[T] = R.from_json(st[T], P0["g_json"][T])
        return G[T]
    c = Counter()
    for (T, U) in arrows:
        s, t = st[T], st[U]
        Mv = L.Move(R, s, t)
        if not Mv.ok:
            c["arrow without a unique delta = 1 coset (skipped)"] += 1
            continue
        d = tuple(Mv.d)
        tag = "inversion" if Mv.ncc else "inversion-free"
        c["%s arrows" % tag] += 1
        opd, _ = R.word(s, L.bubble(d))
        opw, _ = R.word(t, L.bubble(Mv.wU))
        phi = R.sym(R.comp(R.comp(g(T), opd), R.comp(opw, g(U))), s)
        # (B1)
        form = TA.rpow_f(R, s, t, d) * M.top_coefficient(R, s, d) / TA.eK_target(R, t, d, s)
        ok1 = phi.get(d, R.zero) == form and form != 0
        c["(B1) %s: coefficient of [d] = r^f top(d)/e_K != 0: %s" % (tag, "yes" if ok1 else "NO")] += 1
        # (B2)
        w2 = L.other_reduced_word(list(d))
        if w2 != L.bubble(d):
            op2, _ = R.word(s, w2)
            phi2 = R.sym(R.comp(R.comp(g(T), op2), R.comp(opw, g(U))), s)
            c["(B2) %s: second reduced word of d gives the same Phi: %s" % (tag, "yes" if R.equal(phi, phi2) else "NO")] += 1
        else:
            c["(B2) %s: second word equal to the first (no test)" % tag] += 1
        # (B3)
        alpha = R.sym(R.from_json(s, P0["arrow_json"]["%d->%d" % (T, U)]), s)
        lam = R.ratio_const(alpha, phi)
        c["(B3) %s: stored arrow = lambda Phi, lambda = %s" % (tag, lam)] += 1
        # (B4)
        x0 = tuple(Mv.wU[d[p]] for p in range(len(s)))
        opx, tt = R.word(s, canon_word(x0))
        assert tt == t
        phic = R.sym(R.comp(R.comp(g(T), opx), g(U)), s)
        c["(B4) %s: g_T psi_canon(x_0) g_U = Phi: %s" % (tag, "yes" if R.equal(phic, phi) else
                                                        ("ratio %s" % R.ratio_const(phic, phi)))] += 1
        # (B5)
        if "--lower" in sys.argv:
            m = L.deg_perm(R.adj, s, list(x0))
            lx0 = len(canon_word(x0))
            found = False
            dots = [p for p in range(len(s)) if s[p] > 0]
            for x in L.all_bijections(s, t):
                lx = sum(1 for p in range(len(s)) for q in range(p + 1, len(s)) if x[p] > x[q])
                if lx >= lx0:
                    continue
                dg = L.deg_perm(R.adj, s, x)
                if dg > m or (m - dg) % 2:
                    continue
                k = (m - dg) // 2
                opx, _ = R.word(s, canon_word(x))
                for combo in itertools.combinations_with_replacement(dots, k):
                    mono = R.one
                    for p in combo:
                        mono *= R.y[p]
                    z = R.sym(R.comp(R.comp(g(T), R.comp({R.ident: mono}, opx)), g(U)), s)
                    if z:
                        found = True
                        break
                if found:
                    break
            c["(B5) %s: a basis element with fewer crossings than x_0 has a non-zero sandwich: %s" % (
                tag, "YES" if found else "no")] += 1
    log("RESULT %s" % case)
    for k, v in sorted(c.items()):
        log("   %s: %d" % (k, v))


if __name__ == "__main__":
    main()
