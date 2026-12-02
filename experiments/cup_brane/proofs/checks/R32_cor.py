"""
R32 -- Cor. 32.5 / 32.6 of 32, checked with parameters kept (sl_4 omega_2, D_4 omega_1), own code:
  (i)  every inversion-free arrow with f_U = 0 (no merge): the operator of Phi_TU Phi_UT on M_s is multiplication by
       r^{f_T} pi^s_*(E_TU) (no other component), a linear form in the run sums;
  (ii) the divided-difference form when ONE strand leaves a run R of length k and is the only strand with crossings of
       non-zero degree: (prod t_i) e_1(R) + sum_i t'_i z_i prod_{l != i} t_l, sign + (left end) / (-1)^{k-1} (right end);
  (iii) Cor. 32.6: two singletons a < b merged, nothing else split or merged: Id = r_c E/(y_a - y_b) and a non-zero
       component on the transposition (a b);
  (iv) the three examples quoted in 32 §3 (sl_4 omega_2).

    sage -python R32_cor.py CASE
"""
import os
import sys
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R32_lib as L  # noqa: E402


def main():
    case = sys.argv[1]
    P0, whole = L.load_case(case)
    st = [L.parse_state(x) for x in P0["states"]]
    aset = set(tuple(a) for a in P0["arrows"])
    R = L.Rep(case, len(st[0]), keep=True)
    y = R.y
    gop = {}

    def G(X):
        if X not in gop:
            gop[X] = R.from_json(st[X], P0["g_json"][X])
        return gop[X]

    def Phi(X, Y, M):
        opd, _ = R.word(st[X], L.bubble(M.d))
        opw, _ = R.word(st[Y], L.bubble(M.wU))
        return R.comp(R.comp(G(X), opd), R.comp(opw, G(Y)))
    c = Counter()
    for (T, U) in sorted(aset):
        if not (whole[T] and whole[U]) or (U, T) not in aset:
            continue
        s, t = st[T], st[U]
        M = L.Move(R, s, t)
        if M.ncc:
            continue
        cyc = None
        if M.fU == 0:
            cyc = R.sym(R.comp(Phi(T, U, M), Phi(U, T, L.Move(R, t, s))), s)
            F = M.id_formula()
            ok = (set(cyc) <= {R.ident}) and cyc.get(R.ident, R.zero) == F
            lin = (F == 0) or (F.denominator().is_constant() and F.numerator().degree() <= 1 + 0)
            c["(i) f_U = 0: 2-cycle = multiplication by r^fT pi_*(E) %s" % ("yes" if ok else "NO")] += 1
            # (ii) one strand leaves a run and is the only strand with essential crossings
            Lg = len(s)
            movers = set()
            for p in range(Lg):
                for q in range(p + 1, Lg):
                    if M.d[p] > M.d[q] and L.cross_deg(R.adj, s[p], s[q]) != 0:
                        movers.add((p, q))
            rid = L.run_id(s)
            if M.fT and movers:
                cand = set.intersection(*[set(pq) for pq in movers])
                for p in cand:
                    R0 = rid[p]
                    run = [q for q in range(Lg) if s[q] > 0 and rid.get(q) == R0]
                    k = len(run)
                    if k < 2 or M.piece[p] == M.piece[[q for q in run if q != p][0]]:
                        continue
                    if not all(M.piece[q] == M.piece[[q2 for q2 in run if q2 != p][0]] for q in run if q != p):
                        continue
                    # P(x) = prod over crossings of p with z of the bigon as a function of p's variable
                    tt, rest = R.one, []
                    lin_terms = []
                    for (a, b) in movers:
                        z = b if a == p else a
                        Qx = R.Q(s[min(p, z)], s[max(p, z)], y[min(p, z)] if s[min(p, z)] > 0 else None,
                                 y[max(p, z)] if s[max(p, z)] > 0 else None)
                        lin_terms.append(Qx)
                    # coefficients: Q = t_i x + t'_i z_i (t'_i z_i = Q at x = 0)
                    ti = [Q.numerator().derivative(R.R.gen(p)) / Q.denominator() for Q in lin_terms]
                    tz = [Q.numerator().subs({R.R.gen(p): 0}) / Q.denominator() for Q in lin_terms]
                    prod_t = R.one
                    for a in ti:
                        prod_t *= a
                    e1 = sum((y[q] for q in run), R.zero)
                    second = R.zero
                    for i in range(len(ti)):
                        term = R.F(tz[i])
                        for l in range(len(ti)):
                            if l != i:
                                term *= ti[l]
                        second += term
                    sign = 1 if p == min(run) else ((-1) ** (k - 1) if p == max(run) else None)
                    rp = R.r(s[p]) ** (k - 1)
                    pred = sign * rp * (prod_t * e1 + second)
                    c["(ii) divided-difference form (k=%d, %s end): %s" % (
                        k, "left" if p == min(run) else "right", "yes" if pred == F else "NO")] += 1
        if M.fT == 0 and M.fU == 1:
            cyc = R.sym(R.comp(Phi(T, U, M), Phi(U, T, L.Move(R, t, s))), s)
            idc = cyc.get(R.ident, R.zero)
            pair = [(p, q) for p in range(len(s)) for q in range(p + 1, len(s))
                    if s[p] > 0 and s[p] == s[q] and M.piece[p][1] == M.piece[q][1] and M.piece[p] != M.piece[q]]
            (a, b), = pair
            pred = R.r(s[a]) * M.E() / (y[a] - y[b])
            sw = list(range(len(s)))
            sw[a], sw[b] = b, a
            has = tuple(sw) in cyc
            c["(iii) Cor 32.6 merge of two singletons: Id %s, (a b)-component %s" % (
                "= r E/(y_a-y_b)" if idc == pred else "WRONG", "non-zero" if has else "ABSENT")] += 1
    for k, v in sorted(c.items()):
        print("   %s: %d" % (k, v))
    if case == "A3_w2":
        for (sT, sU) in (("W2 W2 1 2 2 3", "W2 2 W2 1 2 3"), ("W2 W2 2 2 1 3", "2 W2 W2 2 1 3"), ("1 2 2 W2 W2 3", "1 2 W2 W2 2 3")):
            T = [i for i, x in enumerate(st) if L.state_text(x) == sT]
            U = [i for i, x in enumerate(st) if L.state_text(x) == sU]
            if not T or not U:
                print("   example %s -> %s: state not stored" % (sT, sU))
                continue
            M = L.Move(R, st[T[0]], st[U[0]])
            print("   example types %d -> %d (%s -> %s): Id = %s" % (T[0], U[0], sT, sU, M.id_formula().factor()))


if __name__ == "__main__":
    main()
