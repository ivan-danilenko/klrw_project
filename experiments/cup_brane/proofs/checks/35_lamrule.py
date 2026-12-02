"""
35 -- the splitting scalars lambda_V (whole summands, parameters kept; 35_data/idem_CASE_params_0_N.json) against a
monomial rule written from the move d' = d^-1: t -> x (t = state of V, x = source state of U):
    lambda_V = sign * r^{f_t + f_x} * prod over the bigons (pairs p < q of t inverted by d', of different colours with a
               non-trivial Q) of ONE coefficient of Q_{t_p t_q}(y_p, y_q) = t_{ab} y_p + t_{ba} y_q  (u_k for a red pair),
the coefficient of the "moving" strand chosen by
    RULE M: the strand whose t-run is split by d' (its run of t is cut into >= 2 pieces); if both or neither, the strand
            whose x-run is a merge (receives >= 2 pieces); if still undecided: reported as ambiguous.
Reports: lambda a signed monomial?  r-part == r^{f_t+f_x} (per colour: one r_c per pair counted)?  t/u-part == RULE M?
sign statistics.

    sage -python 35_lamrule.py CASE IDEM_PARAMS_JSON
"""
import os
import sys
import json
import importlib
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
X = importlib.import_module("35_lib")
RL = X.RL


def pitilde(R, mv, t, h):
    """pi~(h) = (1/|S_K|) sum_{w in S_t} w(h / e^t_K): the linear extension of the Gysin map pi^t_* to all (not
    necessarily piece-symmetric) h; equals pi^t_* on piece-symmetric h"""
    import itertools
    from math import factorial
    blocks = mv.blocks_s()
    e = mv.eK(t, blocks)
    runs = [list(range(p0, p0 + ln)) for (_, p0, ln) in RL.runs(t) if ln > 1]
    SK = 1
    for Rr in runs:
        for b in Counter(blocks[p] for p in Rr).values():
            SK *= factorial(b)
    tot = R.zero
    for combo in itertools.product(*[itertools.permutations(Rr) for Rr in runs]):
        w = list(range(len(t)))
        for Rr, img in zip(runs, combo):
            for p, q in zip(Rr, img):
                w[p] = q
        tot += R.sub(h / e, tuple(w))
    return tot / SK


def main():
    case, path = sys.argv[1], sys.argv[2]
    F = X.Fam(case, load_parts=False)
    D = json.load(open(path))
    O = X.Ops(case, len(F.state[0]), keep=True)
    R = O.rep
    adj = RL.edges(RL.CT[case])
    stat = Counter()
    signs = Counter()
    bad = []
    for r in D["rows"]:
        U = r["U"]
        x = F.state[U]
        for Vs, s in r["summands"].items():
            if not s["whole"]:
                continue
            V = int(Vs)
            t = F.state[V]
            c0 = [c for c in X.cosets_upto(adj, x, t, 0) if c["delta"] == 0]
            d = c0[0]["d"]
            dp = X.inverse(d)                     # t -> x
            lam = R.F(R.R(s["lam"].replace("^", "**"))) if "/" not in s["lam"] else None
            if lam is None:
                stat["lambda not a polynomial"] += 1
                continue
            num = lam.numerator()
            mons = num.monomials()
            if len(mons) != 1 or lam.denominator() != 1:
                stat["lambda not a monomial"] += 1
                continue
            coeff = num.monomial_coefficient(mons[0])
            mono = mons[0]
            # r part: one r_c per pair in a t-run split into different pieces, per pair in an x-run from different pieces
            rt, rx = RL.run_id(t), RL.run_id(x)
            L = len(t)
            piece = {p: (rt[p], rx[dp[p]]) for p in range(L) if t[p] > 0}
            rpred = R.one
            for p in range(L):
                for q in range(p + 1, L):
                    if t[p] > 0 and t[p] == t[q] and piece[p] != piece[q]:
                        if rt[p] == rt[q]:
                            rpred *= R.r(t[p])
                        if piece[p][1] == piece[q][1]:
                            rpred *= R.r(t[p])
            # split / merge roles
            tpieces = Counter()
            xpieces = Counter()
            for p, (a, b) in piece.items():
                pass
            runs_t_pieces = {}
            runs_x_pieces = {}
            for p, (a, b) in piece.items():
                runs_t_pieces.setdefault(a, set()).add(b)
                runs_x_pieces.setdefault(b, set()).add(a)

            def split(p):
                return t[p] > 0 and len(runs_t_pieces[rt[p]]) > 1

            def merge(p):
                return t[p] > 0 and len(runs_x_pieces[rx[dp[p]]]) > 1
            tpred = R.one
            amb = 0
            for p in range(L):
                for q in range(p + 1, L):
                    if dp[p] < dp[q]:
                        continue
                    a, b = t[p], t[q]
                    if a > 0 and b > 0 and a != b and (a, b) in adj:
                        cp, cq = R.t(a, b), R.t(b, a)
                    elif a > 0 and b < 0 and a == -b:
                        cp, cq = R.u(a), None
                    elif a < 0 and b > 0 and b == -a:
                        cp, cq = None, R.u(b)
                    else:
                        continue
                    if cp is None or cq is None:
                        tpred *= cp if cq is None else cq
                        continue
                    sp, sq = split(p), split(q)
                    if sp != sq:
                        tpred *= cp if sp else cq
                        continue
                    mp, mq = merge(p), merge(q)
                    if mp != mq:
                        tpred *= cp if mp else cq
                        continue
                    amb += 1
            pred = rpred * tpred
            # RULE A (assignment): every bigon assigned to one of its strands lying in a SPLIT run of t, every split run
            # R receiving exactly f_R = #pairs of R in different pieces; value r^{f_t+f_x} sum_A prod coeff * pi_*(prod y)
            fx = sum(1 for p in range(L) for q in range(p + 1, L) if t[p] > 0 and t[p] == t[q] and piece[p] != piece[q]
                     and piece[p][1] == piece[q][1])
            stat["moves with a merge (f_x > 0): %s" % (fx > 0)] += 1
            bigs = []
            for p in range(L):
                for q in range(p + 1, L):
                    if dp[p] < dp[q]:
                        continue
                    a, b = t[p], t[q]
                    if a > 0 and b > 0 and a != b and (a, b) in adj:
                        bigs.append([(p, R.t(a, b)), (q, R.t(b, a))])
                    elif a > 0 and b < 0 and a == -b:
                        bigs.append([(p, R.u(a))])
                    elif a < 0 and b > 0 and b == -a:
                        bigs.append([(q, R.u(b))])
            need = Counter()
            for p in range(L):
                for q in range(p + 1, L):
                    if t[p] > 0 and t[p] == t[q] and rt[p] == rt[q] and piece[p] != piece[q]:
                        need[rt[p]] += 1
            if fx == 0:
                import itertools
                opts = [[(p, c) for (p, c) in bg if split(p)] for bg in bigs]
                val = R.zero
                nA = 0
                for choice in itertools.product(*opts):
                    cnt = Counter(rt[p] for p, _ in choice)
                    if cnt != need:
                        continue
                    nA += 1
                    mono_y = R.one
                    cf = R.one
                    for p, c in choice:
                        mono_y *= R.y[p]
                        cf *= c
                    mv = X.make_move(R, t, x, dp)
                    integ = pitilde(R, mv, t, mono_y)
                    val += cf * integ
                    if True:
                        stat["RULE A: integral of an assigned y-monomial = %s" % integ] += 1
                val *= rpred
                stat["RULE A (pure split): #assignments %d" % nA] += 1
                stat["RULE A (pure split): value == lambda: %s" % (val == lam)] += 1
            if amb:
                stat["RULE M ambiguous at some bigon"] += 1
                # accept if the actual monomial is pred times a product of one coefficient of each ambiguous bigon
                q = R.R(mono) / R.R(pred.numerator())
                stat["  ... ambiguous: actual / determined part is a polynomial: %s" % (q.denominator() == 1)] += 1
                continue
            ok = (R.R(mono) == pred.numerator())
            stat["RULE M: monomial == predicted: %s" % ok] += 1
            signs[str(coeff)] += 1
            if not ok and len(bad) < 8:
                bad.append((U, V, X.fmt(x), X.fmt(t), str(lam), str(pred)))
    for k, v in sorted(stat.items()):
        print("%6d  %s" % (v, k))
    print("signs:", dict(signs))
    for b in bad:
        print("  mismatch:", b)


if __name__ == "__main__":
    main()
