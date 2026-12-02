"""
35 -- step 4: complement idempotents cut from the LEADING states (29 Def. 29.2) by the general splitting formula
    g_T = g_l - A N^{-1} B,
where the summands of P'_l other than T (with their shifts: 35_decomp) are listed as slots j = (V_j, k_j) (one slot per
copy of P'_{V_j}<k_j>), a_j in Hom(P'_l, P'_{V_j})_{-k_j}, b_j in Hom(P'_{V_j}, P'_l)_{k_j} are push-pull elements through
double cosets with delta = -k_j resp. +k_j (times g_V for a complement V, recursively from V's own leading state),
chosen as the first pair (in the order of 35_lib.cosets_upto) with b_j a_j = lambda_j g_{V_j}, lambda_j != 0, and
N = (b_i a_j) (maps V_i -> V_j; block triangular by degree: positivity), inverted by the finite Neumann series.
Checks: g_T idempotent; g_T is isomorphic to the stored complement (source state x of 26): delta = 0 push-pulls
u = g_T Phi_D g_x^U, v = g_x^U Phi_D' g_T with u v = c g_T, c != 0 (then Ag_T = A g^U_stored up to shift, both being
indecomposable with End_0 = k).  Control: N replaced by its diagonal (the off-diagonal corrections dropped) where N is not
diagonal -> the result is not idempotent (counted).

    sage -python 35_lead.py CASE [--keep] [--only U,U,...]
"""
import os
import sys
import json
import time
import importlib
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
X = importlib.import_module("35_lib")
I = importlib.import_module("35_idem")
RL = X.RL
T0 = time.time()


def log(*a):
    import resource
    print("[%7.1fs]" % (time.time() - T0), *a, "{%.2f GB}" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30),
          flush=True)


class Lead:
    def __init__(self, O, F, rows):
        self.O, self.F, self.rows = O, F, rows
        self.R = O.rep
        self.G = {}          # complement U -> operator of g_U^lead on M_{l_U}
        self.st = {}         # complement U -> leading state
        for U, r in rows.items():
            self.st[U] = F.C.parse(r["lead"])
        self.info = {}

    def state_of(self, V):
        return self.F.state[V] if self.F.whole[V] else self.st[V]

    def gop(self, V):
        R = self.R
        if self.F.whole[V]:
            return {R.ident: R.one}
        return self.G[V]

    def pick(self, x, V, k):
        """(a, b, lambda, (i, j)) for the slot (V, k): a in Hom_{-k}(P'_x, P'_V), b in Hom_{k}(P'_V, P'_x)"""
        R, O = self.R, self.O
        sV = self.state_of(V)
        GV = self.gop(V)
        ca = [c for c in X.cosets_upto(O.adj, x, sV, -k) if c["delta"] == -k]
        cb = [c for c in X.cosets_upto(O.adj, sV, x, k) if c["delta"] == k]
        As = []
        for i, c in enumerate(ca):
            z = R.sym(R.comp(O.phi_M(x, sV, c["d"]), GV), x)
            if z:
                As.append((i, z))
        Bs = []
        for j, c in enumerate(cb):
            z = R.sym(R.comp(GV, O.phi_M(sV, x, c["d"])), sV)
            if z:
                Bs.append((j, z))
        # shifted slots: maps of balanced degree +1 also come from delta = -1 cosets times a dot (26 Lemma 26.2: the
        # q^2 term of H_D); candidates  Phi_D'' x_q g  (dot at position q of the target state, then its idempotent)
        if k == -1:
            for c in X.cosets_upto(O.adj, x, sV, -1):
                if c["delta"] != -1:
                    continue
                ph = O.phi_M(x, sV, c["d"])
                for q in range(len(sV)):
                    if sV[q] < 0:
                        continue
                    z = R.sym(R.comp(R.comp(ph, {R.ident: R.y[q]}), R.comp(O.gdiv(sV), GV)), x)
                    if z:
                        As.append((("dot", q), z))
                # the dot at the source end (on a strand of x, before the crossings): g_x x_p psi_d psi_w g_V
                raw = R.comp(O._pp_nog(x, sV, c["d"]), R.comp(O.gdiv(sV), GV))
                for p in range(len(x)):
                    if x[p] < 0:
                        continue
                    z = R.sym(R.comp({R.ident: R.y[p]}, raw), x)
                    if z:
                        As.append((("srcdot", p), z))
        if k == 1:
            for c in X.cosets_upto(O.adj, sV, x, -1):
                if c["delta"] != -1:
                    continue
                ph = R.comp(GV, O.phi_M(sV, x, c["d"]))
                for q in range(len(x)):
                    if x[q] < 0:
                        continue
                    z = R.sym(R.comp(R.comp(ph, {R.ident: R.y[q]}), O.gdiv(x)), sV)
                    if z:
                        Bs.append((("dot", q), z))
        for i, a in As:
            for j, b in Bs:
                ba = R.sym(R.comp(b, a), sV)
                lam = R.ratio_const(ba, R.sym(GV, sV))
                if lam not in (None, 0):
                    return a, b, lam, (i, j, len(ca), len(cb))
        raise AssertionError("no pair with b a = lambda g_V, lambda != 0, at slot %s" % ((V, k),))

    def build(self, U, diag_only=False):
        R, O = self.R, self.O
        x = self.st[U]
        slots = []
        for e in self.rows[U]["lead_summands"]:
            for kk, c in e["mult"].items():
                for _ in range(c):
                    slots.append((e["V"], int(kk)))
        slots.sort(key=lambda s: -s[1])
        if len(set(slots)) < len(slots):
            raise NotImplementedError("a type occurs twice in the same degree (not covered by Prop. 35.3 as implemented)")
        picks = [self.pick(x, V, k) for (V, k) in slots]
        n = len(slots)
        sts = [self.state_of(V) for (V, _) in slots]
        # N[i][j] = b_i a_j : V_i -> V_j
        N = [[R.sym(R.comp(picks[i][1], picks[j][0]), sts[i]) for j in range(n)] for i in range(n)]
        offdiag = sum(1 for i in range(n) for j in range(n) if i != j and N[i][j])
        lower = sum(1 for i in range(n) for j in range(n) if slots[i][1] < slots[j][1] and N[i][j])
        assert lower == 0, "N not block triangular"
        Dinv = [{k: v / picks[i][2] for k, v in R.sym(self.gop(slots[i][0]), sts[i]).items()} for i in range(n)]
        # Ninv = sum_m (-Dinv U)^m Dinv, U = N - diag
        Uo = [[(N[i][j] if i != j else {}) for j in range(n)] for i in range(n)]

        def mat_mul(P, Q):
            out = [[{} for _ in range(n)] for _ in range(n)]
            for i in range(n):
                for j in range(n):
                    acc = {}
                    for m in range(n):
                        if P[i][m] and Q[m][j]:
                            acc = R.lin((1, acc), (1, R.comp(P[i][m], Q[m][j])))
                    out[i][j] = R.sym(acc, sts[i]) if acc else {}
            return out
        Dm = [[(Dinv[i] if i == j else {}) for j in range(n)] for i in range(n)]
        term = Dm
        Ninv = [[dict(Dm[i][j]) for j in range(n)] for i in range(n)]
        if not diag_only:
            for m in range(1, 4):
                term = mat_mul(mat_mul(Dm, Uo), term)
                term = [[{k: -v for k, v in term[i][j].items()} for j in range(n)] for i in range(n)]
                if not any(term[i][j] for i in range(n) for j in range(n)):
                    break
                Ninv = [[R.lin((1, Ninv[i][j]), (1, term[i][j])) for j in range(n)] for i in range(n)]
        eps = {}
        for j in range(n):
            for i in range(n):
                if Ninv[j][i]:
                    eps = R.lin((1, eps), (1, R.comp(picks[j][0], R.comp(Ninv[j][i], picks[i][1]))))
        gl = R.sym(O.gdiv(x), x)
        g = R.sym(R.lin((1, gl), (-1, eps)), x)
        info = dict(slots=[(V, k) for (V, k) in slots], lambdas=[str(p[2]) for p in picks],
                    choices=[p[3] for p in picks], offdiag=offdiag)
        return g, info

    def iso_with_stored(self, U, g, Gsrc):
        R, O = self.R, self.O
        x, xs = self.st[U], self.F.state[U]
        ca = [c for c in X.cosets_upto(O.adj, x, xs, 0) if c["delta"] == 0]
        cb = [c for c in X.cosets_upto(O.adj, xs, x, 0) if c["delta"] == 0]
        u = v = None
        for c in ca:
            z = R.sym(R.comp(g, R.comp(O.phi_M(x, xs, c["d"]), Gsrc)), x)
            if z:
                u = z
                break
        for c in cb:
            z = R.sym(R.comp(Gsrc, R.comp(O.phi_M(xs, x, c["d"]), g)), xs)
            if z:
                v = z
                break
        if u is None or v is None:
            return None
        return R.ratio_const(R.sym(R.comp(u, v), x), g)


def main():
    a = sys.argv[1:]
    case = a[0]
    keep = "--keep" in a
    F = X.Fam(case)
    dec = json.load(open(os.path.join(HERE, "35_data", "decomp_%s.json" % case)))
    rows = {r["U"]: r for r in dec["rows"]}
    O = X.Ops(case, len(F.state[0]), keep=keep)
    R = O.rep
    LD = Lead(O, F, rows)
    # stored-source idempotents by the formula of 35_idem (= stored, step 2)
    Gs = I.build_all(O, F, rows)
    log("%s: source idempotents rebuilt (formula of 35_idem)" % case)
    # order: dependencies first
    done = set()
    order = []
    todo = list(range(F.nW, F.nT))
    while todo:
        rest = []
        for U in todo:
            deps = [e["V"] for e in rows[U]["lead_summands"] if not e["whole"]]
            if all(V in done for V in deps):
                order.append(U)
                done.add(U)
            else:
                rest.append(U)
        assert len(rest) < len(todo), "cyclic dependency"
        todo = rest
    only = set(int(z) for z in a[a.index("--only") + 1].split(",")) if "--only" in a else None
    stat = Counter()
    out = []
    for U in order:
        try:
            g, info = LD.build(U)
        except (NotImplementedError, AssertionError, KeyError) as ex:
            stat["NOT BUILT: %s" % str(ex)[:80]] += 1
            log("U=%d: not built (%s)" % (U, ex))
            continue
        LD.G[U] = g
        if only is not None and U not in only:
            continue
        x = LD.st[U]
        idem = R.equal(R.sym(R.comp(g, g), x), g)
        c = LD.iso_with_stored(U, g, Gs[U])
        stat["idempotent: %s" % idem] += 1
        stat["iso with the stored complement (u v = c g, c != 0): %s" % (c not in (None, 0))] += 1
        stat["N off-diagonal entries: %s" % ("none" if not info["offdiag"] else "some")] += 1
        for (V, k), lam in zip(info["slots"], info["lambdas"]):
            stat["slot %s, shift %+d: lambda = %s" % ("whole" if F.whole[V] else "complement", k, lam)] += 1
        for (V, k), ch in zip(info["slots"], info["choices"]):
            stat["slot shift %+d: chosen coset pair = first (%s); #cosets a/b = %d/%d" % (
                k, ch[0] == 0 and ch[1] == 0, ch[2], ch[3])] += 1
        if info["offdiag"]:
            gd, _ = LD.build(U, diag_only=True)
            stat["control (N replaced by its diagonal) detected (not idempotent): %s" % (
                not R.equal(R.sym(R.comp(gd, gd), x), gd))] += 1
        out.append(dict(U=U, lead=X.fmt(x), idem=idem, iso=str(c), **info))
        log("U=%d lead=%s: %d slots %s, lambdas %s, idempotent %s, iso c = %s" % (
            U, X.fmt(x), len(info["slots"]), info["slots"], info["lambdas"], idem, c))
    for k, v in sorted(stat.items()):
        log("  %5d  %s" % (v, k))
    json.dump(dict(case=case, keep=keep, rows=out, stats=dict(stat)),
              open(os.path.join(HERE, "35_data", "lead_%s_%s.json" % (case, "params" if keep else "p1")), "w"), indent=0)
    log("done")


if __name__ == "__main__":
    main()
