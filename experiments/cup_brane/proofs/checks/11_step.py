"""
The last step of the comparison map for w = w'.c, with the homotopy h AND the new components F of the
differential unknown (06 Prop. 5.2 / Remark 8.0(c)):

    Phi_m - zeta_m F - h (1 x d') - (d' x 1) h = 0,          F = F_0 + eps,

h of cone form (components I -> J, m in I, m not in J, |J| = |I|), eps in the complete ansatz of the
components C_R -> C_L (r-degree >= RMIN, dots allowed).  The prefix differential d' is the tree formula
(default) or the quotient of the iterated division with H+ of the prefix steps ('prefix=div').
The system is LINEAR in (h, eps).

    sage -python 11_step.py TYPE RANK RED WORD [rmin=3] [F0=tree|NT] [fixF] [prefix=div] [l1]

Prints: unknowns (h, eps), rank, dimension of the solution space and of its parts
({eps = 0}: the h with [d', h] = 0 ... ), whether the formula H / H+ for h is a solution (with some eps),
and with 'l1' the l1-minimal integer solutions for the objectives |h| (eps free) and |h| + |eps|,
compared with H, H+ and with 08's N_T.
"""
import sys, os, time, json, importlib
from collections import defaultdict
import numpy as np, scipy.sparse as sp
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L6 = importlib.import_module("06_lib")
D11 = importlib.import_module("11_divide")
DA = importlib.import_module("06_divide_all")
from cupbrane import rank_mod_p, solve_integer  # noqa: E402


def rdeg(S, mon_exp, rpos):
    return sum(mon_exp[i] for i in rpos)


class Step:
    def __init__(self, ct, red, word, rmin=3, prefix="tree", F0="tree", NTpath=None, monotone=False):
        self.S = S = L6.Setup(ct, red, word)
        self.m = m = S.m
        names = list(S.D.variable_names())
        self.rpos = [i for i, n in enumerate(names) if n.startswith("r_")]
        if prefix == "tree":
            self.dA = L6.d_mixed(S, m - 1)
        else:   # iterated division with H+ up to step m-1
            old = L6.SHARED; L6.SHARED = True
            d = S.dPhi
            for k in range(1, m):
                d, fail = DA.divide_step(S, d, k)
                assert not fail, ("prefix division failed at step", k)
            L6.SHARED = old
            self.dA = d
        self.degA = L6.deg_mixed(S, m - 1)
        V = list(L6.subsets(m))
        self.R = [I for I in V if m in I]
        self.Lv = [I for I in V if m not in I]
        # F_0
        if F0 == "tree":
            self.F0 = {I: {K: el for K, el in S.d(I).items() if m not in K} for I in self.R}
        else:
            NT = D11.load08(S, NTpath)
            self.F0 = {I: {K: el for K, el in NT.get(I, {}).items() if m not in K} for I in self.R}
        self.NTpath = NTpath
        self.rmin = rmin
        self.monotone = monotone

    def zeta(self, I):
        return L6.step_formula_row(self.S, I, self.m)[I]

    def build(self):
        S, m = self.S, self.m
        t0 = time.time()
        self.hvars, self.evars = [], []
        for I in self.R:
            for J in self.Lv:
                if len(J) == len(I):
                    for b in S.basis(I, J, self.degA(I) - S.deg(J)):
                        self.hvars.append((I, J, b))
            for K in self.Lv:
                if len(K) == len(I) - 1:
                    for b in S.basis(I, K, S.deg(I) - S.deg(K)):
                        (key,) = L6.coords(b).keys()
                        if rdeg(S, key[3], self.rpos) >= self.rmin:
                            self.evars.append((I, K, b))
        rows = {}
        ent = defaultdict(int)

        def add(col, I, K, el, s):
            for c, v in L6.coords(el).items():
                r = rows.setdefault((I, K, c), len(rows))
                ent[r, col] += s * int(v)
        into = defaultdict(list)          # C_R -> C_R arrows of dA:  I' -> I
        for Ip in self.R:
            for I, a in self.dA(Ip).items():
                if m in I:
                    into[I].append((Ip, a))
        zc = {}
        for col, (I, J, b) in enumerate(self.hvars):
            for Ip, a in into[I]:
                add(col, Ip, J, a * b, +1)
            for K, a in self.dA(J).items():
                add(col, I, K, b * a, -1)
        nh = len(self.hvars)
        for c2, (I, K, b) in enumerate(self.evars):
            if I not in zc:
                zc[I] = self.zeta(I)
            add(nh + c2, I, K, zc[I] * b, -1)
        # rhs = zeta F0 - dA(I -> K)  (K not containing m)
        rhs = defaultdict(int)
        for I in self.R:
            if I not in zc:
                zc[I] = self.zeta(I)
            acc = defaultdict(lambda: S.KLRW.zero())
            for K, el in self.F0.get(I, {}).items():
                acc[K] += zc[I] * el
            for K, el in self.dA(I).items():
                if m not in K:
                    acc[K] -= el
            for K, el in acc.items():
                for c, v in L6.coords(el).items():
                    r = rows.setdefault((I, K, c), len(rows))
                    rhs[r] += int(v)
        self.rows = rows
        keys = list(ent.keys())
        self.A = sp.csr_matrix(([ent[k] for k in keys], ([k[0] for k in keys], [k[1] for k in keys])),
                               shape=(len(rows), nh + len(self.evars)), dtype=np.int64)
        self.b = sp.csc_matrix(([rhs[r] for r in rhs], (list(rhs), [0] * len(rhs))), shape=(len(rows), 1), dtype=np.int64)
        print("unknowns: h {}, eps {} (r-degree >= {}); equations {}  [{:.0f}s]".format(
            nh, len(self.evars), self.rmin, len(rows), time.time() - t0), flush=True)

    def vector_of(self, h=None, eps=None):
        """vector of a given h (dict I -> dict J -> el) / eps in the unknowns (None if not in the ansatz)."""
        x = np.zeros(len(self.hvars) + len(self.evars), dtype=np.int64)
        for blk, vars_, off in ((h, self.hvars, 0), (eps, self.evars, len(self.hvars))):
            if blk is None:
                continue
            idx = {}
            for k, (I, J, b) in enumerate(vars_):
                (c,) = L6.coords(b).keys()
                idx[(I, J, c)] = k
            for I, row in blk.items():
                for J, el in row.items():
                    for c, v in L6.coords(el).items():
                        if (I, J, c) not in idx:
                            return None
                        x[off + idx[(I, J, c)]] = int(v)
        return x

    def formula_h(self, plus):
        old = L6.SHARED; L6.SHARED = plus
        out = {}
        for I in self.R:
            row = L6.step_formula_row(self.S, I, self.m)
            out[I] = {J: el for J, el in row.items() if J != I}
        L6.SHARED = old
        return out

    def assemble(self, x):
        S = self.S
        h = defaultdict(lambda: defaultdict(lambda: S.KLRW.zero()))
        e = defaultdict(lambda: defaultdict(lambda: S.KLRW.zero()))
        for k, (I, J, b) in enumerate(self.hvars):
            if x[k]:
                h[I][J] += S.D(int(x[k])) * b
        nh = len(self.hvars)
        for k, (I, K, b) in enumerate(self.evars):
            if x[nh + k]:
                e[I][K] += S.D(int(x[nh + k])) * b
        return {I: dict(r) for I, r in h.items()}, {I: dict(r) for I, r in e.items()}


def describe(S, mp, title):
    print(title)
    n = 0
    for I in sorted(mp, key=lambda I: (len(I), sorted(I))):
        for J in sorted(mp[I], key=sorted):
            for sigma, w, coeff in L6.terms_of(S, I, J, mp[I][J]):
                n += 1
                print("    {:>14} -> {:<14} sigma {:<22} len {:2d}  {}".format(L6.fmt_set(I), L6.fmt_set(J), L6.cycles_str(sigma), len(w), coeff.factor()))
    print("    ({} terms)".format(n))


if __name__ == "__main__":
    args = sys.argv[1:]
    opts = {a.split("=")[0]: a.split("=")[1] for a in args if "=" in a}
    flags = {a for a in args if "=" not in a and not a[0].isdigit() and a not in ("A", "D", "E")}
    pos = [a for a in args if "=" not in a and a not in flags]
    ct = [pos[0], int(pos[1])]; red = int(pos[2]); word = tuple(int(c) for c in pos[3])
    w = pos[3]
    NTpath = None
    for tag in ("_mon_dotted_R3", "_dotted_R3"):
        p = os.path.join(D11.DATA8, "%s%d_W%d_%s%s.json" % (ct[0], ct[1], red, w, tag))
        if os.path.exists(p):
            NTpath = p
            break
    t0 = time.time()
    St = Step(ct, red, word, rmin=int(opts.get("rmin", 3)), prefix=opts.get("prefix", "tree"),
              F0=opts.get("F0", "tree"), NTpath=NTpath)
    S = St.S
    print("{}{} red {} word {}; prefix {}; F0 {}; N_T file {}".format(ct[0], ct[1], red, w, opts.get("prefix", "tree"),
          opts.get("F0", "tree"), os.path.basename(NTpath) if NTpath else None), flush=True)
    St.build()
    A, b = St.A, St.b
    nh, ne = len(St.hvars), len(St.evars)
    rk = rank_mod_p(A)
    rk_aug = rank_mod_p(sp.hstack([A, b]).tocsr())
    print("rank {} (augmented {}): {}; solution space dim {} (h-part only, eps = 0: dim {})  [{:.0f}s]".format(
        rk, rk_aug, "consistent" if rk == rk_aug else "INCONSISTENT", nh + ne - rk,
        nh - rank_mod_p(A[:, :nh]), time.time() - t0), flush=True)
    # dimension of the eps-projection of the solution space = dim(sol) - dim(sol with eps = 0)
    for plus in (False, True):
        hf = St.formula_h(plus)
        xh = St.vector_of(h=hf)
        if xh is None:
            print("formula {}: h not in the ansatz".format("H+" if plus else "H"))
            continue
        res = b.toarray().ravel() - A[:, :nh] @ xh[:nh]
        # is there eps with  A_eps eps = res ?
        Ae = A[:, nh:]
        r1 = rank_mod_p(Ae); r2 = rank_mod_p(sp.hstack([Ae, sp.csc_matrix(res.reshape(-1, 1))]).tocsr())
        print("formula {}: exists eps completing it: {}{}".format("H+" if plus else "H", r1 == r2,
              " (eps = 0 works)" if not res.any() else ""), flush=True)
    if "l1" in flags:
        for name, wts in (("min |h| + |eps|", None), ("min |h| (eps weight 0.001)", [1.0] * nh + [0.001] * ne)):
            x = solve_integer(A, b, weights=wts)
            if x is None:
                print(name, ": no integer solution"); continue
            h, e = St.assemble(x)
            print("{}: |h| = {} terms, |eps| = {} terms".format(name, int(np.count_nonzero(x[:nh])), int(np.count_nonzero(x[nh:]))), flush=True)
            for plus in (False, True):
                hf = St.formula_h(plus)
                nd = 0
                for I in St.R:
                    for J in set(hf.get(I, {})) | set(h.get(I, {})):
                        if not (hf.get(I, {}).get(J, S.KLRW.zero()) - h.get(I, {}).get(J, S.KLRW.zero())).is_zero():
                            nd += 1
                print("   h differs from formula {} in {} components".format("H+" if plus else "H", nd))
            if NTpath:
                NT = D11.load08(S, NTpath)
                nd = 0
                for I in St.R:
                    Fx = defaultdict(lambda: S.KLRW.zero())
                    for K, el in St.F0.get(I, {}).items():
                        Fx[K] += el
                    for K, el in e.get(I, {}).items():
                        Fx[K] += el
                    for K in set(Fx) | {K for K in NT.get(I, {}) if St.m not in K}:
                        if not (Fx[K] - NT.get(I, {}).get(K, S.KLRW.zero())).is_zero():
                            nd += 1
                print("   F differs from N_T in {} components".format(nd))
            if "print" in flags:
                describe(S, h, "   h:")
                describe(S, e, "   eps:")
