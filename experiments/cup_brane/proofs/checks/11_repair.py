"""
Local repair of the one-step homotopy: where the division with h = H+ (06 Def. 8.1) at the last step
is not exact, look for a correction  dh  (cone form, complete homogeneous ansatz with dots, supported on
the components that meet the failing ones) and new terms eps (r-degree >= RMIN, dots) of the
differential such that

    E'_0 + [d_w, dh] - zeta_m eps = 0      on every component touched by dh,

E'_0 = Phi_m + sum_{J in C_R} d_w h+ - sum_{J in C_L} h+ d_w - zeta_m F_T  (F_T = tree formula).
Prints the l1-minimal integer correction dh (and eps).  The prefix must be cycle-free (d_w = tree).

    sage -python 11_repair.py TYPE RANK RED WORD "I0>K0;I0>K0;..." [rmin=3] [base=H|H+]
"""
import sys, os, time, importlib, itertools
from collections import defaultdict, Counter
import numpy as np, scipy.sparse as sp
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L6 = importlib.import_module("06_lib")
C8 = importlib.import_module("08_comb")
from cupbrane import solve_integer, rank_mod_p  # noqa: E402


def monomials_extra(W, deficit, extra):
    """as WordData.solve_monomial(dots_allowed=True), with `extra` additional dots per colour."""
    if any(v < 0 for v in deficit.values()) or deficit.get(("w",), 0):
        return []
    n = {c: deficit.get(("s", c), 0) for c in W.nodes}
    half = {}
    for e in W.E:
        a, b = sorted(e)
        v = deficit.get(("e", a, b), 0)
        if v % 2:
            return []
        half[a, b] = v // 2
    for k in deficit:
        if k[0] == "s" and k[1] not in W.nodes:
            return []
    edges = sorted(half)
    out = []
    for split in itertools.product(*[range(half[e] + 1) for e in edges]):
        mm = {}
        for (a, b), k in zip(edges, split):
            mm[a, b] = k
            mm[b, a] = half[a, b] - k
        a_ = {c: sum(mm.get((c, d), 0) for d in W.nbrs[c]) - n[c] + extra.get(c, 0) for c in W.nodes}
        if any(v < 0 for v in a_.values()):
            continue
        if any(v > 0 and c not in W.classes for c, v in a_.items()):
            continue
        mono = Counter()
        for c, v in n.items():
            if v:
                mono["r_%d" % c] += v
        for (c, d), v in mm.items():
            if v:
                mono["t_%d_%d" % (c, d)] += v
        out.append((tuple(sorted(mono.items())), {c: v for c, v in a_.items() if v}))
    return out


def dot_monomials(W, I, a):
    labs = [l for l in W.labels(I) if l != "W"]
    per = []
    for c, k in sorted(a.items()):
        nstr = sum(1 for l in labs if W.c(l) == c)
        vars_ = ["x_%d_%d" % (c, i) for i in range(1, nstr + 1)]
        per.append(list(itertools.combinations_with_replacement(vars_, k)))
    out = []
    for combo in itertools.product(*per):
        cnt = Counter(v for grp in combo for v in grp)
        out.append(tuple(sorted(cnt.items())))
    return out


class Repair:
    def __init__(self, ct, red, word, plus=True, rmin=3, prefix=None):
        self.S = L6.Setup(ct, red, word)
        self.dpre = None
        if prefix is not None:
            LOC = importlib.import_module("11_local")
            self.dpre = LOC.extended_prefix(self.S, prefix)
        self.W = C8.WordData(ct, red, word)
        self.m = m = self.S.m
        self.c = self.W.c(m)
        self.Nm = sum(1 for a in range(1, m) if self.W.c(a) == self.c)
        L6.SHARED = plus
        self.rmin = rmin
        self._h, self._d, self._cand = {}, {}, {}

    def h(self, I):
        if I not in self._h:
            self._h[I] = L6.step_formula_row(self.S, I, self.m)
        return self._h[I]

    def d(self, I):
        if I not in self._d:
            self._d[I] = self.S.d(I) if self.dpre is None else self.dpre.get(I, {})
        return self._d[I]

    def F0(self, I, K):
        return self.S.d(I).get(K)

    def element(self, I, J, s, mono, dm):
        S = self.S
        e = S.D.one()
        for nm, p in list(mono) + list(dm):
            e *= S.D(nm) ** p
        return e * S.term_element(I, J, s)

    def cands(self, I, J, extra, rmin=0, monotone=True):
        key = (I, J, tuple(sorted(extra.items())), rmin)
        if key not in self._cand:
            W = self.W
            target = Counter(W.D(I)); target.subtract(W.D(J))
            out = []
            if all(v >= 0 for v in target.values()):
                target = {k: v for k, v in target.items() if v}
                for s in W._dfs_sigma(I, J, target, 0):
                    if monotone and any(x not in I and s[x - 1] in J for x in W.slots):
                        continue
                    for mono, a in monomials_extra(W, W.deficit(I, J, s), extra):
                        if C8.rdeg(mono) < rmin:
                            continue
                        for dm in dot_monomials(W, I, a):
                            out.append(self.element(I, J, s, mono, dm))
            self._cand[key] = out
        return self._cand[key]

    def E0(self, I, K):
        S, m = self.S, self.m
        R = S.KLRW.zero()
        if K == I - {m}:
            R += S.Phi(I, m)
        for J, a in self.d(I).items():
            if m in J:
                g = self.h(J).get(K)
                if g is not None:
                    R += a * g
        for J, g in self.h(I).items():
            if J == I:
                continue
            b = self.d(J).get(K)
            if b is not None:
                R -= g * b
        FT = self.F0(I, K)
        if FT is not None:
            R -= self.h(I)[I] * FT
        return R

    def sources_above(self, Ip):
        m = self.m
        out = []
        for x in range(1, m + 1):
            if x not in Ip:
                Ipp = Ip | {x}
                if Ip in self.d(Ipp):
                    out.append(Ipp)
        return out

    def run(self, failing, srcs=None, monotone=True):
        S, m = self.S, self.m
        t0 = time.time()
        allv = [frozenset(c) for k in range(m + 1) for c in itertools.combinations(range(1, m + 1), k)]
        hcomp = set()
        if srcs is not None:          # dh on every cone component from the given sources
            for I in srcs:
                for J in allv:
                    if m not in J and len(J) == len(I):
                        hcomp.add((I, J))
        for I0, K0 in failing:
            for J in allv:
                if m not in J and len(J) == len(I0) and K0 in self.d(J):
                    hcomp.add((I0, J))
            for Jp, a in self.d(I0).items():
                if m in Jp:
                    hcomp.add((Jp, K0))
        cols = []        # (kind, I, J, element)
        for I, J in sorted(hcomp, key=lambda p: (sorted(p[0]), sorted(p[1]))):
            for el in self.cands(I, J, {self.c: self.Nm}, rmin=1, monotone=monotone):
                cols.append(("h", I, J, el))
        nh = len(cols)
        print("dh: {} components, {} candidates  [{:.0f}s]".format(len(hcomp), nh, time.time() - t0), flush=True)
        # rows touched by dh
        rows = set()
        allowed = None if srcs is None else set(srcs)
        self.allowed = allowed
        for kind, I, J, el in cols:
            for Ipp in self.sources_above(I):
                if allowed is not None and Ipp not in allowed:
                    continue
                for K in self.d(J).keys() if False else []:
                    pass
                rows.add(("up", Ipp, J))
            for K in self.d(J):
                rows.add(("dn", I, K))
        touched = set()
        for kind, I, J in rows:
            touched.add((I, J))
        touched |= set(failing)
        print("touched components: {}  [{:.0f}s]".format(len(touched), time.time() - t0), flush=True)
        for I, K in sorted(touched, key=lambda p: (sorted(p[0]), sorted(p[1]))):
            for el in self.cands(I, K, {}, rmin=self.rmin):
                cols.append(("e", I, K, el))
        print("eps candidates: {}  [{:.0f}s]".format(len(cols) - nh, time.time() - t0), flush=True)
        ridx = {}
        ent = defaultdict(int)

        def add(col, I, K, el, sgn):
            for cc, v in L6.coords(el).items():
                if (I, K) not in touched:
                    raise RuntimeError("untouched component hit")
                r = ridx.setdefault((I, K, cc), len(ridx))
                ent[r, col] += sgn * int(v)
        zc = {}
        for col, (kind, I, J, el) in enumerate(cols):
            if kind == "h":
                for Ipp in self.sources_above(I):
                    if allowed is not None and Ipp not in allowed:
                        continue
                    add(col, Ipp, J, self.d(Ipp)[I] * el, +1)
                for K, b in self.d(J).items():
                    add(col, I, K, el * b, -1)
            else:
                if I not in zc:
                    zc[I] = self.h(I)[I]
                add(col, I, J, zc[I] * el, -1)
        rhs = defaultdict(int)
        for I, K in touched:
            for cc, v in L6.coords(self.E0(I, K)).items():
                r = ridx.setdefault((I, K, cc), len(ridx))
                rhs[r] -= int(v)
        keys = list(ent)
        A = sp.csr_matrix(([ent[k] for k in keys], ([k[0] for k in keys], [k[1] for k in keys])), shape=(len(ridx), len(cols)), dtype=np.int64)
        b = sp.csc_matrix(([rhs[r] for r in rhs], (list(rhs), [0] * len(rhs))), shape=(len(ridx), 1), dtype=np.int64)
        rk, rka = rank_mod_p(A), rank_mod_p(sp.hstack([A, b]).tocsr())
        print("system {} x {}: rank {}, augmented {}: {}  [{:.0f}s]".format(A.shape[0], A.shape[1], rk, rka,
              "SOLVABLE" if rk == rka else "not solvable", time.time() - t0), flush=True)
        if rk != rka:
            return None
        wts = [1.0] * nh + [0.01] * (len(cols) - nh)
        x = solve_integer(A, b, weights=wts)
        print("l1-minimal correction: |dh| = {}, |eps| = {}".format(int(np.count_nonzero(x[:nh])), int(np.count_nonzero(x[nh:]))))
        out = defaultdict(lambda: S.KLRW.zero())
        for k in range(nh):
            if x[k]:
                kind, I, J, el = cols[k]
                out[(I, J)] += S.D(int(x[k])) * el
        for (I, J), el in sorted(out.items(), key=lambda kv: (sorted(kv[0][0]), sorted(kv[0][1]))):
            for sigma, w, coeff in L6.terms_of(S, I, J, el):
                print("  dh {:>16} -> {:<16} sigma {:<28} len {:2d}  {}".format(L6.fmt_set(I), L6.fmt_set(J), L6.cycles_str(sigma), len(w), coeff.factor()))
        eps = defaultdict(lambda: S.KLRW.zero())
        for k in range(nh, len(cols)):
            if x[k]:
                kind, I, J, el = cols[k]
                eps[(I, J)] += S.D(int(x[k])) * el
        for (I, J), el in sorted(eps.items(), key=lambda kv: (sorted(kv[0][0]), sorted(kv[0][1]))):
            for sigma, w, coeff in L6.terms_of(S, I, J, el):
                print("  eps {:>16} -> {:<16} sigma {:<28} len {:2d}  {}".format(L6.fmt_set(I), L6.fmt_set(J), L6.cycles_str(sigma), len(w), coeff.factor()))
        self.dh = dict(out)
        return out

    def verify_piece(self, piece_path):
        """division with h = H+ + dh on every source of the piece, compared with the piece's N_T."""
        import json
        S, m = self.S, self.m
        D11 = importlib.import_module("11_divide")
        LOC = importlib.import_module("11_local")
        data = json.load(open(piece_path))
        piece = defaultdict(lambda: defaultdict(lambda: S.KLRW.zero()))
        for src, tgt, sg, mono, c in data["terms"]:
            e = S.D(int(c))
            for nm, p in mono.items():
                e *= S.D(nm) ** p
            piece[frozenset(src)][frozenset(tgt)] += e * S.term_element(frozenset(src), frozenset(tgt), tuple(sg))
        dh = self.dh
        def h2(I):
            row = dict(self.h(I))
            for (I1, J), el in dh.items():
                if I1 == I:
                    row[J] = row.get(J, S.KLRW.zero()) + el
            return row
        ok = bad = nd = 0
        for I in [I for I in piece if m in I]:
            z = LOC.poly_of_diag(S, self.h(I)[I])
            R = defaultdict(lambda: S.KLRW.zero())
            R[I - {m}] += S.Phi(I, m)
            for J, a in self.d(I).items():
                if m in J:
                    for K, g in h2(J).items():
                        if m not in K:
                            R[K] += a * g
            for J, g in h2(I).items():
                if J == I:
                    continue
                for K, b in self.d(J).items():
                    R[K] -= g * b
            for K in set(K for K in R if not R[K].is_zero()) | set(K for K in piece[I] if m not in K):
                F = LOC.divide_el(S, R[K], z)
                if F is None:
                    nd += 1
                elif (F - piece[I].get(K, S.KLRW.zero())).is_zero():
                    ok += 1
                else:
                    bad += 1
        print("VERIFY with H+ + dh on the piece: components = N_T {}, different {}, not divisible {}".format(ok, bad, nd), flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    opts = {a.split("=")[0]: a.split("=")[1] for a in args if "=" in a}
    pos = [a for a in args if "=" not in a]
    ct = [pos[0], int(pos[1])]; red = int(pos[2]); word = tuple(int(c) for c in pos[3])
    failing = []
    for item in pos[4].split(";"):
        a, b = item.split(">")
        failing.append((frozenset(int(x) for x in a.split(",") if x), frozenset(int(x) for x in b.split(",") if x)))
    R = Repair(ct, red, word, plus=opts.get("base", "H+") == "H+", rmin=int(opts.get("rmin", 3)), prefix=opts.get("prefix"))
    srcs = None
    if "piece" in opts:
        import json
        data = json.load(open(opts["piece"]))
        srcs = sorted({frozenset(t[0]) for t in data["terms"] if R.m in t[0]}, key=sorted)
    if opts.get("near") == "0":           # sources: the failing ones only
        srcs = sorted({I0 for I0, K0 in failing}, key=sorted)
    if opts.get("near") == "1":           # sources: the failing ones and their neighbours in C_R
        near = set()
        for I0, K0 in failing:
            near.add(I0)
            for x in range(1, R.m):
                near.add(I0 ^ {x})
        srcs = sorted(near, key=sorted) if srcs is None else sorted(near & set(srcs), key=sorted)
    res = R.run(failing, srcs=srcs, monotone=opts.get("monotone", "1") == "1")
    if res is not None and "piece" in opts:
        R.verify_piece(opts["piece"])
