"""
27 -- 27_qgroup.py vectorised over the evaluation points (numpy arrays of values mod P at all points at once), with
static insertion tables for the quantum shuffles.  Same mathematics, same output format (27_data/qgroup_CASE.json),
validated against 27_qgroup.py on the small cases.

    sage -python 27_qgroup_fast.py CASE [--env]
"""
import sys, os, json, random, importlib.util, time
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("lib27", os.path.join(HERE, "27_lib.py"))
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
spec = importlib.util.spec_from_file_location("qg27", os.path.join(HERE, "27_qgroup.py"))
QG = importlib.util.module_from_spec(spec); spec.loader.exec_module(QG)
P = QG.P


def modpow_arr(a, e):
    a = a.astype(np.int64) % P
    r = np.ones_like(a)
    while e:
        if e & 1:
            r = r * a % P
        a = a * a % P
        e >>= 1
    return r


class Vec:
    def __init__(self, cs, vals):
        self.cs = cs
        self.v = np.array(vals, dtype=np.int64) % P
        self.vi = modpow_arr(self.v, P - 2)
        self.npts = len(vals)
        self.pw = {}
        self.words = {}
        self.widx = {}
        self.tables = {}

    def vp(self, e):
        if e not in self.pw:
            self.pw[e] = modpow_arr(self.v, e) if e >= 0 else modpow_arr(self.vi, -e)
        return self.pw[e]

    def qfact_inv(self, a):
        r = np.ones(self.npts, dtype=np.int64)
        den = (self.v - self.vi) % P
        for m in range(1, a + 1):
            num = (self.vp(m) - self.vp(-m)) % P
            r = r * num % P * modpow_arr(den, P - 2) % P
        return modpow_arr(r, P - 2)

    def W(self, beta):
        beta = tuple(beta)
        if beta not in self.words:
            ws = QG.words_of(beta)
            self.words[beta] = ws
            self.widx[beta] = {w: i for i, w in enumerate(ws)}
        return self.words[beta]

    def table(self, beta, x):
        key = (tuple(beta), x)
        if key not in self.tables:
            C = self.cs.C
            src_beta = tuple(b - (1 if i == x else 0) for i, b in enumerate(beta))
            self.W(src_beta)
            sidx = self.widx[src_beta]
            tg, sr, ex = [], [], []
            for ti, w in enumerate(self.W(beta)):
                e = 0
                for m in range(len(w)):
                    if w[m] == x:
                        tg.append(ti)
                        sr.append(sidx[w[:m] + w[m + 1:]])
                        ex.append(e)
                    e += C[w[m]][x]
            self.tables[key] = (np.array(tg), np.array(sr), np.array(ex), src_beta)
        return self.tables[key]

    def shuffle(self, wprime):
        """Phi(theta_{w'}) as an array (len W(content), npts)"""
        n = self.cs.n
        beta = [0] * n
        vec = np.ones((1, self.npts), dtype=np.int64)
        for x in reversed(wprime):
            beta[x] += 1
            tg, sr, ex, src = self.table(beta, x)
            out = np.zeros((len(self.W(beta)), self.npts), dtype=np.int64)
            # contributions: vec[src] * v^e ; tg is non-decreasing, so segment sums by reduceat
            if not hasattr(self, "_pwtab") or self._pwtab_key != (int(ex.min()) if len(ex) else 0, int(ex.max()) if len(ex) else 0):
                pass
            emin = int(ex.min())
            pw = np.stack([self.vp(e) for e in range(emin, int(ex.max()) + 1)])     # (nexp, npts)
            contrib = vec[sr] * pw[ex - emin] % P
            starts = np.flatnonzero(np.r_[True, tg[1:] != tg[:-1]])
            sums = np.add.reduceat(contrib, starts, axis=0) % P
            out[tg[starts]] = sums
            vec = out % P
        return vec

    def state_vector(self, s):
        cs = self.cs
        toks, reds = QG.parse_state(s)
        one = np.ones(self.npts, dtype=np.int64)
        vec = {(): one}
        segs = [toks[:reds[0]], toks[reds[0] + 1:reds[1]], toks[reds[1] + 1:]]
        for st in range(3):
            if st == 1:
                vec = {(w, 0): c for w, c in vec.items()}
            elif st == 2:
                vec = {(w, j1, 0): c for (w, j1), c in vec.items()}
            for x, a in QG.runs([int(t) - 1 for t in segs[st]]):
                for _ in range(a):
                    vec = self.applyF(vec, x, st)
                if a > 1:
                    f = self.qfact_inv(a)
                    vec = {key: c * f % P for key, c in vec.items()}
        return vec

    def applyF(self, vec, x, st):
        cs = self.cs
        out = {}
        def add(key, val):
            if key in out:
                out[key] = (out[key] + val) % P
            else:
                out[key] = val % P
        if st == 0:
            for w, c in vec.items():
                add((x,) + w, c)
        elif st == 1:
            for (w, j1), c in vec.items():
                add(((x,) + w, j1), c * self.vp(-cs.pair1[j1][x]))
                t = cs.F1[j1][x]
                if t is not None:
                    add((w, t), c)
        else:
            for (w, j1, j2), c in vec.items():
                e1 = -cs.pair1[j1][x]; e2 = -cs.pair2[j2][x]
                add(((x,) + w, j1, j2), c * self.vp(e1 + e2))
                t = cs.F1[j1][x]
                if t is not None:
                    add((w, t, j2), c * self.vp(e2))
                t = cs.F2[j2][x]
                if t is not None:
                    add((w, j1, t), c)
        return out


def select_S(E, beta, need, rnd):
    """words w' with {theta_w'} a basis of f_beta, by rank of shuffle vectors at the first point, projected"""
    ws = list(E.W(beta))
    rnd.shuffle(ws)
    nw = len(ws)
    npj = min(nw, 6 * need + 50)
    while True:
        cols = np.array(sorted(rnd.sample(range(nw), npj)))
        basis = []     # rows (dense, length npj), with pivot positions
        piv = []
        chosen = []
        stall = 0
        for w in ws:
            stall += 1
            if stall > 4 * need + 40 and npj < nw:
                break                      # projection probably rank-deficient: enlarge it
            sv = E.shuffle(w)[:, 0]
            full = sv
            r = full[cols].copy() % P
            for b, p in zip(basis, piv):
                if r[p]:
                    r = (r - r[p] * b) % P
            nz = np.nonzero(r)[0]
            if len(nz):
                p = nz[0]
                r = r * pow(int(r[p]), P - 2, P) % P
                basis.append(r); piv.append(p); chosen.append(w)
                stall = 0
                if len(chosen) == need:
                    return chosen
        if npj >= nw:
            return chosen
        npj = min(nw, npj * 3)


def main():
    args = sys.argv[1:]
    case = args[0]
    do_env = "--env" in args
    cs = QG.Case(case)
    d, exts = L.load_terms(case)
    types = d["types"]
    ntypes = len(types)
    N = cs.N
    Pk = L.make_qkostant(L.positive_roots(cs.C))
    blocks = []
    for j1 in range(len(cs.B1)):
        for j2 in range(len(cs.B2)):
            beta = cs.beta_of(j1, j2)
            if all(x >= 0 for x in beta):
                blocks.append((j1, j2, beta, sum(Pk(beta))))
    dim = sum(b[3] for b in blocks)
    print("case %s: types %d, dim %d, blocks %d, N %d" % (case, ntypes, dim, len(blocks), N), flush=True)
    assert dim == ntypes
    rnd = random.Random(27)
    LAUR = 2 * N if do_env else N
    npts = 2 * LAUR + 3
    pts = [rnd.randrange(2, P - 1) for _ in range(npts)]
    E = Vec(cs, pts)
    E1 = Vec(cs, pts[:1])            # one point suffices to choose S_beta (generic rank)
    E1.tables = E.tables; E1.words = E.words; E1.widx = E.widx
    t0 = time.time()
    Sbeta = {}
    for beta in sorted({b[2] for b in blocks}, key=sum):
        need = sum(Pk(beta))
        if sum(beta) == 0:
            continue
        Sbeta[beta] = select_S(E1, list(beta), need, rnd)
        assert len(Sbeta[beta]) == need, (beta, need, len(Sbeta[beta]))
    print("S_beta chosen (%.1f s)" % (time.time() - t0), flush=True)
    offs = {}
    o = 0
    for (j1, j2, beta, m) in blocks:
        offs[(j1, j2)] = (o, beta)
        o += m
    # type vectors
    t0 = time.time()
    cache = {}
    # coordinates: coords[T] = array (dim, npts)
    coords = np.zeros((ntypes, dim, npts), dtype=np.int64)
    per_block = defaultdict(lambda: ([], [], []))   # block -> (type rows, word idx, values)
    for T, ty in enumerate(types):
        tot = {}
        for st, coef in ty["combination"]:
            if st not in cache:
                cache[st] = E.state_vector(st)
            for key, c in cache[st].items():
                tot[key] = (tot.get(key, 0) + coef * c) % P
        for (w, j1, j2), c in tot.items():
            if not np.any(c):
                continue
            o0, beta = offs[(j1, j2)]
            if sum(beta) == 0:
                coords[T, o0] = (coords[T, o0] + c) % P
                continue
            E.W(beta)
            rows, cols, vals = per_block[(j1, j2)]
            rows.append(T); cols.append(E.widx[tuple(beta)][w]); vals.append(c)
    print("type vectors built (%.1f s), states %d" % (time.time() - t0, len(cache)), flush=True)
    t0 = time.time()
    # group the blocks by beta; one shuffle vector at a time (memory), shared by the blocks of that beta
    by_beta = defaultdict(list)
    for key, (rows, cols, vals) in per_block.items():
        o0, beta = offs[key]
        by_beta[beta].append((o0, np.array(rows), np.array(cols), np.array(vals)))
    for beta, lst in by_beta.items():
        for k, w in enumerate(Sbeta[beta]):
            sv = E.shuffle(w)
            for o0, rows, cols, vals in lst:
                contrib = vals * sv[cols] % P
                order = np.argsort(rows, kind="stable")
                r_s = rows[order]
                starts = np.flatnonzero(np.r_[True, r_s[1:] != r_s[:-1]])
                sums = np.add.reduceat(contrib[order], starts, axis=0) % P
                coords[r_s[starts], o0 + k, :] = (coords[r_s[starts], o0 + k, :] + sums) % P
            del sv
    print("coordinates (%.1f s)" % (time.time() - t0), flush=True)
    support = []
    for T in range(ntypes):
        support.append(sorted((j1, j2) for (j1, j2), (o0, beta) in offs.items()
                              if np.any(coords[T, o0:o0 + max(1, sum(Pk(beta))), 0])))
    # coev, solve per point
    from sage.all import GF, matrix, vector, PolynomialRing
    F = GF(P)
    zero = [(j1, j2) for (j1, j2, beta, m) in blocks if sum(beta) == 0]
    zidx = {pq: i for i, pq in enumerate(zero)}
    env_keys = [j1 for (j1, j2) in zero]
    sols = []
    t0 = time.time()
    for pi in range(npts):
        vv = int(E.v[pi])
        eqs = defaultdict(lambda: [0] * len(zero))
        for u, (j1, j2) in enumerate(zero):
            for i in range(cs.n):
                t = cs.E1[j1][i]
                if t is not None:
                    eqs[(i, t, j2)][u] = (eqs[(i, t, j2)][u] + 1) % P
                t = cs.E2[j2][i]
                if t is not None:
                    e = cs.pair1[j1][i]
                    val = pow(vv, e, P) if e >= 0 else pow(pow(vv, P - 2, P), -e, P)
                    eqs[(i, j1, t)][u] = (eqs[(i, j1, t)][u] + val) % P
        K = matrix(F, list(eqs.values())).right_kernel().basis()
        assert len(K) == 1
        kv = K[0]
        top = zidx[(0, next(j2 for (j1, j2) in zero if j1 == 0))]
        kv = kv / kv[top]
        B = matrix(F, coords[:, :, pi].T.tolist())
        Bi = B.inverse()
        xvec = [0] * dim
        for (j1, j2), u in zidx.items():
            xvec[offs[(j1, j2)][0]] = int(kv[u])
        rhs = [vector(F, xvec)]
        if do_env:
            for (j1, j2) in zero:
                e = [0] * dim
                e[offs[(j1, j2)][0]] = 1
                rhs.append(vector(F, e))
        sols.append([[int(c) for c in (Bi * r)] for r in rhs])
    print("solves (%.1f s)" % (time.time() - t0), flush=True)
    Rv = PolynomialRing(F, "v")
    vs = [F(int(x)) for x in E.v]
    def interp(vals):
        m = 2 * LAUR + 1
        pol = Rv.lagrange_polynomial([(vs[j], F(vals[j]) * vs[j] ** LAUR) for j in range(m)])
        ok = all(pol(vs[j]) == F(vals[j]) * vs[j] ** LAUR for j in range(m, len(vs)))
        out = {}
        for e, c in enumerate(pol.list()):
            c = int(c); c = c if c <= P // 2 else c - P
            if c:
                out[e - LAUR] = c
        return out, ok
    results = []
    for r in range(len(sols[0])):
        results.append([interp([sols[j][r][T] for j in range(npts)]) for T in range(ntypes)])
    notlaur = sum(1 for T in range(ntypes) if not results[0][T][1])
    best = None
    for qsign in (-1, 1):
        bad = 0
        tot_by_h = [0] * (2 * N + 1)
        mism = []
        for T in range(ntypes):
            Ev = [0] * (2 * N + 1)
            okk = True
            for e, c in results[0][T][0].items():
                h = e * qsign + N
                if 0 <= h <= 2 * N:
                    Ev[h] += (-1) ** N * (-1) ** h * c      # E_T(-q) = (-q)^N [b_T](x)  (27 Theorem 27.1)
                else:
                    okk = False
            for h in range(2 * N + 1):
                tot_by_h[h] += Ev[h]
            if not okk or Ev != exts[T][:2 * N + 1]:
                bad += 1
                mism.append((T, dict(results[0][T][0]), exts[T][:2 * N + 1]))
        print("q = v^%d: x = 1 (x) coev: types whose coefficient is E_T(-q) with 26's Ext: %d / %d; totals %s (sum %d)"
              % (qsign, ntypes - bad, ntypes, tot_by_h, sum(tot_by_h)), flush=True)
        for m in mism[:4]:
            print("     mismatch type %d: coefficient (v-exponent: c) %s ; 26 Ext %s" % m)
        if best is None or bad < best[0]:
            best = (bad, qsign, tot_by_h)
    print("(interpolation inconsistent: %d)" % notlaur)
    bad, qsign, tot_by_h = best
    out = {"case": case, "p": P, "ntypes": ntypes, "match": ntypes - bad, "qsign": qsign, "terms_by_h": tot_by_h,
           "coefficients_x": [{str(e): c for e, c in results[0][T][0].items()} for T in range(ntypes)],
           "B1": [list(b) for b in cs.B1], "B2": [list(b) for b in cs.B2], "support_blocks": support,
           "program": "27_qgroup_fast.py"}
    if do_env:
        env = {}
        for r, j1 in enumerate(env_keys, start=1):
            env[str(j1)] = {"beta": list(cs.B1[j1]), "height": sum(cs.B1[j1]),
                            "coeffs": [{str(e): c for e, c in results[r][T][0].items()} for T in range(ntypes)],
                            "consistent": all(results[r][T][1] for T in range(ntypes))}
        out["envelopes"] = env
        print("per-envelope expansions stored for %d weights; all consistent: %s"
              % (len(env), all(e["consistent"] for e in env.values())))
    fn = os.path.join(HERE, "27_data", "qgroup_%s.json" % case)
    json.dump(out, open(fn, "w"))
    print("written", fn)


if __name__ == "__main__":
    main()
