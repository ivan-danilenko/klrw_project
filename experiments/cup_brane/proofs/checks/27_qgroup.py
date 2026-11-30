"""
27 -- independent quantum-group check of the canonical-basis formula (27 section 5, lead (c)):

    E_T(-q) = coefficient of the canonical basis element b_T in  x = 1 (x) coev  in  (U_q^- (x) V(omega) (x) V(omega^*))_0,

and of its per-envelope form  d_{J,T}(-q) = coefficient of b_T in the pure tensor 1 (x) v_{mu_J} (x) v'_{-mu_J}.

No KLRW algebra, no Cartan matrix: everything is computed in Lusztig's quantum group (v generic, evaluated mod a prime):
  * U^- = f as the left regular module ("Verma module at infinity"), elements as linear combinations of words
    theta_w (= theta_{w_1} ... theta_{w_k}); coordinates on f_beta by the iterated derivations Phi(y)_{w'} = _{w'}r(y)
    (Lusztig 1.2.13: _jr(theta_i y) = delta_ij y + v^{(i,j)} theta_i _jr(y)), restricted to a set S_beta of words with
    {theta_w : w in S_beta} a basis of f_beta (Phi(y)_{w'} is proportional to (y, theta_{w'}); injective on f_beta);
  * V(omega), V(omega^*) minuscule, weight bases with 0/1 Chevalley generators;
  * coproduct Delta(F_i) = F_i (x) K_{-i} + 1 (x) F_i (Lusztig 3.1.4), Delta(E_i) = E_i (x) 1 + K_i (x) E_i;
  * the canonical basis elements b_T are taken from front 26's list of types (26_data/terms_CASE.json): b_T = the monomial
    vector of the representative state with divided powers on runs (whole types), or 26's integer combination
    (complements) -- this is the only input from 26 besides the comparison data; the monomial vector of a state
    a | W_L | b | W_R | c is  F_{c_m} ... F_{b_1} (theta_{a_k} ... theta_{a_1} (x) v_omega ...) applied letter by letter
    from left to right (leftmost letter first), runs as divided powers;
  * x = 1 (x) coev, coev = the Delta(E)-invariant vector of weight 0 in V(omega) (x) V(omega^*), normalised by the
    coefficient 1 at v_omega (x) v'_{-omega};
  * solve  sum_T a_T b_T = x  (and = 1 (x) v_mu (x) v'_{-mu} for every weight mu) at 2N+3 values of v mod p, interpolate
    a_T as a polynomial in q = v^{-1}, compare (-1)^h [q^h] a_T with 26's Ext polynomial of T, type by type.

    sage -python 27_qgroup.py CASE [--env] [--p P]
"""
import sys, os, json, random, importlib.util, time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("lib27", os.path.join(HERE, "27_lib.py"))
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)

P = 8388593


def inv(a):
    return pow(a % P, P - 2, P)


class Case:
    def __init__(self, case):
        self.case = case
        t, n, k, ks, N = L.CASES[case]
        self.n, self.k, self.ks, self.N = n, k, ks, N
        self.C = L.cartan(t, n)
        self.B1 = L.minuscule_betas(self.C, k)       # V(omega): weight omega - b
        self.B2 = L.minuscule_betas(self.C, ks)      # V(omega^*): weight omega^* - b'
        self.i1 = {b: j for j, b in enumerate(self.B1)}
        self.i2 = {b: j for j, b in enumerate(self.B2)}
        self.nu = L.nu_of(self.C, k, ks)
        # pairings <lambda, alpha_i^vee>
        self.pair1 = [[(1 if i == k else 0) - sum(b[j] * self.C[j][i] for j in range(n)) for i in range(n)] for b in self.B1]
        self.pair2 = [[(1 if i == ks else 0) - sum(b[j] * self.C[j][i] for j in range(n)) for i in range(n)] for b in self.B2]
        # F_i on the minuscule bases: index -> index or None
        def Fmap(B, idx, pair):
            out = []
            for j, b in enumerate(B):
                row = []
                for i in range(n):
                    if pair[j][i] == 1:
                        nb = tuple(b[x] + (1 if x == i else 0) for x in range(n))
                        row.append(idx[nb])
                    else:
                        row.append(None)
                out.append(row)
            return out
        self.F1 = Fmap(self.B1, self.i1, self.pair1)
        self.F2 = Fmap(self.B2, self.i2, self.pair2)
        self.E1 = self._Emap(self.B1, self.i1, self.pair1)
        self.E2 = self._Emap(self.B2, self.i2, self.pair2)

    def _Emap(self, B, idx, pair):
        out = []
        for j, b in enumerate(B):
            row = []
            for i in range(self.n):
                if pair[j][i] == -1:
                    nb = tuple(b[x] - (1 if x == i else 0) for x in range(self.n))
                    row.append(idx.get(nb))
                else:
                    row.append(None)
            out.append(row)
        return out

    def beta_of(self, j1, j2):
        return tuple(self.nu[i] - self.B1[j1][i] - self.B2[j2][i] for i in range(self.n))


def parse_state(s):
    toks = s.split()
    reds = [i for i, x in enumerate(toks) if x.startswith("W")]
    assert len(reds) == 2
    return toks, reds


def runs(seq):
    out = []
    for x in seq:
        if out and out[-1][0] == x:
            out[-1][1] += 1
        else:
            out.append([x, 1])
    return out


class Eval:
    """everything at one numeric value of v (mod P)"""

    def __init__(self, cs, v):
        self.cs = cs
        self.v = v % P
        self.vi = inv(v)
        self.pw = {}

    def vp(self, e):
        if e not in self.pw:
            self.pw[e] = pow(self.v, e, P) if e >= 0 else pow(self.vi, -e, P)
        return self.pw[e]

    def qfact(self, a):
        r = 1
        for m in range(1, a + 1):
            # [m] = (v^m - v^-m)/(v - v^-1)
            num = (self.vp(m) - self.vp(-m)) % P
            den = (self.v - self.vi) % P
            r = r * num % P * inv(den) % P
        return r

    def state_vector(self, s):
        cs = self.cs
        toks, reds = parse_state(s)
        # stage 0: U^- words
        vec = {(): 1}
        stage = 0
        segs = [toks[:reds[0]], toks[reds[0] + 1:reds[1]], toks[reds[1] + 1:]]
        for st in range(3):
            if st == 1:
                vec = {(w, 0): c for w, c in vec.items()}
            elif st == 2:
                vec = {(w, j1, 0): c for (w, j1), c in vec.items()}
            for x, a in runs([int(t) - 1 for t in segs[st]]):
                for _ in range(a):
                    vec = self.applyF(vec, x, st)
                if a > 1:
                    f = inv(self.qfact(a))
                    vec = {key: c * f % P for key, c in vec.items()}
        return vec

    def applyF(self, vec, x, st):
        cs = self.cs
        out = defaultdict(int)
        if st == 0:
            for w, c in vec.items():
                out[(x,) + w] = (out[(x,) + w] + c) % P
        elif st == 1:
            for (w, j1), c in vec.items():
                e = -cs.pair1[j1][x]
                key = ((x,) + w, j1)
                out[key] = (out[key] + c * self.vp(e)) % P
                t = cs.F1[j1][x]
                if t is not None:
                    key = (w, t)
                    out[key] = (out[key] + c) % P
        else:
            for (w, j1, j2), c in vec.items():
                e1 = -cs.pair1[j1][x]
                e2 = -cs.pair2[j2][x]
                key = ((x,) + w, j1, j2)
                out[key] = (out[key] + c * self.vp(e1 + e2)) % P
                t = cs.F1[j1][x]
                if t is not None:
                    key = (w, t, j2)
                    out[key] = (out[key] + c * self.vp(e2)) % P
                t = cs.F2[j2][x]
                if t is not None:
                    key = (w, j1, t)
                    out[key] = (out[key] + c) % P
        return {k: c for k, c in out.items() if c}

    # ---- coordinates on f: Phi(theta_{w'}) as a vector over all words (q-shuffle), for w' in S_beta
    def shuffle_vec_at(self, wprime, targets):
        """Phi(theta_{wprime})_w for w in targets only (DP over removed positions of w, iterated left derivations)"""
        C = self.cs.C
        out = []
        for w in targets:
            # Phi(theta_{w'})_w = Phi(theta_w)_{w'} (symmetry of the form): remove letters of w in the order w'_1, w'_2, ...
            k = len(w)
            cur = {0: 1}
            for x in wprime:
                nxt = defaultdict(int)
                for mask, c in cur.items():
                    e = 0
                    for m in range(k):
                        if mask >> m & 1:
                            continue
                        if w[m] == x:
                            key = mask | (1 << m)
                            nxt[key] = (nxt[key] + c * self.vp(e)) % P
                        e += C[w[m]][x]
                cur = nxt
            out.append(sum(cur.values()) % P)
        return out

    def shuffle_vec(self, wprime):
        """Phi(theta_{wprime}) : dict word -> value, built by left multiplications theta_i (insertion rule)
        Phi(theta_i y)_w = sum_{m: w_m = i} v^{sum_{l<m} (alpha_{w_l}, alpha_i)} Phi(y)_{w minus m}"""
        C = self.cs.C
        vec = {(): 1}
        for x in reversed(wprime):          # theta_{w'} = theta_{w'_1} ... theta_{w'_k}: multiply from the right end
            out = defaultdict(int)
            for w, c in vec.items():
                # insert x at position m in w (new word w2 with w2[m] = x); exponent sum_{l<m} (alpha_{w2_l}, alpha_x)
                e = 0
                for m in range(len(w) + 1):
                    w2 = w[:m] + (x,) + w[m:]
                    out[w2] = (out[w2] + c * self.vp(e)) % P
                    if m < len(w):
                        e += C[w[m]][x]
            vec = {w: c for w, c in out.items() if c}
        return vec


def words_of(beta):
    """all words with content beta (letters 0..n-1)"""
    beta = list(beta)
    n = sum(beta)
    out = []
    def rec(prefix):
        if len(prefix) == n:
            out.append(tuple(prefix))
            return
        for i, c in enumerate(beta):
            if c:
                beta[i] -= 1
                prefix.append(i)
                rec(prefix)
                prefix.pop()
                beta[i] += 1
    rec([])
    return out


def rank_select(vectors, need):
    """greedy: indices of vectors (dicts) that are linearly independent mod P, until `need` found"""
    basis = []   # list of (pivot, dict)
    chosen = []
    for idx, vec in vectors:
        r = dict(vec)
        for piv, b in basis:
            c = r.get(piv, 0)
            if c:
                for k2, val in b.items():
                    r[k2] = (r.get(k2, 0) - c * val) % P
                r = {k2: x for k2, x in r.items() if x}
        if r:
            piv = min(r)
            f = inv(r[piv])
            r = {k2: x * f % P for k2, x in r.items()}
            # reduce existing? not needed for rank
            basis.append((piv, r))
            chosen.append(idx)
            if len(chosen) == need:
                break
    return chosen


def main():
    args = sys.argv[1:]
    case = args[0]
    do_env = "--env" in args
    cs = Case(case)
    d, exts = L.load_terms(case)
    types = d["types"]
    ntypes = len(types)
    N = cs.N
    Pk = L.make_qkostant(L.positive_roots(cs.C))
    # blocks (j1, j2) with beta >= 0
    blocks = []
    for j1 in range(len(cs.B1)):
        for j2 in range(len(cs.B2)):
            beta = cs.beta_of(j1, j2)
            if all(x >= 0 for x in beta):
                blocks.append((j1, j2, beta, sum(Pk(beta))))
    dim = sum(b[3] for b in blocks)
    print("case %s: types %d, dim of the zero weight space %d, blocks %d, N %d" % (case, ntypes, dim, len(blocks), N))
    assert dim == ntypes
    # choose S_beta at a random v (generic)
    rnd = random.Random(27)
    E0 = Eval(cs, rnd.randrange(2, P - 1))
    Sbeta = {}
    t0 = time.time()
    for beta in sorted({b[2] for b in blocks}, key=sum):
        need = sum(Pk(beta))
        if need == 0:
            continue
        ws = words_of(beta)
        rnd.shuffle(ws)
        # random projection onto a few coordinates (generic: preserves the rank of the shuffle vectors)
        npj = 6 * need + 50
        while True:
            proj = ws[: min(len(ws), npj)]
            def cand_gen():
                for w in ws:
                    full = E0.shuffle_vec(w)
                    yield (w, {i: full[u] for i, u in enumerate(proj) if full.get(u)})
            cand = cand_gen()
            Sbeta[beta] = rank_select(cand, need)
            if len(Sbeta[beta]) == need or npj >= len(ws):
                break
            npj *= 3
        assert len(Sbeta[beta]) == need, (beta, need, len(Sbeta[beta]))
    print("S_beta chosen (%.1f s)" % (time.time() - t0))
    # targets: x = 1 (x) coev, and the pure tensors 1 (x) v_mu (x) v'_{-mu}
    zero = [(j1, j2) for (j1, j2, beta, m) in blocks if sum(beta) == 0]
    # Laurent window: coefficients of x are bar-invariant with exponents in [-N, N]; those of the pure tensors P_lambda
    # have exponents in [-2N, 0] (t = -1/v, 0 <= h <= 2N); use the window [-LAUR, LAUR] and two extra check points
    LAUR = 2 * N if do_env else N
    npts = 2 * LAUR + 3
    pts = [rnd.randrange(2, P - 1) for _ in range(npts)]
    sols = []         # per point: (a_x, {mu: a_mu})
    supp = []         # per type: blocks (j1, j2) where the vector b_T has a non-zero component (word expansion, point 0)
    for pi, v in enumerate(pts):
        t1 = time.time()
        E = Eval(cs, v)
        shuf = {beta: [E.shuffle_vec(w) for w in S] for beta, S in Sbeta.items()}
        offs = {}
        o = 0
        for (j1, j2, beta, m) in blocks:
            offs[(j1, j2)] = (o, beta)
            o += m
        def coords(vec):
            out = [0] * dim
            byblock = defaultdict(dict)
            for (w, j1, j2), c in vec.items():
                byblock[(j1, j2)][w] = c
            for key, fw in byblock.items():
                if key not in offs:
                    # weight not >= 0 can't happen for weight-0 vectors
                    raise ValueError(key)
                o0, beta = offs[key]
                if sum(beta) == 0:
                    out[o0] = (out[o0] + fw.get((), 0)) % P
                    continue
                for idx, sv in enumerate(shuf[beta]):
                    acc = 0
                    for w, c in fw.items():
                        y = sv.get(w)
                        if y:
                            acc += c * y
                    out[o0 + idx] = acc % P
            return out
        cache = {}
        cols = []
        for T in types:
            tot = defaultdict(int)
            for st, coef in T["combination"]:
                if st not in cache:
                    cache[st] = E.state_vector(st)
                for key, c in cache[st].items():
                    tot[key] = (tot[key] + coef * c) % P
            cols.append(coords(tot))
            if pi == 0:
                cv = cols[-1]
                supp.append(sorted((j1, j2) for (j1, j2), (o0, beta) in offs.items()
                                   if any(cv[o0 + u] for u in range(max(1, sum(Pk(beta)))))))
        # coev
        from sage.all import GF, matrix, vector
        F = GF(P)
        # invariance: Delta(E_i) on V (x) V*, unknowns c_{j1} for the zero-weight pairs
        zpairs = zero
        zidx = {pq: i for i, pq in enumerate(zpairs)}
        rows = []
        # equations indexed by (i, target pair)
        eqs = defaultdict(lambda: [0] * len(zpairs))
        for u, (j1, j2) in enumerate(zpairs):
            for i in range(cs.n):
                t = cs.E1[j1][i]
                if t is not None:
                    eqs[(i, t, j2)][u] = (eqs[(i, t, j2)][u] + 1) % P
                t = cs.E2[j2][i]
                if t is not None:
                    eqs[(i, j1, t)][u] = (eqs[(i, j1, t)][u] + E.vp(cs.pair1[j1][i])) % P
        M = matrix(F, list(eqs.values()))
        K = M.right_kernel().basis()
        assert len(K) == 1, len(K)
        kv = K[0]
        top = zidx[(0, next(j2 for (j1, j2) in zpairs if j1 == 0))]
        kv = kv / kv[top]
        B = matrix(F, cols).transpose()
        xvec = [0] * dim
        for (j1, j2), u in zidx.items():
            xvec[offs[(j1, j2)][0]] = int(kv[u])
        rhs = [vector(F, xvec)]
        env_keys = []
        if do_env:
            for (j1, j2) in zpairs:
                e = [0] * dim
                e[offs[(j1, j2)][0]] = 1
                rhs.append(vector(F, e))
                env_keys.append(j1)
        Bi = B.inverse()
        sols.append([[int(c) for c in (Bi * r)] for r in rhs])
        print("  point %d/%d done (%.1f s)" % (pi + 1, npts, time.time() - t1), flush=True)
    # interpolate in q = v^{-1}: a(q) = sum_h a_h q^h, h = 0..2N (+ check with the extra points)
    from sage.all import GF, PolynomialRing
    F = GF(P)
    R = PolynomialRing(F, "q")
    qs = [F(inv(v)) for v in pts]
    Rv = PolynomialRing(F, "v")
    vs = [F(v) for v in pts]
    def interp(vals):
        """Laurent polynomial in v: returns dict exponent -> coefficient, and a consistency flag"""
        m = 2 * LAUR + 1
        pol = Rv.lagrange_polynomial([(vs[j], F(vals[j]) * vs[j] ** LAUR) for j in range(m)])
        ok = all(pol(vs[j]) == F(vals[j]) * vs[j] ** LAUR for j in range(m, len(vs)))
        out = {}
        for e, c in enumerate(pol.list()):
            c = int(c)
            c = c if c <= P // 2 else c - P
            if c:
                out[e - LAUR] = c
        return out, ok
    nrhs = len(sols[0])
    results = []
    for r in range(nrhs):
        res = []
        for T in range(ntypes):
            coeffs, ok = interp([sols[j][r][T] for j in range(npts)])
            res.append((coeffs, ok))
        results.append(res)
    # compare x with 26's Ext: a_T as a Laurent polynomial in v; q = v^{-1} (sign = -1 per degree)
    def to_ext(lp, qsign):
        """lp: dict v-exponent -> coeff; q = v^{qsign}; E_h = (-1)^h [q^{h-N}] a  (a is bar-invariant; E_T(-q) = q^N a_T)"""
        E = [0] * (2 * N + 1)
        okk = True
        for e, c in lp.items():
            h = e * qsign + N
            if 0 <= h <= 2 * N:
                E[h] += (-1) ** h * c
            else:
                okk = False
        return E, okk
    notlaur = sum(1 for T in range(ntypes) if not results[0][T][1])
    best = None
    for qsign in (-1, 1):
        bad = 0
        tot_by_h = [0] * (2 * N + 1)
        mism = []
        for T in range(ntypes):
            E, okk = to_ext(results[0][T][0], qsign)
            for h in range(2 * N + 1):
                tot_by_h[h] += E[h]
            if not okk or E != exts[T][:2 * N + 1]:
                bad += 1
                mism.append((T, dict(results[0][T][0]), exts[T][:2 * N + 1]))
        print("q = v^%d: x = 1 (x) coev: types whose coefficient is E_T(-q) with 26's Ext: %d / %d; totals %s (sum %d)"
              % (qsign, ntypes - bad, ntypes, tot_by_h, sum(tot_by_h)))
        for m in mism[:4]:
            print("     mismatch type %d: coefficient (v-exponent: c) %s ; 26 Ext %s" % m)
        if best is None or bad < best[0]:
            best = (bad, qsign, tot_by_h)
    print("(interpolation inconsistent, i.e. not a Laurent polynomial in the window: %d)" % notlaur)
    bad, qsign, tot_by_h = best
    out = {"case": case, "p": P, "ntypes": ntypes, "match": ntypes - bad, "qsign": qsign, "terms_by_h": tot_by_h,
           "coefficients_x": [{str(e): c for e, c in results[0][T][0].items()} for T in range(ntypes)]}
    if do_env:
        # per envelope: a_T(mu) ; envelope weight label = B1 index j1 (mu = omega - B1[j1]); |J| = height of B1[j1]
        env = {}
        for r, j1 in enumerate(env_keys, start=1):
            env[str(j1)] = {"beta": list(cs.B1[j1]), "height": sum(cs.B1[j1]),
                            "coeffs": [{str(e): c for e, c in results[r][T][0].items()} for T in range(ntypes)]}
        # P1' at K_0 level: sum_J (-q)^{|J|} c_J a_T(J) = a_T(x)? (c_J = coev coefficient) -- reported via totals
        out["envelopes"] = env
        # check: x = sum_J coev_J * pure_J  => coefficientwise
        print("per-envelope expansions stored for %d weights" % len(env))
    out["B1"] = [list(b) for b in cs.B1]
    out["B2"] = [list(b) for b in cs.B2]
    out["support_blocks"] = supp
    fn = os.path.join(HERE, "27_data", "qgroup_%s.json" % case)
    json.dump(out, open(fn, "w"))
    print("written", fn)


if __name__ == "__main__":
    main()
