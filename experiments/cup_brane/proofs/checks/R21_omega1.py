"""
R21 (referee of 21_koszul_route.md) -- omega_1 checks, independent of 21_omega1.py and of the I-brane.

    python3 R21_omega1.py klrw NMAX        # (A) the model of the basic algebra against klrw (polynomial parameters)
    python3 R21_omega1.py res NMAX [D|-] [NMIN] # (B) minimal graded resolution of L = L_{1..1} over the model B,
                                           #     computed directly (no I-brane), exact over QQ, internal degrees <= D
    python3 R21_omega1.py euler NMAX       # (C) Euler-characteristic identity of the claimed Ext table

Model (21 Prop. 2.1, from 02 Lemmas 2.3/2.6): vertices b in {0,1}^{n+1} minus 0; e_b B e_b' = S a_{bb'}, S = QQ[x_1..x_n]
(deg 2), deg a_{bb'} = Hamming distance, a_{bb'} a_{b'b''} = Q_D a_{bb''}, D = {x : b_x = b''_x != b'_x},
Q_0 = u_1 x_1, Q_x = t_{x,x+1} x_x + t_{x+1,x} x_{x+1}, Q_n = u_n x_n.
(A) checks, in klrw with the two red strands and POLYNOMIAL parameters, on representative states s_b: every 2-cycle
    beta(s_b, s_b') beta(s_b', s_b) equals Q_x e(s_b); every square commutes and equals the long diagram; states with
    equal order bits are isomorphic by degree-0 diagrams; the order bits of a state are realised iff b != 0.
(B) left modules, B acting by left multiplication, maps = right multiplication by elements of e_T B e_T'.
"""
import os
import sys
import random
import itertools
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def log(*a):
    print(*a, flush=True)


def bits_of(order, n):
    """order: list of labels 0..n+1; o_x = 1 iff x left of x+1"""
    pos = {lab: i for i, lab in enumerate(order)}
    return tuple(1 if pos[x] < pos[x + 1] else 0 for x in range(n + 1))


def rep_state(b, n):
    """a linear extension of the oriented path (x -> x+1 if b_x = 1) with 0 before n+1 (greedy, smallest label first)"""
    succ = defaultdict(list)
    indeg = Counter()
    for x in range(n + 1):
        u, v = (x, x + 1) if b[x] else (x + 1, x)
        succ[u].append(v)
        indeg[v] += 1
    avail = sorted(l for l in range(n + 2) if indeg[l] == 0)
    out = []
    while avail:
        l = avail.pop(0)
        out.append(l)
        for v in succ[l]:
            indeg[v] -= 1
            if indeg[v] == 0:
                avail.append(v)
                avail.sort()
    if out.index(0) > out.index(n + 1):
        return None
    return out


# ------------------------------------------------------------------------------------------------ (A) klrw
def check_klrw(nmax):
    from alg import Alg
    from klrw.stable_envelopes import braid_from_marked_state
    for n in range(1, nmax + 1):
        tok = {0: "W1", n + 1: "W%d" % n}
        for c in range(1, n + 1):
            tok[c] = str(c)
        seq0 = " ".join(tok[l] for l in range(n + 2))
        A = Alg(["A", n], seq0)

        def seq(order):
            return " ".join(tok[l] for l in order)

        def beta(o1, o2):
            word = braid_from_marked_state(list(o1), list(o2))
            return A.word(seq(o1), word)

        def dotpos(order, c):
            return order.index(c) + 1

        def Q(order, x):
            e = A.e(seq(order))
            if n == 1:
                return A.u(1) * A.dot(seq(order), dotpos(order, 1))
            if x == 0:
                return A.u(1) * A.dot(seq(order), dotpos(order, 1))
            if x == n:
                return A.u(n) * A.dot(seq(order), dotpos(order, n))
            return A.t(x, x + 1) * A.dot(seq(order), dotpos(order, x)) + A.t(x + 1, x) * A.dot(seq(order), dotpos(order, x + 1))

        # realised order bits
        allstates = [p for p in itertools.permutations(range(n + 2)) if p.index(0) < p.index(n + 1)]
        realised = Counter(bits_of(p, n) for p in allstates)
        Bs = [b for b in itertools.product((0, 1), repeat=n + 1) if any(b)]
        assert set(realised) == set(Bs), "realised order bits != all b != 0"
        reps = {b: rep_state(b, n) for b in Bs}
        assert all(reps[b] is not None and bits_of(reps[b], n) == b for b in Bs)
        # isomorphisms between states with equal bits
        niso = 0
        for p in allstates:
            b = bits_of(p, n)
            r = reps[b]
            if list(p) == r:
                continue
            x = beta(p, r) * beta(r, p)
            assert x == A.e(seq(p)), ("not an isomorphism", p, r)
            niso += 1
        # 2-cycles
        ncyc = 0
        for b in Bs:
            for x in range(n + 1):
                b2 = tuple(bb ^ (1 if i == x else 0) for i, bb in enumerate(b))
                if not any(b2):
                    continue
                cyc = beta(reps[b], reps[b2]) * beta(reps[b2], reps[b])
                assert cyc == Q(reps[b], x) * A.e(seq(reps[b])) or cyc == A.e(seq(reps[b])) * Q(reps[b], x), ("2-cycle", n, b, x, cyc)
                ncyc += 1
        # squares and products of non-backtracking paths
        nsq = 0
        for b in Bs:
            for x, y in itertools.combinations(range(n + 1), 2):
                bx = tuple(bb ^ (i == x) for i, bb in enumerate(b))
                by = tuple(bb ^ (i == y) for i, bb in enumerate(b))
                bxy = tuple(bb ^ (i in (x, y)) for i, bb in enumerate(b))
                if not any(bxy):
                    continue
                long_ = beta(reps[b], reps[bxy])
                for mid in (bx, by):
                    if any(mid):
                        assert beta(reps[b], reps[mid]) * beta(reps[mid], reps[bxy]) == long_, ("square", b, x, y)
                        nsq += 1
        log("n=%d: %d states, %d orientations realised (= 2^(n+1)-1 = %d); %d isomorphisms; %d 2-cycles = Q_x; "
            "%d length-2 non-backtracking paths = long diagram: OK" % (n, len(allstates), len(Bs), 2 ** (n + 1) - 1, niso, ncyc, nsq))


# ------------------------------------------------------------------------------------------------ (B) resolution
def resolution(n, Dmax, seed=1):
    from sage.all import QQ, PolynomialRing, matrix, vector
    rnd = random.Random(seed)
    names = ["x%d" % c for c in range(1, n + 1)]
    S = PolynomialRing(QQ, names) if n > 1 else PolynomialRing(QQ, names[0])
    X = S.gens()

    def rq():
        return QQ(rnd.choice([1, -1]) * rnd.randint(1, 9)) / rnd.randint(1, 5)
    if n == 1:
        u = rq()
        Qf = [u * X[0], u * X[0]]
    else:
        Qf = [rq() * X[0]] + [rq() * X[x - 1] + rq() * X[x] for x in range(1, n)] + [rq() * X[n - 1]]
    Bs = [b for b in itertools.product((0, 1), repeat=n + 1) if any(b)]
    c = tuple([1] * (n + 1))

    def dist(b1, b2):
        return sum(1 for i in range(n + 1) if b1[i] != b2[i])

    def QD(b, bm, b2):
        f = S.one()
        for i in range(n + 1):
            if b[i] == b2[i] != bm[i]:
                f *= Qf[i]
        return f
    mon = {}

    def monos(k):
        if k not in mon:
            if k < 0:
                mon[k] = []
            else:
                mon[k] = [S({tuple(e): 1}) if n > 1 else X[0] ** e[0]
                          for e in itertools.product(range(k + 1), repeat=n) if sum(e) == k]
        return mon[k]

    def coeffs(f, k):
        ms = monos(k)
        return [f.monomial_coefficient(m) for m in ms]
    # a free module: list of generators (vertex T, degree s).  e_b F_m = sum_i S_{k_i} with k_i = (m - s_i - d(b,T_i))/2
    def layout(gens, b, m):
        out = []
        off = 0
        for i, (T, s) in enumerate(gens):
            r = m - s - dist(b, T)
            if r < 0 or r % 2:
                continue
            k = r // 2
            out.append((i, k, off))
            off += len(monos(k))
        return out, off

    def to_vec(elem, gens, b, m):
        """elem: dict i -> polynomial g_i (element sum g_i a_{b T_i} eps_i of e_b F_m)"""
        lay, N = layout(gens, b, m)
        v = [QQ(0)] * N
        for (i, k, off) in lay:
            if i in elem:
                for j, cc in enumerate(coeffs(elem[i], k)):
                    v[off + j] = cc
        return v

    def from_vec(v, gens, b, m):
        lay, N = layout(gens, b, m)
        out = {}
        for (i, k, off) in lay:
            f = sum((v[off + j] * mm for j, mm in enumerate(monos(k))), S.zero())
            if f != 0:
                out[i] = f
        return out

    def left_mult(b2, b, elem, gens):
        """a_{b2 b} * (element of e_b F): factor Q_D(b2, b, T_i)"""
        return {i: f * QD(b2, b, gens[i][0]) for i, f in elem.items()}

    def apply_d(elem, b, gens_src, dmap):
        """elem of e_b F_src (dict i -> f), dmap[i] = image of generator i: dict j -> g_j (element of e_{T_i} F_tgt)"""
        out = defaultdict(lambda: S.zero())
        for i, f in elem.items():
            Ti = gens_src[i][0]
            for j, g in dmap[i].items():
                out[j] += f * g * QD(b, Ti, gens_tgt_holder[0][j][0])
        return {j: f for j, f in out.items() if f != 0}
    gens_tgt_holder = [None]
    ext = Counter()          # (h, b, m) -> number of generators of F_h
    F0 = [(c, 0)]
    ext[(0, c, 0)] = 1
    # K_0 = kernel of F_0 -> L: everything except (c, 0)
    gens_h = F0
    d_h = None                # map F_h -> F_{h-1}
    gens_prev = None
    h = 0
    while True:
        # kernel K_h of d_h (or of the augmentation for h = 0), per (b, m), as a basis of vectors
        K = {}
        for m in range(0, Dmax + 1):
            for b in Bs:
                lay, N = layout(gens_h, b, m)
                if N == 0:
                    continue
                if h == 0:
                    if (b, m) == (c, 0):
                        continue
                    K[(b, m)] = matrix(QQ, [[QQ(1) if j == i else QQ(0) for j in range(N)] for i in range(N)])
                    continue
                gens_tgt_holder[0] = gens_prev
                rows = []
                for idx in range(N):
                    v = [QQ(0)] * N
                    v[idx] = QQ(1)
                    el = from_vec(v, gens_h, b, m)
                    img = apply_d(el, b, gens_h, d_h)
                    rows.append(to_vec(img, gens_prev, b, m))
                Ntgt = layout(gens_prev, b, m)[1]
                M = matrix(QQ, N, Ntgt, rows) if Ntgt else matrix(QQ, N, 0)
                ker = M.left_kernel().basis_matrix()
                if ker.nrows():
                    K[(b, m)] = ker
        # generators of K_h: K_m(b) modulo sum over neighbours b' of a_{b b'} K_{m-1}(b')
        new = []
        newd = []
        for m in range(0, Dmax + 1):
            for b in Bs:
                if (b, m) not in K:
                    continue
                Km = K[(b, m)]
                sub = []
                for x in range(n + 1):
                    b1 = tuple(bb ^ (i == x) for i, bb in enumerate(b))
                    if not any(b1) or (b1, m - 1) not in K:
                        continue
                    for row in K[(b1, m - 1)].rows():
                        el = from_vec(list(row), gens_h, b1, m - 1)
                        sub.append(to_vec(left_mult(b, b1, el, gens_h), gens_h, b, m))
                N = Km.ncols()
                Msub = matrix(QQ, len(sub), N, sub) if sub else matrix(QQ, 0, N)
                rs = Msub.rank()
                full = Msub.stack(Km)
                assert full.rank() == Km.rank(), "B_1 K_{m-1} not inside K_m"
                need = Km.rank() - rs
                if need:
                    cur = Msub
                    for row in Km.rows():
                        test = cur.stack(matrix(QQ, [list(row)]))
                        if test.rank() > cur.rank():
                            cur = test
                            new.append((b, m))
                            newd.append(from_vec(list(row), gens_h, b, m))
                            if cur.rank() == Km.rank():
                                break
                    ext[(h + 1, b, m)] += need
        if not new:
            break
        gens_prev, gens_h = gens_h, new
        d_h = newd
        h += 1
        if h > 3 * n + 4:
            break
    return ext, Bs, c


def claimed(b):
    z = sum(1 for x in b if x == 0)
    o = sum(b)
    return Counter({z + 2 * j: 1 for j in range(o)})


def run_res(nmax, D=None, nmin=1):
    for n in range(nmin, nmax + 1):
        Dm = D if D is not None else 2 * n + 2
        ext, Bs, c = resolution(n, Dm)
        bad = []
        offdiag = [(hh, b, m, k) for (hh, b, m), k in ext.items() if k and m != hh]
        for b in Bs:
            got = Counter()
            for (hh, bb, m), k in ext.items():
                if bb == b and k:
                    got[hh] += k
            if got != claimed(b):
                bad.append((b, dict(got), dict(claimed(b))))
        tot = sum(ext.values())
        log("n=%d (internal degrees <= %d): %d generators in all; off-diagonal (m != h): %d; "
            "Ext(L, L_b) = t^z(b)(1+...+t^(2|b|-2)) for all %d types: %s %s" % (
                n, Dm, tot, len(offdiag), len(Bs), not bad, bad[:3]))
        log("   Ext(L, L) = %s" % dict(sorted((hh, k) for (hh, b, m), k in ext.items() if b == c)))


def run_euler(nmax):
    from sage.all import QQ, PolynomialRing
    R = PolynomialRing(QQ, "t")
    t = R.gen()
    for n in range(1, nmax + 1):
        Bs = [b for b in itertools.product((0, 1), repeat=n + 1) if any(b)]
        c = tuple([1] * (n + 1))
        ok = True
        for T in Bs:
            num = R.zero()
            for b in Bs:
                E = sum(k * (-t) ** e for e, k in claimed(b).items())
                num += E * t ** sum(1 for i in range(n + 1) if T[i] != b[i])
            want = (1 - t ** 2) ** n if T == c else R.zero()
            if num != want:
                ok = False
        log("n=%d: sum_b E_b(-t) t^d(T,b) / (1-t^2)^n = delta_{T,cover} for all T: %s" % (n, ok))


if __name__ == "__main__":
    what = sys.argv[1]
    nmax = int(sys.argv[2])
    if what == "klrw":
        check_klrw(nmax)
    elif what == "res":
        run_res(nmax, int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] != '-' else None,
                int(sys.argv[4]) if len(sys.argv) > 4 else 1)
    elif what == "euler":
        run_euler(nmax)
