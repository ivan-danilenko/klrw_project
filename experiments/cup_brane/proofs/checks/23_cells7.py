"""
23, round 7 -- the cell method (23 section 20.0) for all minuscule cases: components of the GT zero fibre Lambda in T^*X
whose Bruhat-maximal fixed point is the chart point p (= the N-dimensional components of Lambda over the repelling cell of
p).  Same algorithm as 23_gtstrat2.py (support strata of the base coordinates, unimodular torus normalisation, linear
elimination of fibre variables with unit coefficients, splitting of factorising equations, minimal primes over GF(P),
projection K, duplicate removal by the reduced Groebner basis of K), with these changes:

  * charts:  A K N S        Gr(K,N) at e_S (S like 456); GT equations in the cyclic form (char. polynomial of the
                            k x k matrix B Psi[:, :m] U[:m, :], identical coefficients to the m x m leading block of x);
             Dspin N SIGNS  OGr(N,2N), 23_gtchart.chart_Dspin (unchanged);
             Dq N s         the quadric Q^{2N-2} (D_N omega_1) at e_s, s in +-1..+-N; equations of 23_gtD.py
                            (principal minors of exp(z x) = 1 + z x + z^2 x^2/2 on the isotropic flags, x = u ^ w), in the
                            2 x 2 form of the matrix determinant lemma;
             E6 i           the Cayley plane E_6/P_1 at the fixed point of weight index i (23_e6.py);
  * every support/minor stratum is one task, run in its own process with a time limit (--task-timeout S); unfinished
    tasks are listed in the output ("unfinished") instead of blocking the cell; --tasks FILE runs only the tasks listed
    in FILE (JSON list of [support, zero-minor indices or null]);
  * --zsep: one Rabinowitsch variable for the product of the support coordinates and one for each inverted minor
    (instead of one variable for the product of all of them);
  * --minors-from S as in 23_gtstrat2 (type A: all minors of size >= 2 of the base matrix = the Pluecker coordinates;
    spinor: Pfaffians of the principal even submatrices of size >= 4; quadric: the coordinate of e_{-s}); --lazy likewise.

    sage -python 23_cells7.py CHART... --cell --char 32003 [--split] [--workers W] [--task-timeout S] [--zsep]
                              [--minors-from S] [--lazy] [--json OUT] [--jsonl OUT]

Output per component: support, forest size, dim K, smooth at p, reduced Groebner basis of the ideal of K in the chart.
"""
import sys
import json
import time
import itertools
import importlib.util
import os
import multiprocessing as mp
from collections import Counter
from sage.all import QQ, ZZ, GF, PolynomialRing, matrix
from sage.libs.singular.function_factory import singular_function, lib

lib("primdec.lib")
minAssGTZ = singular_function("minAssGTZ")
equidimMax = singular_function("equidimMax")
HERE = os.path.dirname(os.path.abspath(__file__))


def _imp(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------------------------------------------ charts
def charcoeffs(M):
    n = M.nrows()
    cp = M.charpoly()
    return [cp[n - j] for j in range(1, n + 1)]


def chart_A(k, n, S, K0):
    """Gr(k,n) at e_S; returns ring, base, fibre, equations, base weights, attracting base coordinates, minors"""
    I = sorted(S)
    J = [j for j in range(n) if j not in I]
    names = ["a%d_%d" % (j, i) for j in J for i in range(k)] + ["b%d_%d" % (i, j) for i in range(k) for j in range(n - k)]
    R = PolynomialRing(K0, names, order="degrevlex")
    g = R.gens()
    A = matrix(R, n - k, k, g[: (n - k) * k])
    B = matrix(R, k, n - k, g[(n - k) * k:])
    U = matrix(R, n, k)
    for a, i in enumerate(I):
        U[i, a] = 1
    for b, j in enumerate(J):
        for a in range(k):
            U[j, a] = A[b, a]
    Psi = matrix(R, n - k, n)
    for b, j in enumerate(J):
        Psi[b, j] = 1
    for a, i in enumerate(I):
        for b in range(n - k):
            Psi[b, i] = -A[b, a]
    eqs = []
    for m in range(1, n):
        M = B * Psi.matrix_from_columns(list(range(m))) * U.matrix_from_rows(list(range(m)))
        eqs += [e for e in charcoeffs(M) if e != 0]
    base = list(g[: (n - k) * k])
    fib = list(g[(n - k) * k:])
    W = []
    att = []
    for b, j in enumerate(J):
        for a, i in enumerate(I):
            v = [0] * n
            v[j] += 1
            v[i] -= 1
            W.append(v)
            if j > i:                      # <lambda, eps_j - eps_i> = j - i > 0: attracting
                att.append(A[b, a])
    minors = []
    for r_ in range(2, min(n - k, k) + 1):
        minors += [mm for mm in A.minors(r_)]
    return R, base, fib, eqs, W, att, minors


def chart_Dspin(n, signs, K0):
    GC = _imp("gc", "23_gtchart.py")
    R, base, fib, eqs, rep, att = GC.chart_Dspin(n, signs, False)
    Rp = R.change_ring(K0)
    eqs = [Rp(e) for e in eqs]
    base = [Rp(v) for v in base]
    fib = [Rp(v) for v in fib]
    att = [Rp(v) for v in att]
    W = []
    for i in range(n):
        for j in range(i + 1, n):
            v = [0] * n
            v[i] -= signs[i]
            v[j] -= signs[j]
            W.append(v)
    Am = matrix(Rp, n, n)
    c_ = 0
    for i in range(n):
        for j in range(i + 1, n):
            Am[i, j], Am[j, i] = base[c_], -base[c_]
            c_ += 1
    minors = []
    for r_ in range(4, n + 1, 2):
        for sub_ in itertools.combinations(range(n), r_):
            minors.append(Am.matrix_from_rows_and_columns(list(sub_), list(sub_)).pfaffian())
    return Rp, base, fib, eqs, W, att, minors


def chart_Dq(n, s, K0):
    """Q^{2n-2} at e_s (23_gtD.py chart): u = e_s + sum_j a_j e_j + c e_{-s}, c = -sum_{j>0, j != |s|} a_j a_{-j};
    w = sum_j b_j e_j + d e_{-s}, d = -sum_j a_j b_{-j}; x = u ^ w (x(v) = <v,w>u - <v,u>w), x^3 = 0;
    GT: det of the compression of g = 1 + zx + z^2 x^2 / 2 to F_i = <e_1..e_i> (i = 1..n) and <e_1..e_{n-1}, e_{-n}>
    is identically 1 in z.  With q = <w,w> and x^2 = -q u <u, .>:  g = 1 + u (z Gw - (z^2/2) q Gu)^T - z w (Gu)^T, so
    det(P g P) = det(1_2 + [P(z Gw - z^2 q Gu / 2), -z P Gu]^T [Pu, Pw])  (matrix determinant lemma)."""
    L = list(range(1, n + 1)) + [-i for i in range(n, 0, -1)]
    idx = {l: i for i, l in enumerate(L)}
    others = [j for j in L if j not in (s, -s)]
    nm = lambda j: str(j).replace("-", "m")
    names = ["a%s" % nm(j) for j in others] + ["b%s" % nm(j) for j in others] + ["z"]
    R = PolynomialRing(K0, names, order="degrevlex")
    a = dict(zip(others, R.gens()[:len(others)]))
    b = dict(zip(others, R.gens()[len(others):2 * len(others)]))
    z = R.gens()[-1]
    NN = 2 * n
    u = [R(0)] * NN
    w = [R(0)] * NN
    u[idx[s]] = R(1)
    for j in others:
        u[idx[j]] = a[j]
        w[idx[j]] = b[j]
    u[idx[-s]] = -sum(a[j] * a[-j] for j in others if j > 0)
    w[idx[-s]] = -sum(a[j] * b[-j] for j in others)
    Gu = [u[idx[-l]] for l in L]           # (G u)_l = u_{-l}
    Gw = [w[idx[-l]] for l in L]
    q = sum(w[idx[l]] * w[idx[-l]] for l in L)
    flags = [[k for k in range(1, i + 1)] for i in range(1, n + 1)] + [list(range(1, n)) + [-n]]
    eqs = []
    for F in flags:
        rows = [idx[l] for l in F]
        X1 = [z * Gw[r] - z ** 2 * q * Gu[r] / 2 for r in rows]
        X2 = [-z * Gu[r] for r in rows]
        Pu = [u[r] for r in rows]
        Pw = [w[r] for r in rows]
        M = matrix(R, [[sum(x * y for x, y in zip(X1, Pu)), sum(x * y for x, y in zip(X1, Pw))],
                       [sum(x * y for x, y in zip(X2, Pu)), sum(x * y for x, y in zip(X2, Pw))]])
        dm = (matrix.identity(R, 2) + M).det() - 1
        byz = {}
        nv = R.ngens()
        for mon, cf in dm.dict().items():
            ml = list(mon)
            e = ml[nv - 1]
            byz.setdefault(e, R(0))
            byz[e] += cf * R.monomial(*(ml[:nv - 1] + [0]))
        eqs += [f for f in byz.values() if f != 0]
    Rs = PolynomialRing(K0, names[:-1], order="degrevlex")
    phi = R.hom(list(Rs.gens()) + [0], Rs)
    eqs = [phi(f) for f in eqs]
    eqs = [f for f in eqs if f != 0]
    base = list(Rs.gens()[:len(others)])
    fib = list(Rs.gens()[len(others):])
    lam = {}
    for i in range(1, n + 1):
        lam[i] = i - n - 1
        lam[-i] = -(i - n - 1)
    W = []
    att = []
    for j, v in zip(others, base):
        wv = [0] * n
        wv[abs(j) - 1] += 1 if j > 0 else -1
        wv[abs(s) - 1] -= 1 if s > 0 else -1
        W.append(wv)
        if lam[j] - lam[s] > 0:
            att.append(v)
    minors = [Rs(phi(u[idx[-s]]))]        # the coordinate of e_{-s}
    return Rs, base, fib, eqs, W, att, minors


def chart_E6(i, K0):
    E6 = _imp("e6", "23_e6.py")
    return E6.chart(i, K0)



def dual_map(a0, base, fib, R0, argv):
    """fibre coordinate dual to each base coordinate (canonical coordinates of the chart; see 23_conormal.py)"""
    if a0 == "A":
        k, n = int(argv[1]), int(argv[2])
        S = [int(ch) - 1 for ch in argv[3]]
        J = [j for j in range(n) if j not in S]
        d = {}
        for i in range(k):
            for jp in range(n - k):
                d[str(R0("a%d_%d" % (J[jp], i)))] = R0("b%d_%d" % (i, jp))
        return d
    if a0 == "Dq":
        d = {}
        for a in base:
            j = int(str(a)[1:].replace("m", "-"))
            d[str(a)] = R0("b%s" % str(-j).replace("-", "m"))
        return d
    return {str(a): b for a, b in zip(base, fib)}


def conormal_ok(Kgens, base, eqs_full, dual, R0, K0):
    """T^*_K X in Lambda: every GT equation with B = sum_i s_i grad f_i reduces to 0 modulo I(K) (23_conormal.py)"""
    m = len(Kgens)
    S = PolynomialRing(K0, [str(v) for v in base] + ["s%d" % i for i in range(max(m, 1))], order="degrevlex")
    fK = [S(g) for g in Kgens]
    sv = [S("s%d" % i) for i in range(m)]
    img = {}
    for v in base:
        img[str(v)] = S(str(v))
    sc = {}
    if str(base[0]).count("_") >= 5:          # E_6 chart: canonical pairing has the constants <E_{-g}, E_g>
        E6m = _imp("e6", "23_e6.py")
        sc = {str(a): K0(E6m.pairing_scale(str(a))) for a in base}
    for a in base:
        img[str(dual[str(a)])] = sum((sv[i] * fK[i].derivative(S(str(a))) for i in range(m)), S(0)) * (1 / sc[str(a)] if str(a) in sc else 1)
    phi = R0.hom([img.get(str(v), S(0)) for v in R0.gens()], S)
    IK = S.ideal(fK) if fK else S.ideal([S(0)])
    return all(IK.reduce(phi(g)) == 0 for g in eqs_full)


# ------------------------------------------------------------------------------------------------ strata
def snf_ones(M, LATINV):
    if M.nrows() == 0:
        return True
    C = M * LATINV
    assert all(x in ZZ for x in C.list())
    C = C.change_ring(ZZ)
    D = C.smith_form()[0]
    r = C.rank()
    return r == M.nrows() and all(D[i, i] == 1 for i in range(r))


def choose_F(Sup, W, LATINV):
    F = []
    for e in Sup:
        trial = F + [e]
        M = matrix(ZZ, [W[x] for x in trial])
        if M.rank() == len(trial) and snf_ones(M, LATINV):
            F = trial
    rkS = matrix(ZZ, [W[x] for x in Sup]).rank() if Sup else 0
    assert len(F) == rkS, "no unimodular maximal normalisation set for %s" % (Sup,)
    return F


def decompose(R, gens, target):
    I = R.ideal(gens)
    if I.is_one():
        return []
    d = I.dimension()
    if d < target:
        return []
    assert d == target, "dimension %d > target %d" % (d, target)
    E = R.ideal(equidimMax(I))
    return [R.ideal(P) for P in minAssGTZ(E)]


CTX = {}


def do_task(task):
    """one stratum: (support, Mspec) -> list of components (dicts)"""
    C = CTX
    K0, R0, base, fib, eqs, W, W0, MINORS = C["K0"], C["R0"], C["base"], C["fib"], C["eqs"], C["W"], C["W0"], C["MINORS"]
    N, split, lazy, zsep, nolin = C["N"], C["split"], C["lazy"], C["zsep"], C["nolin"]
    Sup, Mspec = task
    Sup = tuple(Sup)
    F = C["FOF"][Sup]
    rest = [e for e in Sup if e not in F]
    target = N - len(F)
    fibn = [str(v) for v in fib]
    inv_minors = [] if Mspec is None or lazy else list(Mspec[1])
    zper = C.get("zper", False)
    znames = ["z"] + (["zm%d" % i for i in inv_minors] if zsep else []) + (["i_" + e for e in rest] if zper else [])
    Rs = PolynomialRing(K0, ["c_" + e for e in rest] + fibn + znames, order="degrevlex")
    gs = Rs.gens()
    sub = {}
    for v in base:
        sv = str(v)
        if sv in F:
            sub[v] = Rs(1)
        elif sv in rest:
            sub[v] = gs[rest.index(sv)]
        else:
            sub[v] = Rs(0)
    for i, v in enumerate(fib):
        sub[v] = gs[len(rest) + i]
    for v in C.get("zero_fib", []):
        sub[v] = Rs(0)
    phi = R0.hom([sub[v] for v in R0.gens()], Rs)
    E = [phi(e) for e in eqs]
    E = [e for e in E if e != 0]
    z = gs[len(rest) + len(fibn)]
    prodr = Rs(1)
    for i in range(len(rest)):
        prodr *= gs[i]
    zrels = []
    nonzero_check = []
    if Mspec is not None:
        E += [phi(MINORS[i]) for i in Mspec[0]]
        for t_, i in enumerate(Mspec[1]):
            if lazy:
                nonzero_check.append(phi(MINORS[i]))
            elif zsep:
                zrels.append(gs[len(rest) + len(fibn) + 1 + t_] * phi(MINORS[i]) - 1)
            else:
                prodr *= phi(MINORS[i])
    bv = list(gs[len(rest): len(rest) + len(fibn)])
    if C.get("csubA") is not None and Mspec is not None and zsep and not lazy and C["csubA"] in Mspec[1]:
        # --csub (type A, generalising round 3): on a stratum where the k x k minor A' = A[rows 1..k] is inverted (by its
        # own Rabinowitsch variable zm), use C' = A'B as fibre coordinates: B = adj(A') C' zm (an isomorphism over the
        # stratum, so the components and their projections K are unchanged).  Then the leading m x m blocks of x for
        # m <= k are the leading blocks of C' (when the cell point is the top {n-k+1..n}).
        kk, nk = C["kn"]
        Asl = matrix(Rs, nk, kk, [sub[v] for v in base])
        Ap = Asl.matrix_from_rows(list(range(kk)))
        zm = gs[len(rest) + len(fibn) + 1 + list(Mspec[1]).index(C["csubA"])]
        Cm = matrix(Rs, kk, nk, bv)
        Bnew = Ap.adjugate() * Cm * zm
        bsub = {bv[i * nk + j]: Bnew[i, j] for i in range(kk) for j in range(nk)}
        E = [Rs(e.subs(bsub)) for e in E]
        E = [e for e in E if e != 0]
    cvars = list(gs[:len(rest)])
    base_prod = Rs(1)
    for c in cvars:
        base_prod *= c
    inv = {}
    ivars = list(gs[len(gs) - len(rest):]) if zper else []
    for ci_, c in enumerate(cvars):
        inv[c] = ivars[ci_] if zper else z * (prodr // c)

    def isunit(f):
        return f.is_constant() or (len(f.monomials()) == 1 and all(v in cvars or v == z or v in ivars for v in f.variables()))

    def linelim(E, elim_b):
        E = list(E)
        elim_b = list(elim_b)
        changed = not nolin
        while changed:
            changed = False
            for ei, e in enumerate(E):
                for b in bv:
                    if b in elim_b or e.degree(b) != 1:
                        continue
                    co = e.coefficient({b: 1})
                    if co.is_zero() or len(co.monomials()) != 1 or any(v not in cvars for v in co.variables()):
                        continue
                    cinv = Rs(1) / co.lc()
                    for v in co.variables():
                        cinv *= inv[v] ** co.degree(v)
                    val = -(e - co * b) * cinv
                    E = [Rs(f.subs({b: val})) for k2, f in enumerate(E) if k2 != ei]
                    E = [f for f in E if f != 0]
                    elim_b.append(b)
                    changed = True
                    break
                if changed:
                    break
        return E, elim_b

    def branches(E, elim_b, depth=0):
        E, elim_b = linelim(E, elim_b)
        if split and depth < 12:
            for ei, f in enumerate(E):
                facs = [g for g, _ in f.factor() if not isunit(g)]
                if len(facs) > 1:
                    out_ = []
                    for g in facs:
                        out_ += branches(E[:ei] + [g] + E[ei + 1:], elim_b, depth + 1)
                    return out_
                if len(facs) == 1 and facs[0] != f and not isunit(facs[0]):
                    E = E[:ei] + [facs[0]] + E[ei + 1:]
        return [(E, elim_b)]
    leaves = branches(E, [])
    primes_all = []
    nz = len(znames)
    for (EL, elim_b) in leaves:
        nelim = len(elim_b)
        gens = ([z - 1] + [c * iv - 1 for c, iv in zip(cvars, ivars)] if zper else [z * prodr - 1]) + zrels + EL
        for P in decompose(Rs, gens, target + nelim):
            if any(P.reduce(m) == 0 for m in nonzero_check):
                continue
            if P.dimension() - nelim == target and not any(P == Q for Q, _ in primes_all):
                primes_all.append((P, nelim))
    out = []
    for P, nelim in primes_all:
        elim = P.elimination_ideal(bv + list(gs[len(rest) + len(fibn):]))
        MF = matrix(QQ, [W[f] for f in F]) if F else matrix(QQ, 0, len(W0[0]))
        Rl = PolynomialRing(K0, [str(v) for v in base] + ["w"], order="degrevlex")
        av = {str(v): Rl.gen(i) for i, v in enumerate(base)}
        wv = Rl.gen(len(base))
        imgs = []
        for e in rest:
            c = MF.solve_left(matrix(QQ, [W[e]]))[0] if F else []
            assert all(x in ZZ for x in c)
            num, dn = av[e], Rl(1)
            for f, cf in zip(F, c):
                cf = int(cf)
                if cf > 0:
                    dn *= av[f] ** cf
                elif cf < 0:
                    num *= av[f] ** (-cf)
            imgs.append((num, dn))
        gl = []
        for f in elim.gens():
            if f == 0:
                continue
            Dg = max([0] + [f.degree(Rs.gen(i)) for i in range(len(rest))])
            tot = Rl(0)
            for mono, coef in f.dict().items():
                term = Rl(coef)
                for i in range(len(rest)):
                    term *= imgs[i][0] ** mono[i] * imgs[i][1] ** (Dg - mono[i])
                tot += term
            gl.append(tot)
        den = Rl(1)
        for e in Sup:
            den *= av[e]
        zeros = [av[str(v)] for v in base if str(v) not in Sup]
        KI = Rl.ideal(gl + zeros + [wv * den - 1]).elimination_ideal([wv])
        Ra = PolynomialRing(K0, [str(v) for v in base], order="degrevlex")
        KI = Ra.ideal([Ra(str(f)) for f in KI.gens()])
        dimK = KI.dimension()
        gb = [str(f) for f in KI.groebner_basis()]
        lin = all(Ra(f).degree() <= 1 for f in gb)
        if any(o["K"] == gb for o in out):
            continue
        out.append(dict(support=list(Sup), forest=len(F), dimK=int(dimK), smooth=bool(lin), K=gb,
                        minors_zero=None if Mspec is None else [int(i) for i in Mspec[0]]))
    return out


def _child(task, conn):
    try:
        t0 = time.time()
        res = do_task(task)
        conn.send(("ok", res, time.time() - t0))
    except Exception as ex:          # report, do not hide
        conn.send(("error", repr(ex), 0))
    conn.close()


def run_tasks(tasks, nw, tmax, JL, label):
    """run tasks in forked processes, at most nw at a time, each with time limit tmax (None = no limit)"""
    ctx = mp.get_context("fork")
    pending = list(tasks)
    running = []
    done, unfinished, errors = [], [], []
    while pending or running:
        while pending and len(running) < nw:
            task = pending.pop(0)
            a, b = ctx.Pipe(duplex=False)
            p = ctx.Process(target=_child, args=(task, b))
            p.start()
            running.append((p, a, task, time.time()))
        time.sleep(0.05)
        still = []
        for (p, a, task, ts) in running:
            if a.poll():
                st, res, dt = a.recv()
                p.join()
                if st == "ok":
                    done.append((task, res, dt))
                    if JL is not None:
                        JL.write(json.dumps(dict(task=[list(task[0]), None if task[1] is None else [list(task[1][0]), list(task[1][1])]],
                                                 dt=round(dt, 1), comps=res)) + "\n")
                        JL.flush()
                    if dt > 20:
                        print("    slow task %s: %.0fs, %d components" % (task_str(task), dt, len(res)))
                        sys.stdout.flush()
                else:
                    errors.append((task, res))
                    print("    ERROR in task %s: %s" % (task_str(task), res))
                    sys.stdout.flush()
            elif tmax is not None and time.time() - ts > tmax:
                p.kill()
                p.join()
                unfinished.append(task)
                print("    UNFINISHED task %s (> %.0fs)" % (task_str(task), tmax))
                sys.stdout.flush()
            elif not p.is_alive() and not a.poll():
                p.join()
                errors.append((task, "died"))
                print("    task %s died" % task_str(task))
            else:
                still.append((p, a, task, ts))
        running = still
    return done, unfinished, errors


def task_str(task):
    return "%s%s" % (list(task[0]), "" if task[1] is None else " zero minors %s" % (list(task[1][0]),))


def main():
    a = sys.argv[1:]
    t0 = time.time()
    p_ = int(a[a.index("--char") + 1]) if "--char" in a else 32003
    K0 = GF(p_)
    if a[0] == "A":
        k, n = int(a[1]), int(a[2])
        S = [int(ch) - 1 for ch in a[3]]
        R0, base, fib, eqs, W0, att, MINORS = chart_A(k, n, S, K0)
        N = k * (n - k)
        tag = "A_%d_%d_%s" % (k, n, a[3])
    elif a[0] == "Dspin":
        n = int(a[1])
        signs = [1 if ch == "+" else -1 for ch in a[2]]
        R0, base, fib, eqs, W0, att, MINORS = chart_Dspin(n, signs, K0)
        N = n * (n - 1) // 2
        tag = "Dspin_%d_%s" % (n, a[2])
    elif a[0] == "Dq":
        n = int(a[1])
        s = int(a[2])
        R0, base, fib, eqs, W0, att, MINORS = chart_Dq(n, s, K0)
        N = 2 * n - 2
        tag = "Dq_%d_%+d" % (n, s)
    elif a[0] == "E6":
        R0, base, fib, eqs, W0, att, MINORS = chart_E6(int(a[1]), K0)
        N = 16
        tag = "E6_%s" % a[1]
    else:
        raise SystemExit("unknown chart")
    cellzero = list(att) if "--cell" in a else []
    eqs_full = list(eqs)
    zero_fib = []
    if "--slicefib" in a:
        # every component over the cell contains the conormal of the cell in its fibres (T^*_K X = T^*_K(cell) x
        # (conormal directions) over the chart, K inside the cell's closure): set the fibre coordinates dual to the
        # attracting base coordinates to 0; target dimension N - |att|; every component found is verified afterwards
        dual0 = dual_map(a[0], base, fib, R0, a)
        zero_fib = [dual0[str(v)] for v in att]
        zsub = {v: R0(0) for v in zero_fib}
        eqs = [e.subs(zsub) for e in eqs]
        eqs = [e for e in eqs if e != 0]
        fib = [v for v in fib if v not in zero_fib]
    if "--cell" in a:
        tag += "_cell"
    tag += "_char%d" % p_
    W = {str(v): W0[i] for i, v in enumerate(base)}
    L = matrix(ZZ, W0).row_module()
    Bm = matrix(ZZ, L.basis())
    BmQ = Bm.change_ring(QQ)
    LATINV = BmQ.transpose() * (BmQ * BmQ.transpose()).inverse()
    cells = [str(v) for v in base if v not in cellzero]
    zero_always = [str(v) for v in cellzero]
    mfrom = int(a[a.index("--minors-from") + 1]) if "--minors-from" in a else None
    print("%s: %d base coordinates on the stratification (%d fixed to 0), %d fibre, %d equations, target dim %d, "
          "%d minors" % (tag, len(cells), len(zero_always), len(fib), len(eqs), N, len(MINORS)))
    sys.stdout.flush()
    FOF = {}
    for size in range(len(cells) + 1):
        for Sup in itertools.combinations(cells, size):
            FOF[Sup] = choose_F(list(Sup), W, LATINV)
    CTX.update(dict(K0=K0, R0=R0, base=base, fib=fib, eqs=eqs, W=W, W0=W0, MINORS=MINORS, N=N - len(zero_fib), FOF=FOF,
                    zero_fib=zero_fib,
                    split="--split" in a, lazy="--lazy" in a, zsep="--zsep" in a, nolin="--nolin" in a, zper="--zper" in a))
    if "--csub" in a and a[0] == "A" and not zero_fib:          # --csub needs all fibre coordinates
        # index of the minor det A[rows 0..k-1, all columns] in MINORS (sizes 2..k-1 first, then the k x k minors with
        # row subsets in lexicographic order: the first k x k minor)
        from math import comb
        nk_, k_ = n - k, k
        idx = sum(comb(nk_, r_) * comb(k_, r_) for r_ in range(2, k_))
        Am_ = matrix(R0, nk_, k_, list(base))
        assert MINORS[idx] == Am_.matrix_from_rows(list(range(k_))).det()
        CTX["csubA"] = idx
        CTX["kn"] = (k_, nk_)
    nw = int(a[a.index("--workers") + 1]) if "--workers" in a else 1
    tmax = float(a[a.index("--task-timeout") + 1]) if "--task-timeout" in a else None
    JL = open(a[a.index("--jsonl") + 1], "a") if "--jsonl" in a else None
    only = None
    if "--tasks" in a:
        only = [(tuple(t[0]), None if t[1] is None else (tuple(t[1][0]), tuple(t[1][1])))
                for t in json.load(open(a[a.index("--tasks") + 1]))]
    minsize = int(a[a.index("--min-size") + 1]) if "--min-size" in a else 0
    maxsize = int(a[a.index("--max-size") + 1]) if "--max-size" in a else len(cells)
    comps, unfinished, errors = [], [], []
    ntask = 0
    zs0 = {v: R0(0) for v in R0.gens()}
    for size in range(minsize, maxsize + 1):
        tsize = time.time()
        tasks = []
        for Sup in itertools.combinations(cells, size):
            if mfrom is None or size < mfrom:
                tasks.append((Sup, None))
                continue
            zs = {v: (v if str(v) in Sup else R0(0)) for v in R0.gens()}
            rel = [i for i, m in enumerate(MINORS) if m.subs(zs) != 0 and len(m.subs(zs).monomials()) > 1]
            for r_ in range(len(rel) + 1):
                for Z in itertools.combinations(rel, r_):
                    tasks.append((Sup, (tuple(Z), tuple(i for i in rel if i not in Z))))
        if only is not None:
            tasks = [t for t in tasks if t in only]
        ntask += len(tasks)
        done, unf, err = run_tasks(tasks, nw, tmax, JL, tag)
        for (task, res, dt) in done:
            comps.extend(res)
        unfinished += unf
        errors += err
        print("support size %d: %d tasks, %d components so far (+%d), unfinished %d  [%.0fs, this size %.0fs]" % (
            size, len(tasks), len(comps), sum(len(r) for _, r, _ in done), len(unf), time.time() - t0, time.time() - tsize))
        sys.stdout.flush()
    if zero_fib:
        good, fake = [], []
        for o in comps:
            (good if conormal_ok(o["K"], base, eqs_full, dual0, R0, K0) else fake).append(o)
        print("--slicefib: %d components verified (T^*_K X in Lambda), %d discarded" % (len(good), len(fake)))
        comps = good
    comps.sort(key=lambda o: (len(o["support"]), o["support"], o["K"]))
    c = Counter((o["dimK"], o["smooth"]) for o in comps)
    print("%s: %d tasks; components with p_max = p: %d; unfinished tasks %d; errors %d" % (
        tag, ntask, len(comps), len(unfinished), len(errors)))
    print("by dim K (all): %s" % [sum(v for (dk, s), v in c.items() if dk == q) for q in range(N + 1)])
    print("by dim K (smooth at p): %s" % [c.get((q, True), 0) for q in range(N + 1)])
    print("total %.0fs" % (time.time() - t0))
    if "--json" in a:
        json.dump(dict(tag=tag, N=N, anames=[str(v) for v in base], comps=comps,
                       unfinished=[[list(t[0]), None if t[1] is None else [list(t[1][0]), list(t[1][1])]] for t in unfinished],
                       errors=[[task_str(t), str(e)] for t, e in errors]),
                  open(a[a.index("--json") + 1], "w"), indent=0)


if __name__ == "__main__":
    main()
