"""
R23g (referee of 23 round 7) -- my own cell decomposition, written without looking at 23_cells7.py's internals
beyond its option list.  Differences from 23: another prime (default 31991), no linear elimination of fibre
variables, no splitting of factors, Singular's minAssChar (characteristic sets) instead of minAssGTZ, the purity
check is on the dimension of each support stratum, and **every prime is kept** (no de-duplication by K; two primes
with the same projection K are reported).

Generic interface:  decompose_cell(R, cellvars, fibvars, eqs, wt, N, zero=(), tmax=600)
  R         polynomial ring over GF(p) containing cellvars + fibvars (+ possibly others, set to 0 by `zero`)
  cellvars  base coordinates of the repelling cell (all other base coordinates must already be 0 in eqs)
  wt        dict var -> integer weight vector in a basis of the lattice spanned by the chart weights
  N         target dimension (dim X)
Returns (components, unfinished, maxdim) with components = list of dicts
  support (names), B (normalised names), P (prime, in the slice ring), Rs (slice ring), sub (images of R's gens)
"""
import itertools
import sys
import time
from sage.all import ZZ, PolynomialRing, matrix, alarm, cancel_alarm
from sage.libs.singular.function_factory import singular_function, lib

lib("primdec.lib")
minAssChar = singular_function("minAssChar")
minAssGTZ = singular_function("minAssGTZ")


def unimodular_subset(S, wt):
    """greedy B subset of S: weights linearly independent and a direct summand of the lattice (SNF all 1)"""
    B = []
    for v in S:
        M = matrix(ZZ, [wt[x] for x in B + [v]])
        if M.rank() == len(B) + 1:
            D = M.smith_form()[0]
            if all(D[i, i] == 1 for i in range(M.nrows())):
                B.append(v)
    rk = matrix(ZZ, [wt[x] for x in S]).rank() if S else 0
    return B, rk


def decompose_cell(R, cellvars, fibvars, eqs, wt, N, tmax=600, algorithm="char", verbose=False):
    K0 = R.base_ring()
    comps, unfinished = [], []
    maxdim = -1
    names = [str(v) for v in cellvars]
    for size in range(len(cellvars) + 1):
        for S in itertools.combinations(range(len(cellvars)), size):
            Sv = [cellvars[i] for i in S]
            B, rk = unimodular_subset(Sv, wt)
            rest = [v for v in Sv if v not in B]
            rn = ["c_" + str(v) for v in rest]
            fn = [str(v) for v in fibvars]
            Rs = PolynomialRing(K0, rn + fn + ["tinv"], order="degrevlex")
            g = Rs.gens()
            sub = {}
            for v in R.gens():
                sub[v] = Rs(0)
            for v in B:
                sub[v] = Rs(1)
            for i, v in enumerate(rest):
                sub[v] = g[i]
            for i, v in enumerate(fibvars):
                sub[v] = g[len(rest) + i]
            phi = R.hom([sub[v] for v in R.gens()], Rs)
            E = [phi(e) for e in eqs]
            E = [e for e in E if e != 0]
            prod = Rs(1)
            for i in range(len(rest)):
                prod *= g[i]
            I = Rs.ideal(E + [g[-1] * prod - 1])
            t0 = time.time()
            try:
                alarm(tmax)
                if I.is_one():
                    cancel_alarm()
                    continue
                d = I.dimension() + len(B)
                maxdim = max(maxdim, d)
                if d < N:
                    cancel_alarm()
                    continue
                if d > N:
                    cancel_alarm()
                    raise RuntimeError("stratum %s of dimension %d > N = %d" % ([str(v) for v in Sv], d, N))
                if algorithm == "char":
                    primes = [Rs.ideal(P) for P in minAssChar(I)]
                else:
                    primes = [Rs.ideal(P) for P in minAssGTZ(I)]
                cancel_alarm()
            except KeyboardInterrupt:      # AlarmInterrupt is a KeyboardInterrupt subclass
                unfinished.append([str(v) for v in Sv])
                if verbose:
                    print("   UNFINISHED stratum %s" % [str(v) for v in Sv])
                continue
            for P in primes:
                if P.dimension() + len(B) == N:
                    comps.append(dict(support=[str(v) for v in Sv], B=[str(v) for v in B], P=P, Rs=Rs, sub=sub,
                                      rest=[str(v) for v in rest], nfib=len(fibvars)))
            if verbose and time.time() - t0 > 20:
                print("   slow stratum %s: %.0fs" % ([str(v) for v in Sv], time.time() - t0))
    return comps, unfinished, maxdim


def projection_ideal(c):
    """ideal of K (closure of the projection) inside the slice coordinates c_*; and its dimension + |B| = dim K"""
    Rs, P = c["Rs"], c["P"]
    nr = len(c["rest"])
    elimv = list(Rs.gens()[nr:])
    E = P.elimination_ideal(elimv)
    return E, E.dimension() - (Rs.ngens() - nr) + len(c["B"])


def K_ideal_full(c, Rbase, cellvars, wt):
    """ideal of K (closure of the projection of the component) in the full base coordinates (ring Rbase): the slice
    ideal in the c_* variables, un-normalised by the torus (c_e = a_e * prod_{f in B} a_f^{-q_ef}, w_e = sum q_ef w_f,
    integral as B is unimodular), cleared of denominators, plus the coordinates outside the support, saturated by the
    product of the support coordinates"""
    from sage.all import QQ
    E, dK = projection_ideal(c)
    Rs = c["Rs"]
    nr = len(c["rest"])
    B = c["B"]
    av = {str(v): Rbase(str(v)) for v in Rbase.gens()}
    wts = {str(k): v for k, v in wt.items()}
    MB = matrix(QQ, [wts[b] for b in B]) if B else None
    q = {}
    for e in c["rest"]:
        en = e
        if B:
            sol = MB.solve_left(matrix(QQ, [wts[en]]))[0]
            assert all(x in ZZ for x in sol)
            q[e] = [int(x) for x in sol]
        else:
            q[e] = []
    gens = []
    for g in E.gens():
        if g == 0:
            continue
        # substitute c_e -> a_e * prod a_f^{-q}: multiply each monomial by prod a_f^{(sum of q over the monomial)} shifted
        terms = []
        for mon, cf in g.dict().items():
            num = Rbase(cf)
            expo = [0] * len(B)
            for i, e in enumerate(c["rest"]):
                k = mon[i]
                if k:
                    num *= av[e] ** k
                    for j in range(len(B)):
                        expo[j] -= q[e][j] * k
            terms.append((num, expo))
        shift = [min(t[1][j] for t in terms) for j in range(len(B))]
        tot = Rbase(0)
        for num, expo in terms:
            m = Rbase(1)
            for j in range(len(B)):
                m *= av[B[j]] ** (expo[j] - shift[j])
            tot += num * m
        gens.append(tot)
    zeros = [Rbase(str(v)) for v in cellvars if str(v) not in c["support"]]
    others = [v for v in Rbase.gens() if str(v) not in [str(x) for x in cellvars]]
    I = Rbase.ideal(gens + zeros + list(others))
    prod = Rbase(1)
    for s in c["support"]:
        prod *= av[s]
    I = I.saturation(Rbase.ideal([prod]))[0]
    return I, dK


def conormal_test(IK, Rfull, basevars, eqs, dualmap):
    """T^*_K X in Lambda?  eqs in Rfull (base + fibre); dualmap: fibre var -> (base var, constant c) with
    fibre = (canonical momentum of the base var) / c; momentum = sum_i s_i d f_i / d a"""
    K0 = Rfull.base_ring()
    G = [g for g in IK.gens() if g != 0]
    m = max(len(G), 1)
    S = PolynomialRing(K0, [str(v) for v in basevars] + ["s%d" % i for i in range(m)], order="degrevlex")
    sv = S.gens()[len(basevars):]
    fK = [S(str(g)) for g in G]
    img = []
    for v in Rfull.gens():
        if str(v) in dualmap:
            a, cst = dualmap[str(v)]
            img.append(sum((sv[i] * fK[i].derivative(S(a)) for i in range(len(fK))), S(0)) / K0(cst))
        else:
            img.append(S(str(v)))
    phi = Rfull.hom(img, S)
    J = S.ideal(fK) if fK else S.ideal([S(0)])
    return all(J.reduce(phi(e)) == 0 for e in eqs)


def _stratum_child(conn, Rs, I, B_len, N, algorithm):
    try:
        if I.is_one():
            conn.send(("ok", [], -1))
            return
        d = I.dimension() + B_len
        if d < N:
            conn.send(("ok", [], d))
            return
        if d > N:
            conn.send(("error", "dimension %d > N" % d, d))
            return
        f = minAssChar if algorithm == "char" else minAssGTZ
        primes = [[str(g) for g in P] for P in f(I)]
        conn.send(("ok", primes, d))
    except Exception as ex:
        conn.send(("error", repr(ex), -1))
    finally:
        conn.close()


def decompose_cell_fork(R, cellvars, fibvars, eqs, wt, N, tmax=600, algorithm="char", verbose=False, sizes=None):
    """as decompose_cell, but every stratum in a forked child with a hard time limit (safe for libsingular)"""
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    K0 = R.base_ring()
    comps, unfinished, errors = [], [], []
    maxdim = -1
    for size in range(len(cellvars) + 1):
        if sizes is not None and size not in sizes:
            continue
        ts = time.time()
        for S in itertools.combinations(range(len(cellvars)), size):
            Sv = [cellvars[i] for i in S]
            B, rk = unimodular_subset(Sv, wt)
            rest = [v for v in Sv if v not in B]
            rn = ["c_" + str(v) for v in rest]
            fn = [str(v) for v in fibvars]
            Rs = PolynomialRing(K0, rn + fn + ["tinv"], order="degrevlex")
            g = Rs.gens()
            sub = {}
            for v in R.gens():
                sub[v] = Rs(0)
            for v in B:
                sub[v] = Rs(1)
            for i, v in enumerate(rest):
                sub[v] = g[i]
            for i, v in enumerate(fibvars):
                sub[v] = g[len(rest) + i]
            phi = R.hom([sub[v] for v in R.gens()], Rs)
            E = [phi(e) for e in eqs]
            E = [e for e in E if e != 0]
            prod = Rs(1)
            for i in range(len(rest)):
                prod *= g[i]
            I = Rs.ideal(E + [g[-1] * prod - 1])
            a_, b_ = ctx.Pipe(duplex=False)
            p = ctx.Process(target=_stratum_child, args=(b_, Rs, I, len(B), N, algorithm))
            t0 = time.time()
            p.start()
            got = a_.poll(tmax)
            if not got:
                p.kill()
                p.join()
                unfinished.append([str(v) for v in Sv])
                if verbose:
                    print("   UNFINISHED stratum %s (> %ds)" % ([str(v) for v in Sv], tmax))
                    sys.stdout.flush()
                continue
            st, res, d = a_.recv()
            p.join()
            if st != "ok":
                errors.append(([str(v) for v in Sv], res))
                if verbose:
                    print("   ERROR stratum %s: %s" % ([str(v) for v in Sv], res))
                continue
            maxdim = max(maxdim, d)
            for Pg in res:
                P = Rs.ideal([Rs(x) for x in Pg])
                if P.dimension() + len(B) == N:
                    comps.append(dict(support=[str(v) for v in Sv], B=[str(v) for v in B], P=P, Rs=Rs, sub=sub,
                                      rest=[str(v) for v in rest], nfib=len(fibvars)))
            if verbose and time.time() - t0 > 20:
                print("   slow stratum %s: %.0fs" % ([str(v) for v in Sv], time.time() - t0))
                sys.stdout.flush()
        if verbose:
            print("  support size %d done: %d components so far, unfinished %d [%.0fs]" % (size, len(comps), len(unfinished), time.time() - ts))
            sys.stdout.flush()
    return comps, unfinished, maxdim, errors
