"""
12 section 2: the adjacent gluing map when the colour of the moving element p occurs ONCE in the
poset (09 Rule 11.1) with the CLOSED exterior-algebra sign rule, tested by direct composition on
tree-formula envelopes.

    python3 12_unique.py A 3 2              # every unique-colour step of sl_4 omega_2
    python3 12_unique.py D 5 5 --sample 64  # sampled source vertices (64 per step)
    options: --only K (the K-th unique-colour step), --negctrl (perturb one sign / coefficient),
             --h0 (non-triviality test at the bottom vertex), --seed N

Rule (12 Theorem-shaped Conjecture 2.3):
   G = P o [ lam rho^X Pi_0 + mu rho^Y Pi_1 + sum_i (-1)^i c_i h_{y_i} R(p->y_i) - sum_i (-1)^i c'_i h_{y'_i} R(p->y'_i) ]
   P = (-1)^{|U|}, Pi_0 / Pi_1 = projections p not in U / p in U, R(p->y) = in-place replacement of the
   generator g_p by g_y; matrices read in the slot orders of S_{J'} (source) and S_J (target).
"""
import sys
import os
import time
import random
import importlib
from collections import defaultdict, Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("12_lib")
log = L.log


# ------------------------------------------------------------------------------------------ chains
def chain(P, p, S, down):
    """y_0, y_1, ...: y_{i+1} = the element of S below (down) / above (up) y_i of a colour adjacent to
    c(y_i).  Returns (list, unique?)"""
    ys, cur, unique = [], p, True
    while True:
        if down:
            cand = [z for z in S if P.lt(z, cur) and P.adj(z, cur) and z not in ys]
        else:
            cand = [z for z in S if P.lt(cur, z) and P.adj(z, cur) and z not in ys]
        if not cand:
            return ys, unique
        if len(cand) > 1:
            unique = False
            cand.sort(key=lambda z: -P.index[z] if down else P.index[z])
        cur = cand[0]
        ys.append(cur)


def monomial_div(D, num, den):
    """exact quotient of monomials or None"""
    q, r = num.quo_rem(den)
    return q if r.is_zero() else None


def predicted(step):
    """lam, mu, chains and chain coefficients (absolute values, as polynomials) of Rule 11.1"""
    ctx, P, p = step.ctx, step.P, step.p
    D = ctx.D
    c = P.colour[p]
    J, Kp = step.J, step.Kp
    chX, okX = chain(P, p, J, True)
    chY, okY = chain(P, p, Kp, False)
    eX = D.one()
    for z in J:
        if P.adj(z, p):
            eX *= ctx.t(p, z)
    if c == P.kL:
        eX *= ctx.u(c)
    eY = D.one()
    for z in Kp:
        if P.adj(z, p):
            eY *= ctx.t(p, z)
    if c == P.kR:
        eY *= ctx.u(c)

    def ratios(ch, W):
        out = []
        if not ch:
            return out
        ys = ch + [W]
        num, den = ctx.t(ch[0], p), ctx.t(ch[0], ys[1])
        out.append((num, den))
        for i in range(1, len(ch)):
            num = num * ctx.t(ch[i], ch[i - 1])
            den = den * ctx.t(ch[i], ys[i + 1])
            out.append((num, den))
        return out
    rX, rY = ratios(chX, "WL"), ratios(chY, "WR")
    g = eX.gcd(eY)
    lam0, mu0 = eY // g, eX // g
    m = D.one()
    for (num, den) in rX:
        f = lam0 * m * num
        m *= den // f.gcd(den)
    for (num, den) in rY:
        f = mu0 * m * num
        m *= den // f.gcd(den)
    lam, mu = lam0 * m, mu0 * m
    cX = [monomial_div(D, lam * n, d) for n, d in rX]
    cY = [monomial_div(D, mu * n, d) for n, d in rY]
    return dict(chX=chX, chY=chY, unique_chains=okX and okY, eX=eX, eY=eY, lam=lam, mu=mu, cX=cX, cY=cY)


# ------------------------------------------------------------------------------------------ generator
def generator(step, pr, perturb=None):
    """
    G(U) for the S_{J'} vertex U: dict S_J vertex -> element.  perturb: None, ('sign', piece, U) or
    ('coeff', piece) for negative controls (piece in 'i', 'ii', or a chain element).
    """
    S, T, p = step.S, step.T, step.p
    cache = {}

    def G(U):
        if U in cache:
            return cache[U]
        out = {}
        st = S.st(U)
        pieces = []
        if st[p] == "A":
            pieces.append(("i", U, None, pr["lam"]))
        else:
            pieces.append(("ii", U, None, pr["mu"]))
            for i, (y, cf) in enumerate(zip(pr["chX"], pr["cX"])):
                if st[y] == "A":
                    pieces.append((y, (U - {p}) | {y}, {p: y}, (-1) ** i * cf))
            for i, (y, cf) in enumerate(zip(pr["chY"], pr["cY"])):
                if st[y] == "BR":
                    pieces.append((y, (U - {p}) | {y}, {p: y}, -(-1) ** i * cf))
        for name, U2, rep, cf in pieces:
            s = L.ext_sign(S, U, T, U2, rep)
            if perturb is not None:
                if perturb[0] == "sign" and perturb[1] == name and perturb[2] == U:
                    s = -s
                if perturb[0] == "coeff" and perturb[1] == name:
                    cf = 2 * cf
            x = L.element(S, U, T, U2, s * cf)
            out[U2] = out[U2] + x if U2 in out else x
        cache[U] = {w: x for w, x in out.items() if not x.is_zero()}
        return cache[U]
    return G


# ------------------------------------------------------------------------------------------ degrees
class Degrees:
    """vertex degrees of an envelope (deg(empty) = 0; deg(U) = deg(U - q) - deg(m_q(U)))"""

    def __init__(self, env):
        self.env = env
        self.c = {frozenset(): env.ctx.KLRW.grading_group.zero()}

    def __call__(self, U):
        if U not in self.c:
            q = max(U, key=lambda z: self.env.slot_of[z])
            U0 = U - {q}
            x = self.env.d(U)[U0]
            self.c[U] = self(U0) - x.degree(check_if_homogeneous=True)
        return self.c[U]


def homogeneity(step, G, sources):
    dS, dT = Degrees(step.S), Degrees(step.T)
    offs = set()
    for U in sources:
        for U2, x in G(U).items():
            for b, cf in x:
                el = step.ctx.KLRW.term(b, cf)
                offs.add(el.degree(check_if_homogeneous=True) - (dT(U2) - dS(U)))
    return offs


# ------------------------------------------------------------------------------------------ H_0 test
def h0_test(step, G):
    """
    Non-triviality: if G = d h - h d then G(empty -> empty) lies in sum_{w'} e_{v0} A e_{w'} d_J(w', empty)
    (the bottom vertex has no outgoing d).  Returns True if G(empty -> empty) is NOT in that span
    (G is then not null-homotopic), False if it is, None if G has no such component.
    """
    from sage.matrix.constructor import matrix
    from sage.modules.free_module_element import vector
    S, T, ctx = step.S, step.T, step.ctx
    v0, w0 = frozenset(), frozenset()
    g = G(v0).get(w0)
    if g is None:
        return None
    degg = g.degree(check_if_homogeneous=True)
    B09 = monomial_engine(ctx)
    gens = []
    for q in T.slots:
        w1 = frozenset([q])
        dx = T.d(w1).get(w0)
        if dx is None:
            continue
        need = degg - dx.degree(check_if_homogeneous=True)
        for br in ctx.Braid.braids_by_states(S.state(v0), T.state(w1)):
            for m in B09.monomials_of_degree(need - ctx.KLRW.braid_degree(br)):
                gens.append(ctx.KLRW.term(br, m) * dx)
    keys = {}

    def vec(x):
        out = {}
        for b, cf in x:
            for e, c in cf.iterator_exp_coeff():
                k = (b.word(), e)
                if k not in keys:
                    keys[k] = len(keys)
                out[keys[k]] = c
        return out
    cols = [vec(x) for x in gens]
    tv = vec(g)
    if not cols:
        return True
    A = matrix(L.QQ, len(keys), len(cols), {(i, j): c for j, col in enumerate(cols) for i, c in col.items()}, sparse=True)
    b = vector(L.QQ, len(keys), tv, sparse=True)
    try:
        A.solve_right(b)
        return False
    except ValueError:
        return True


def monomial_engine(ctx):
    """09_lib.Brane.monomials_of_degree on this algebra (no dump needed)"""
    if hasattr(ctx, "_monoeng"):
        return ctx._monoeng
    L09 = importlib.import_module("09_lib")
    B = object.__new__(L09.Brane)
    B.Dalg = ctx.D
    B.G = ctx.KLRW.grading_group
    B._mono_cache = {}
    ctx._monoeng = B
    return B


# ------------------------------------------------------------------------------------------ main
def unique_steps(P):
    out = []
    for J, p in P.adjacent_steps():
        if sum(1 for q in P.elems if P.colour[q] == P.colour[p]) == 1:
            out.append((J, p))
    return out


def run_step(ctx, J, p, samples=None, rng=None, negctrl=False, h0=False, chains=None):
    t0 = time.time()
    step = L.StepData(ctx, J, p, chains=chains)
    pr = predicted(step)
    G = generator(step, pr)
    srcs = list(step.S.vertices())
    if samples and samples < len(srcs):
        srcs = rng.sample(srcs, samples)
    n, fails = L.check_all(step, G, srcs)
    offs = homogeneity(step, G, srcs[:min(len(srcs), 16)])
    res = dict(p=p, J=sorted(J, key=lambda q: int(q[1:])), chX=pr["chX"], chY=pr["chY"], unique=pr["unique_chains"],
               lam=str(pr["lam"]), mu=str(pr["mu"]), cX=[str(x) for x in pr["cX"]], cY=[str(x) for x in pr["cY"]],
               checked=n, failures=len(fails), homogeneous=len(offs) == 1)
    if h0:
        res["h0_nontrivial"] = h0_test(step, G)
    if negctrl:
        # flip the sign of one (iii) piece at one source, and double the (ii) coefficient
        nc = {}
        cand = [U for U in srcs if any(k != "ii" for k in [])]
        target = None
        for U in srcs:
            if p in U and any(y not in U for y in pr["chX"] + pr["chY"]):
                target = U
                break
        if target is not None:
            y = [y for y in pr["chX"] + pr["chY"] if y not in target][0]
            Gs = generator(step, pr, perturb=("sign", y, target))
            touched = [target] + [u for u in step.S.vertices() if target in step.S.d(u)]
            _, f1 = L.check_all(step, Gs, touched)
            nc["flip one (iii) sign"] = "detected" if f1 else "NOT detected"
        Gc = generator(step, pr, perturb=("coeff", "ii"))
        _, f2 = L.check_all(step, Gc, srcs[:8] + [U for U in srcs if p in U][:8])
        nc["double (ii)"] = "detected" if f2 else "NOT detected"
        res["negctrl"] = nc
    res["seconds"] = round(time.time() - t0, 1)
    if fails:
        U, bad = fails[0]
        res["first_failure"] = L.fmt_st(step.S, U)
        comp = []
        for w, x in list(bad.items())[:3]:
            comp.append((L.fmt_st(step.T, w), [(m, str(c)) for m, c in L.show_element(step, U, w, x)][:4]))
        res["first_failure_components"] = comp
    return res


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opts = sys.argv[1:]
    t, rank, node = args[0], int(args[1]), int(args[2])
    samples = int(opts[opts.index("--sample") + 1]) if "--sample" in opts else None
    seed = int(opts[opts.index("--seed") + 1]) if "--seed" in opts else 0
    only = int(opts[opts.index("--only") + 1]) if "--only" in opts else None
    rng = random.Random(seed)
    P = L.Poset.minuscule(t, rank, node)
    log("case %s%d omega_%d: elements %s, kL %d, kR %d" % (t, rank, node, " ".join("%s:c%d" % (q, P.colour[q]) for q in P.elems), P.kL, P.kR))
    ctx = L.Ctx(P)
    steps = unique_steps(P)
    log("unique-colour adjacent steps: %d (of %d)" % (len(steps), len(P.adjacent_steps())))
    summary = Counter()
    for i, (J, p) in enumerate(steps):
        if only is not None and i != only:
            continue
        res = run_step(ctx, J, p, samples, rng, negctrl="--negctrl" in opts, h0="--h0" in opts)
        summary["pass" if res["failures"] == 0 else "FAIL"] += 1
        log("step %d: %s" % (i, res))
    log("SUMMARY %s%d w%d: %s" % (t, rank, node, dict(summary)))
