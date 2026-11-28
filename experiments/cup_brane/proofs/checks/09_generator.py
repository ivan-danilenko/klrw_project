"""
09 §11: a generator for the adjacent gluing map S_{J'} -> S_J when the colour c of the moving
element p occurs once in the poset (Theorem 7.1 + the telescoping dot lemma).  No solver over an
ansatz: the support and the coefficient monomials are predicted; only global signs of the pieces are
fixed by the requirement D^2 = 0 (and vertex signs of each piece by klrw's Koszul convention, found by
`sign_twists` as in 09_division.py).

    sage -python 09_generator.py CASE            (all adjacent steps whose moving colour occurs once)

Prediction.  X-chain: y_0 = the element of J of a colour adjacent to c (unique by the minuscule
identity), y_{i+1} = the element of J of a colour adjacent to c(y_i) below y_i, until the minimal element
y_s of P (colour k); put t(a -> b) = t_{c(a),c(b)}, t(y_s -> W_L) = u_k.  Y-chain dually (upwards in
K', ending in the maximal element, t(.. -> W_R) = u_{k*}).  Pieces:
   rho^X  (p: A -> B_R),  rho^Y (p: B_L -> C),  H_y (p: B_L -> B_R and y one region right),
   G = lam rho^X + mu rho^Y + sum_i c_i H_{y_i} - sum_i c'_i H_{y'_i},
   c_0 = lam t(y_0 -> p) / t(y_0 -> y_1),  c_i = - c_{i-1} t(y_i -> y_{i-1}) / t(y_i -> y_{i+1}),
   lam e_X = mu e_Y,  lam, mu the smallest monomials making every c polynomial.
Checks: D^2 = 0 on Cone(S_{J'} -> S_J) (direct composition), comparison of lam, mu with the dump,
non-triviality via the renormalised bigon (F^X G_AB not null-homotopic is checked in 09_bigon.py).
"""
import sys, os, importlib, itertools, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("09_lib")
SQ = importlib.import_module("09_square")
DV = importlib.import_module("09_division")


def chain_down(B, start, J):
    """y_0 > y_1 > ... : each the unique element of J below the previous one of adjacent colour."""
    out = []
    cur = start
    while True:
        cand = [z for z in J if z in B.below[cur] and B.adjacent(B.colour[z], B.colour[cur])]
        same = [z for z in J if z in B.below[cur] and B.colour[z] == B.colour[cur]]
        if same:
            return None
        if not cand:
            return out
        if len(cand) > 1:
            return None
        out.append(cand[0])
        cur = cand[0]


def chain_up(B, start, K):
    out = []
    cur = start
    while True:
        cand = [z for z in K if cur in B.below[z] and B.adjacent(B.colour[z], B.colour[cur])]
        same = [z for z in K if cur in B.below[z] and B.colour[z] == B.colour[cur]]
        if same:
            return None
        if not cand:
            return out
        if len(cand) > 1:
            return None
        out.append(cand[0])
        cur = cand[0]


def tpar(B, a, b, red=None):
    if b == "W":
        return B.Dalg("u_%d" % red)
    return B.Dalg("t_%d_%d" % (B.colour[a], B.colour[b]))


def predicted(B, k, l):
    (p,) = B.ideal[k] - B.ideal[l]
    c = B.colour[p]
    J = B.ideal[l]
    Kp = frozenset(B.elems) - B.ideal[k]
    # X chain
    chX = chain_down(B, p, J)
    chY = chain_up(B, p, Kp)
    if chX is None or chY is None:
        return None
    eX = B.Dalg.one()
    for z in J:
        if B.adjacent(B.colour[z], c):
            eX *= tpar(B, p, z)
    if c == B.kL:
        eX *= B.Dalg("u_%d" % c)
    eY = B.Dalg.one()
    for z in Kp:
        if B.adjacent(B.colour[z], c):
            eY *= tpar(B, p, z)
    if c == B.kR:
        eY *= B.Dalg("u_%d" % c)

    def coeffs(ch, red):
        """c_i / lam as fractions (num, den) of monomials."""
        if not ch:
            return []
        ys = ch + ["W"]
        out = []
        num, den = tpar(B, ch[0], p), tpar(B, ch[0], ys[1], red)
        out.append((num, den))
        for i in range(1, len(ch)):
            num = num * tpar(B, ch[i], ch[i - 1])
            den = den * tpar(B, ch[i], ys[i + 1], red)
            out.append((num, den))
        return out
    cX, cY = coeffs(chX, B.kL), coeffs(chY, B.kR)
    # lam = eY * m / g, mu = eX * m / g, smallest monomial m making lam*num/den and mu*num/den polynomial
    g = eX.gcd(eY)
    lam0, mu0 = eY // g, eX // g
    m = B.Dalg.one()
    for (num, den) in cX:
        f = (lam0 * m * num)
        q = den // f.gcd(den)
        m *= q
    for (num, den) in cY:
        f = (mu0 * m * num)
        q = den // f.gcd(den)
        m *= q
    lam, mu = lam0 * m, mu0 * m
    return dict(p=p, chX=chX, chY=chY, eX=eX, eY=eY, lam=lam, mu=mu,
                cX=[lam * n // d for n, d in cX], cY=[mu * n // d for n, d in cY])


def piece(B, p, S, env, pstate, mover=None, mstate=None):
    out = {}
    for v in S:
        if mover is not None and B.V[v].st[mover] != {"BL": "A", "C": "BR"}[mstate]:
            continue
        st = dict(B.V[v].st)
        st[p] = pstate
        if mover is not None:
            st[mover] = mstate
        w = B.vertex(env, st)
        out[v] = {w: B.el(v, w)}
    return out


def ratio(x, y):
    """x = kappa * y with kappa in QQ^*?  returns kappa or None."""
    if x.is_zero() or y.is_zero():
        return None
    dx, dy = dict(x), dict(y)
    if set(dx) != set(dy):
        return None
    ks = set(dx[b] / dy[b] for b in dx)
    if len(ks) != 1:
        return None
    k = ks.pop()
    for c in (1, -1):
        if k == c:
            return c
    return None


def propagate(B, M, dS, dT, skip=lambda v, v2: False):
    """vertex signs s with  s(v) M_v dT + dS s(v') M_v' = 0  along the edges v -> v' of dS
    (one-term maps M_v : v -> w_v), by propagation from one vertex.  Returns the twisted map or None."""
    src = list(M)
    s = {src[0]: 1}
    todo = [src[0]]
    adj = {}
    for v in src:
        for v2, x in dS.get(v, {}).items():
            if v2 in M and not skip(v, v2):
                adj.setdefault(v, []).append((v2, x, +1))
                adj.setdefault(v2, []).append((v, x, -1))
    while todo:
        v = todo.pop()
        for v2, x, direction in adj.get(v, []):
            if direction == 1:
                a, b_ = v, v2
            else:
                a, b_ = v2, v
            (wa,) = M[a]
            (wb,) = M[b_]
            A = M[a][wa] * dT.get(wa, {}).get(wb, B.KLRW.zero())
            Bv = x * M[b_][wb]
            kap = ratio(A, Bv)
            if kap is None:
                continue
            want = -kap  # s(b) = -kappa s(a) / 1  from s(a) A + s(b) Bv = 0 with A = kappa Bv
            if a in s and b_ not in s:
                s[b_] = want * s[a]
                todo.append(b_)
            elif b_ in s and a not in s:
                s[a] = s[b_] / want
                todo.append(a)
            elif a in s and b_ in s and s[b_] != want * s[a]:
                return None
    if len(s) != len(M):
        return None
    return {v: {w: s[v] * x for w, x in row.items()} for v, row in M.items()}


def twist_anti(B, p, k, l, M, dS, dT):
    Mt = propagate(B, M, dS, dT)
    if Mt is not None and B.is_zero(B.add(B.compose(dS, Mt), B.compose(Mt, dT))):
        return Mt
    tw = DV.sign_twists(B, p, k, l, M, dS, dT)
    return tw[0][1] if tw else None


def twist_diag(B, p, k, l, H, dS, dT, mover=None):
    """vertex twist making d H + H d diagonal (only components v -> partner(v))."""
    def diag_ok(Ht):
        img = B.add(B.compose(dS, Ht), B.compose(Ht, dT))
        for v, row in img.items():
            for w, x in row.items():
                if any(B.V[w].st[q] != B.V[v].st[q] for q in B.elems if q != p):
                    return False
        return True
    if mover is not None:
        Ht = propagate(B, H, dS, dT, skip=lambda v, v2: B.V[v].st[mover] != B.V[v2].st[mover])
        if Ht is not None and diag_ok(Ht):
            return Ht
    import itertools as it
    basic = []
    for q in B.elems:
        if q == p:
            continue
        for st in ("A", "BL", "BR", "C"):
            vals = set(B.V[v].st[q] == st for v in H)
            if len(vals) == 2:
                basic.append((q, st))
    for r in range(len(basic) + 1):
        for comb in it.combinations(basic, r):
            f = lambda v: sum(1 for (q, st) in comb if B.V[v].st[q] == st) % 2
            Ht = {v: {w: (-1) ** f(v) * x for w, x in row.items()} for v, row in H.items()}
            img = B.add(B.compose(dS, Ht), B.compose(Ht, dT))
            ok = True
            for v, row in img.items():
                for w, x in row.items():
                    if B.V[w].st != {**B.V[v].st} and any(B.V[w].st[q] != B.V[v].st[q] for q in B.elems if q != p):
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                return Ht
    return None


def generate(B, k, l, verbose=True):
    pr = predicted(B, k, l)
    if pr is None:
        return None
    p = pr["p"]
    _, a, b1, b2, c = SQ.split(B, k, l)
    dk, dl = B.env_d(k), B.env_d(l)
    da, db1, db2, dc = SQ.sub(B, dk, a, a), SQ.sub(B, dk, b1, b1), SQ.sub(B, dl, b2, b2), SQ.sub(B, dl, c, c)
    dbb = B.add(SQ.sub(B, dk, b1, b1), {})
    pieces = []
    rX = twist_anti(B, p, k, l, piece(B, p, a, l, "BR"), da, db2)
    rY = twist_anti(B, p, k, l, piece(B, p, b1, l, "C"), db1, dc)
    pieces.append(("lam rho^X", pr["lam"], rX))
    pieces.append(("mu rho^Y", pr["mu"], rY))
    for y, cf in zip(pr["chX"], pr["cX"]):
        H = twist_diag(B, p, k, l, piece(B, p, b1, l, "BR", y, "BL"), db1, db2, mover=y)
        pieces.append(("H_%s (A>BL)" % y, cf, H))
    for y, cf in zip(pr["chY"], pr["cY"]):
        H = twist_diag(B, p, k, l, piece(B, p, b1, l, "BR", y, "C"), db1, db2, mover=y)
        pieces.append(("H_%s (BR>C)" % y, cf, H))
    if any(P is None for _, _, P in pieces):
        print("   a piece has no admissible sign twist:", [n for n, _, P in pieces if P is None])
        return False
    Sk, Sl = B.by_env[k], B.by_env[l]
    D_k, D_l = B.env_d(k), B.env_d(l)
    found = None
    for signs in itertools.product((1, -1), repeat=len(pieces) - 1):
        signs = (1,) + signs
        G = B.add(*[P for _, _, P in pieces], coeffs=[s * cf for s, (_, cf, _) in zip(signs, pieces)])
        eq = B.add(B.compose(D_k, G), B.compose(G, D_l))
        if B.is_zero(eq):
            found = (signs, G)
            break
    dump_g = B.component(k, l)
    dl_ = DV.coefficient_at if hasattr(DV, "coefficient_at") else None
    res = dict(p=p, chain_X=pr["chX"], chain_Y=pr["chY"], lam=str(pr["lam"]), mu=str(pr["mu"]),
               cX=[str(x) for x in pr["cX"]], cY=[str(x) for x in pr["cY"]], D2_zero=found is not None)
    if found and not dump_g:
        res["n_terms"] = sum(len(list(x)) for r in found[1].values() for x in r.values())
        res["G"] = found[1]
    elif found:
        # compare with the dump's class: the difference must be null-homotopic up to a scalar
        G = found[1]
        mults = DV.scalar_multiples(B, G, L.map_degree(B, dump_g) - L.map_degree(B, G))
        ok, dirs, x = L.solve_relation(B, dump_g, [M for _, M in mults], Sk, Sl, D_k, D_l)
        res["dump ~ alpha G"] = ok
        if ok:
            res["alpha"] = " + ".join("(%s)*%s" % (cf, m) for (m, _), cf in zip(mults, x) if cf)
        res["n_terms"] = sum(len(list(x)) for r in G.values() for x in r.values())
    if verbose:
        print("S_%d -> S_%d: %s" % (k, l, {a: b for a, b in res.items() if a != "G"}), flush=True)
    return res


if __name__ == "__main__":
    case = sys.argv[1]
    B = L.Brane(case)
    args = [a for a in sys.argv[2:] if not a.startswith("--")]
    pairs = [(int(args[0]), int(args[1]))] if args else [
        (k, l) for k in B.ideal for l in B.ideal if B.ideal[l] < B.ideal[k] and len(B.ideal[k]) == len(B.ideal[l]) + 1]
    for k, l in pairs:
        (p,) = B.ideal[k] - B.ideal[l]
        if sum(1 for q in B.elems if B.colour[q] == B.colour[p]) > 1:
            continue
        t = time.time()
        r = generate(B, k, l)
        if r is None:
            print("S_%d -> S_%d: outside the scope (chain not unique)" % (k, l))
        print("   [%.1fs]" % (time.time() - t), flush=True)
