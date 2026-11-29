"""
10 -- step-local computation WITHOUT a dump: the polynomial shift of every covered envelope is fixed
by the coefficient rule of 09 section 2 (lambda e_X = mu e_Y; mu = e_X / gcd(e_X, e_Y) is the
coefficient of the (ii)-term p: BL>C at the base vertex), the class is the local Ext generator of
each cover, normalised by that coefficient (+mu), and the normal form N (strand-monotone + Xin3) is
applied.

    sage -python 10_local2.py CASE STEP [STEP ...]      (CASE e.g. D4_w3, A5_w2; or a dump case)
    sage -python 10_local2.py --spec FILE.json STEP ... (artificial example, see 10_lib.Case)

Writes 10_data/local2_<name>_<step>.json (one record per term, poset language) and prints, for each
cover, dim Z, dim B, dim Ext, the conditions, and (for dump cases) the comparison with the dump's
class (proportional up to a monomial?).
"""
import sys
import os
import json
import importlib
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("10_lib")
NF = importlib.import_module("10_nf")
BT = importlib.import_module("10_batch")
import glue as G  # noqa: E402
from sage.all import QQ, ZZ, vector, matrix, gcd  # noqa: E402

NFPRED = lambda p: p["nonmono_s"] or p["x_notin3"]
SHORT = False
SHORT_NAMES = ("(a) dot-free", "(b1) strand-monotone", "(b1)+Xin5", "(b1)+Xout5")


def rule(C, k, j):
    """(p, lambda, mu) of the coefficient rule for the adjacent step S_k -> S_j"""
    (p,) = tuple(C.ideal[k] - C.ideal[j])
    c = C.colour[p]
    kL, kR = int(C.lf.node), int(C.rf.node)
    J = C.ideal[j]
    Kp = set(C.elems) - C.ideal[k]

    def e(S, kred):
        m = Counter()
        n_same = sum(1 for y in S if C.colour[y] == c)
        if n_same:
            m["r_%d" % c] += 2 * n_same
        for y in S:
            if C.adj(C.colour[y], c):
                m["t_%d_%d" % (c, C.colour[y])] += 1
        if c == kred:
            m["u_%d" % c] += 1
        return m
    eX, eY = e(J, kL), e(Kp, kR)
    g = Counter({x: min(eX[x], eY[x]) for x in set(eX) & set(eY)})
    lam = Counter({x: eY[x] - g.get(x, 0) for x in eY if eY[x] - g.get(x, 0)})
    mu = Counter({x: eX[x] - g.get(x, 0) for x in eX if eX[x] - g.get(x, 0)})
    return p, dict(lam), dict(mu)


def base_vertices(C, k, j, p):
    """source (p in BL, all others in their lowest state) and target of the (ii)-term"""
    chain, nl = C.info[k]
    eps_s = tuple(1 if x == p else 0 for x in chain)
    chain_t, nl_t = C.info[j]
    eps_t = tuple(1 if x == p else 0 for x in chain_t)
    return eps_s, eps_t


def state_of(C, names):
    st = C.KQ.KLRWBraid.KLRWstate_set
    from klrw.framed_dynkin import NodeInFramedQuiver as NQ
    nodes = [C.lf if x == "W" else C.rf if x == "W'" else NQ(C.colour[x]) for x in names]
    return st._element_constructor_(tuple(nodes))


def proj_degree(cx, prov_or_hs, eps, case):
    """equivariant degree of the projective of vertex eps in the complex cx (hom shift hs)"""
    hs = G.hint(cx.hom_shift()) if hasattr(cx, "hom_shift") else 0
    for g, projs in cx.projectives().items():
        h = G.hint(g) + hs
        if h == sum(eps):
            return projs[case.vert[h].index(tuple(eps))].equivariant_degree
    raise KeyError(eps)


def ii_degree(C, k, j, p, mu):
    eps_s, eps_t = base_vertices(C, k, j, p)
    pos_s, _ = C.layout(k, eps_s)
    pos_t, _ = C.layout(j, eps_t)
    i, t = pos_s.index(p), pos_t.index(p)
    assert [x for x in pos_s if x != p] == [x for x in pos_t if x != p] and t > i
    word = tuple(range(i + 1, t + 1))
    el = C.KQ.element_from_braid(word, left_state=state_of(C, pos_s))
    return el.degree(check_if_homogeneous=True) + C.mdeg(mu), eps_s, eps_t


def reduced_word(pos_s, pos_t):
    """bubble-sort word (1-based letters) taking the labels of pos_s to the positions of pos_t"""
    target = {x: i for i, x in enumerate(pos_t)}
    cur = list(pos_s)
    word = []
    changed = True
    while changed:
        changed = False
        for i in range(len(cur) - 1):
            if target[cur[i]] > target[cur[i + 1]]:
                cur[i], cur[i + 1] = cur[i + 1], cur[i]
                word.append(i + 1)
                changed = True
    assert cur == list(pos_t)
    return tuple(word)


def param_vectors(C):
    names = [n for n in C.names if not n.startswith("x_")]
    vecs = [C.mdeg({n: 1})._vector_() for n in names]
    return names, matrix(QQ, vecs)


def monomial_of_degree(C, deg):
    """the Laurent monomial in the parameters of the given degree (unique if it exists)"""
    names, Mx = param_vectors(C)
    sol = Mx.solve_left(vector(QQ, deg._vector_()))
    assert all(x in ZZ for x in sol), sol
    return {n: int(e) for n, e in zip(names, sol) if e}


def omega1_terms_at_base(C, k, j, p, dom, cod_cover):
    """Laurent monomials (at extra = 0) of (i), (ii) and every (iii q) at the base vertex"""
    chain, nl = C.info[k]
    chain_t, _ = C.info[j]
    out = {}

    def mono(eps_s, eps_t):
        pos_s, _ = C.layout(k, eps_s)
        pos_t, _ = C.layout(j, eps_t)
        w = reduced_word(pos_s, pos_t)
        el = C.KQ.element_from_braid(w, left_state=state_of(C, pos_s)) if w else C.KQ.idempotent(state_of(C, pos_s))
        dg = proj_degree(cod_cover, None, eps_t, C) - proj_degree(dom, None, eps_s, C) - el.degree(check_if_homogeneous=True)
        return monomial_of_degree(C, dg)
    base_s = {x: 0 for x in chain}
    base_t = {x: 0 for x in chain_t}
    vs = lambda d: tuple(d[x] for x in chain)
    vt = lambda d: tuple(d[x] for x in chain_t)
    # (i): p A -> BR ; (ii): p BL -> C
    out["i"] = mono(vs(base_s), vt(base_t))
    s2 = dict(base_s); s2[p] = 1; t2 = dict(base_t); t2[p] = 1
    out["ii"] = mono(vs(s2), vt(t2))
    for q in chain:
        if q == p:
            continue
        s3 = dict(base_s); s3[p] = 1
        t3 = dict(base_t); t3[q] = 1  # q one region to the right (A->BL or BR->C); p: BL -> BR
        try:
            out["iii " + q] = mono(vs(s3), vt(t3))
        except (ValueError, AssertionError):
            pass        # the degree is not that of a parameter monomial: this term cannot occur
    return out


def setup(C, k, mult=None):
    covers = C.covers(k)
    extras, rules, dom_extra = {}, {}, None
    for j in covers:
        p, lam, mu = rule(C, k, j)
        dom = C.shifted(k)
        if j == 0:
            Tc = C.stab(0)
        else:
            shc = C.shifted(j)
            Tc = shc[shc.differential.degree()]
        terms = omega1_terms_at_base(C, k, j, p, dom, Tc)
        # smallest monomial m with every (i), (ii), (iii q) coefficient m * (Laurent monomial) polynomial,
        # relative to the normalisation (ii) = mu ... implemented as: mu' = (ii) monomial * m
        allv = set(x for t in terms.values() for x in t)
        m = {x: max(0, max(-t.get(x, 0) for t in terms.values())) for x in allv}
        m = {x: e for x, e in m.items() if e}
        if mult is not None and j in mult:
            m = mult[j]
        mu_eff = Counter(terms["ii"])
        for x, e in m.items():
            mu_eff[x] += e
        mu_eff = {x: e for x, e in mu_eff.items() if e}
        rules[j] = (p, lam, mu_eff, m, terms)
        need, eps_s, eps_t = ii_degree(C, k, j, p, mu_eff)
        e_s = proj_degree(dom, None, eps_s, C)
        if j == 0:
            T = C.stab(0)
        else:
            sh = C.shifted(j)
            T = sh[sh.differential.degree()]
        e_t = proj_degree(T, None, eps_t, C)
        # probe the sign of the equivariant shift
        probe = C.mdeg({"r_1": 1})
        if j == 0:
            e_s2 = proj_degree(C.shifted(k, probe), None, eps_s, C)
            sgn = 1 if e_s2 - e_s == probe else -1
            assert e_s2 - e_s == sgn * probe
            dom_extra = (-(need - (e_t - e_s))) * sgn
        else:
            sh2 = C.shifted(j, probe)
            e_t2 = proj_degree(sh2[sh2.differential.degree()], None, eps_t, C)
            sgn = 1 if e_t2 - e_t == probe else -1
            assert e_t2 - e_t == sgn * probe
            extras[j] = (need - (e_t - e_s)) * sgn
    assert dom_extra is None or covers == [0]
    gl = L.Glued.local(C, covers, extras)
    st = L.Step(C, k, gl, extra=dom_extra)
    return st, rules


def gcd_monomials(st, v, j):
    g = None
    for i, c in v.dict().items():
        kk = st.keys[i]
        if not c or kk[0] != j:
            continue
        m = dict(kk[4])
        g = m if g is None else {x: min(e, m.get(x, 0)) for x, e in g.items() if min(e, m.get(x, 0))}
    return g or {}


def run(C, k, out_name, mult=None, depth=0):
    st, rules = setup(C, k, mult)
    P = [NF.props(C, k, kk) for kk in st.keys]
    Zb = st.Zmat.rows()
    Bb = st.Bmod.basis()
    reps = {}
    info = {}
    for j, (p, lam, mu, mfac, terms) in rules.items():
        cj = [i for i, kk in enumerate(st.keys) if kk[0] == j]
        Zj = matrix(QQ, [[z[i] for i in cj] for z in Zb]).row_space()
        Bj = matrix(QQ, [[b[i] for i in cj] for b in Bb], ncols=len(cj)).row_space() if Bb else Zj.zero_submodule()
        ext = Zj.dimension() - Bj.dimension()
        # the (ii) coordinate at the base vertex
        eps_s, eps_t = base_vertices(C, k, j, p)
        ii = [n for n, i in enumerate(cj) if st.keys[i][1] == eps_t and st.keys[i][2] == eps_s
              and not st.keys[i][5] and dict(st.keys[i][4]) == mu]
        rep = None
        if ext == 1 and len(ii) == 1:
            for z in Zj.basis():
                if z not in Bj:
                    rep = z
                    break
            # a vector of Z_j outside B_j with nonzero (ii) coefficient (rigid if B_j vanishes there)
            if rep[ii[0]] == 0:
                for z in Zj.basis():
                    if z[ii[0]] != 0:
                        rep = z
                        break
            rep = rep / rep[ii[0]]
        info[j] = dict(element=p, lam=lam, mu=mu, dimZ=Zj.dimension(), dimB=Bj.dimension(), ext=ext,
                       ii_found=len(ii), ii_rigid=(len(ii) == 1 and all(b[ii[0]] == 0 for b in Bj.basis())))
        info[j]["omega1_monomials_at_base"] = {t: L.mono_str(sorted(v.items())) for t, v in terms.items()}
        info[j]["normalising_monomial"] = mfac
        L.log("  cover S_%d (p=%s): rule lambda/mu = %s / %s; base-vertex monomials %s; normalised (ii) = %s;"
              " chain maps %d, null-hom %d, Ext %d; (ii) coordinate %s"
              % (j, p, L.mono_str(sorted(lam.items())), L.mono_str(sorted(rule(C, k, j)[2].items())),
                 {t: L.mono_str(sorted(v.items())) for t, v in terms.items()}, L.mono_str(sorted(mu.items())),
                 Zj.dimension(), Bj.dimension(), ext, "rigid" if info[j]["ii_rigid"] else "NOT rigid/absent"))
        if rep is not None:
            v = vector(QQ, len(st.keys), sparse=True)
            for n, i in enumerate(cj):
                v[i] = rep[n]
            reps[j] = v
    if not reps:
        return None
    v0 = sum(reps.values())
    assert st.is_cycle(v0)
    conds = [c for c in NF.standard_conditions() if "adjacent" not in c[0]]
    if SHORT:
        conds = [c for c in conds if c[0] in SHORT_NAMES]
    res, _ = NF.analyse(st, v0, conds, out=L.log)
    nf = res["(b1)+Xin5"][0]
    if nf is not None and depth == 0:
        new_mult, red = {}, False
        for j, (p, lam, mu, mfac, terms) in rules.items():
            g = gcd_monomials(st, nf, j)
            nm = {x: mfac.get(x, 0) - g.get(x, 0) for x in set(mfac) | set(g)}
            if any(e < 0 for e in nm.values()):
                nm = dict(mfac)          # cannot reduce below the base normalisation
            new_mult[j] = {x: e for x, e in nm.items() if e}
            red = red or new_mult[j] != mfac
        if red:
            L.log("  gcd of the N-representative is non-trivial: recomputing at the minimal shift", new_mult)
            return run(C, k, out_name, new_mult, depth=1)
    rec = dict(case=out_name, step=k, envelopes="tree formula" if C.use_tree else "klrw stable_envelope", covers=C.covers(k), cover_info={str(j): i for j, i in info.items()},
               graded_maps=len(st.keys), dimZ=st.dimZ, dimB=st.dimB,
               conditions={name: (None if sol is None else dim) for name, (sol, dim) in res.items()},
               chosen="(b1)+Xin5" if nf is not None else "none",
               rep_terms=BT.term_list(st, nf if nf is not None else v0),
               elements=[(p, C.colour[p]) for p in C.elems], ideal_source=sorted(C.ideal[k]),
               cartan=list(C.cartan), red=[int(C.lf.node), int(C.rf.node)],
               less=sorted([list(x) for x in C.less]),
               chains={str(j): [C.info[j][0], C.info[j][1]] for j in [k] + C.covers(k)},
               ideals={str(j): sorted(C.ideal[j]) for j in [k] + C.covers(k)},
               note="step-local (codomain = covered envelopes); shift from the coefficient rule; "
                    "per cover normalised by (ii) coefficient +mu at the base vertex")
    json.dump(rec, open(os.path.join(L.DATA10, "local2_%s_%d.json" % (out_name, k)), "w"), indent=1,
              default=lambda o: int(o) if str(o).lstrip("-").isdigit() else str(o))
    return rec, st, nf


if __name__ == "__main__":
    args = sys.argv[1:]
    TREE = "--tree" in args
    SHORT = "--short" in args
    args = [a for a in args if a not in ("--tree", "--short")]
    if args[0] == "--spec":
        spec = json.load(open(args[1]))
        C = L.Case(spec=spec)
        name = spec.get("name", "artificial")
        steps = [int(a) for a in args[2:]]
    else:
        C = L.Case(args[0])
        name = args[0] + ("_tree" if TREE else "")
        steps = [int(a) for a in args[1:]] or list(range(1, C.nenv))
    C.use_tree = TREE
    L.log("case", name, "elements:", " ".join("%s:c%d" % (p, C.colour[p]) for p in C.elems))
    for j in range(C.nenv):
        L.log("  S_%d left %s right %s" % (j, C.info[j][0][:C.info[j][1]], C.info[j][0][C.info[j][1]:]))
    for k in steps:
        run(C, k, name)
