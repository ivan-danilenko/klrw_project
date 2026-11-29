"""
22 -- Task D: the intended use.  The unknot invariant of klrw's link-homology code (klrw/bridge_links.py:
link homology = homology of  Hom(braided cup brane, cap e-brane),  computed by klrw.simple_module.
KLRWPerfectComplexToEbrane_Homset), for the cup brane produced by the pipeline, read back from its file
(22_load.to_klrw), compared with the same computation on the brane glued by the existing code (glue/glue.py, the
Gurobi-free re-implementation of klrw.standard_ebranes; dump glue/data/<case>.json, Laurent ring) and with the quantum
dimension of the representation.

    sage -python 22_unknot.py 22_data/brane_A3_w2.json.gz [../../glue/data/A3_w2.json]

For the unknot (bridge number 1, empty braid) bridge_links builds exactly  cup = standard_ebranes(Phi, lambda)  and
cap = EBrane(lambda) (the e-brane whose cover states W_lambda w W_lambda* are states of this cup) and returns
KLRWPerfectComplexToEbrane_Homset(cup, cap).homology(); the Poincare polynomial is sum rank * t^a q^b over the
gradings (a, b) of klrw's standard link-homology grading.
"""
import os
import sys
import json
import time
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
LD = importlib.import_module("22_load")
log = LD.log

from sage.all import QQ, ZZ, RootSystem, LaurentPolynomialRing, matrix  # noqa: E402
from klrw.simple_module import EBrane, KLRWPerfectComplexToEbrane_Homset  # noqa: E402
from klrw.perfect_complex import KLRWPerfectComplex, KLRWIrreducibleProjectiveModule  # noqa: E402


def poincare(C, ct, node, base=QQ):
    Phi = RootSystem(ct)
    lam = Phi.weight_lattice().fundamental_weight(node)
    # the cap whose cover states (W_lambda, w, W_lambda*) are states of the cup brane (left red strand of colour
    # node): EBrane(lambda) (klrw.simple_module.StandardEBrane: left framing = lambda, right framing = lambda*)
    cap = EBrane(lam)
    H = KLRWPerfectComplexToEbrane_Homset(C, cap)
    hom = H.homology(base_ring=base)
    R = LaurentPolynomialRing(ZZ, 2, ["t", "q"])
    t, q = R.gens()
    P = sum((g.ngens() * t ** int(gr[0]) * q ** int(gr[1]) for gr, g in hom.items()), R.zero())
    ranks = {}
    for gr, rk in H._relevant_indices_.items():
        ranks[(int(gr[0]), int(gr[1]))] = len(rk)
    return P, ranks


def glue_complex(path, base=QQ):
    """the glued complex of glue/glue.py (Laurent ring, base QQ), rebuilt from its dump as glue/check_dump.py does
    (glue/patches.py is installed first: it repairs klrw's Laurent dot algebra under Sage 10.7 and replaces Gurobi)"""
    gl = os.path.abspath(os.path.join(HERE, "..", "..", "glue"))
    if gl not in sys.path:
        sys.path.insert(0, gl)
    import patches
    patches.install()
    from klrw.framed_dynkin import FramedDynkinDiagram_with_dimensions, NodeInFramedQuiver
    from klrw.klrw_algebra import KLRWAlgebra
    from sage.combinat.root_system.cartan_type import CartanType
    D = json.load(open(path))
    ct = CartanType(D["cartan_type"])
    DD = FramedDynkinDiagram_with_dimensions(ct)
    counts = defaultdict(int)
    for name in D["projectives"][0]["state"]:
        counts[name] += 1
    for name, c in counts.items():
        DD[LD.node(name)] += c
    K = KLRWAlgebra(base, DD, dot_scaling=True, edge_scaling=True, vertex_scaling=True, invertible_parameters=True,
                    warnings=True)
    assert list(K.base().variable_names()) == D["variables"]
    G = K.grading_group
    label = {repr(l): l for l in G.basis().keys()}
    St = K.KLRWBraid.KLRWstate_set
    Br = K.KLRWBraid
    Dalg = K.base()

    def state(names):
        return St._element_constructor_(tuple(LD.node(n) for n in names))

    P = D["projectives"]
    by_h = defaultdict(list)
    for p in P:
        by_h[p["hom_deg"]].append(p)
    projectives = {}
    for h, lst in by_h.items():
        lst.sort(key=lambda p: p["position"])
        projectives[h] = [KLRWIrreducibleProjectiveModule(state(p["state"]), G.sum_of_terms(
            (label[k], v) for k, v in p["equivariant_degree_dict"].items()) if p["equivariant_degree_dict"] else G.zero())
            for p in lst]
    dd = D["differential_degree"]
    ent = defaultdict(lambda: defaultdict(lambda: K.zero()))
    for tm in D["terms"]:
        s, g = P[tm["source"]], P[tm["target"]]
        b = Br._element_constructor_(state(tm["right_state"]), tuple(tm["word"]))
        cf = Dalg(base(QQ(tm["coeff"])))
        for name, e in list(tm["params"].items()) + list(tm["dots"].items()):
            cf *= Dalg(name) ** e
        ent[s["hom_deg"]][g["position"], s["position"]] += K.term(b, cf)
    diff = {h: matrix(K.opposite, len(projectives[h + dd]), len(projectives[h]), dict(e), sparse=True) for h, e in ent.items()}
    return KLRWPerfectComplex(ring=K, projectives=projectives, differential=diff, differential_degree=dd), D


def qdim(ct, node):
    """quantum dimension of the irreducible representation of highest weight omega_node: sum over its weights mu of
    q^(2(rho, mu)) (minuscule: one Weyl orbit, multiplicities one; simply-laced: (rho, mu) = sum of the coefficients of
    mu in the basis of simple roots)"""
    Phi = RootSystem(ct)
    W = Phi.weight_lattice()
    I = list(Phi.index_set())
    Ci = matrix(QQ, Phi.cartan_type().cartan_matrix()).inverse()
    R = LaurentPolynomialRing(ZZ, 2, ["t", "q"])
    t, q = R.gens()
    tot = R.zero()
    for mu in W.fundamental_weight(node).orbit():
        c = matrix(QQ, [[mu.coefficient(i) for i in I]])
        tot += q ** int(2 * sum((c * Ci)[0]))
    return tot


def shift_of(P, Q):
    """the monomial m with P = m * Q, or None"""
    if P.is_zero() or Q.is_zero():
        return None
    m = P.monomials()[0] / Q.monomials()[0] if False else None
    R = P.parent()
    for a in P.monomials():
        for b in Q.monomials():
            m = a * b ** -1
            if P == m * Q:
                return m
    return None


if __name__ == "__main__":
    out = {}
    path = sys.argv[1]
    t0 = time.time()
    L = LD.load(path)
    raw = L["raw"]
    ct, node = raw["cartan"], raw["kL"]
    C = LD.to_klrw(L)
    P1, ranks1 = poincare(C, ct, node)
    log("pipeline brane %s (polynomial ring, from its file): Hom(cup, cap) chain ranks by (t, q) %s; homology Poincare "
        "polynomial %s; total rank %s [%.0fs]" % (os.path.basename(path), dict(sorted(ranks1.items())), P1,
                                                 sum(P1.coefficients()), time.time() - t0))
    out["pipeline"] = dict(path=path, poincare=str(P1), chain_ranks={str(k): v for k, v in ranks1.items()})
    Q = qdim(ct, node)
    log("quantum dimension of the representation (sum over the weights mu of q^(2(rho, mu))): %s" % Q)
    out["qdim"] = str(Q)
    if len(sys.argv) > 2:
        t0 = time.time()
        C2, D2 = glue_complex(sys.argv[2])
        P2, ranks2 = poincare(C2, ct, node)
        log("existing code's brane %s (glue/glue.py = standard_ebranes re-implemented, Laurent ring): chain ranks %s; "
            "homology Poincare polynomial %s [%.0fs]" % (os.path.basename(sys.argv[2]), dict(sorted(ranks2.items())), P2,
                                                       time.time() - t0))
        out["existing"] = dict(path=sys.argv[2], poincare=str(P2), chain_ranks={str(k): v for k, v in ranks2.items()})
        log("COMPARISON: pipeline = existing code: %s; pipeline = quantum dimension: %s; up to an overall monomial: %s" % (
            P1 == P2, P1 == Q, shift_of(P1, Q)))
        out["equal_existing"] = (P1 == P2)
    else:
        log("COMPARISON: pipeline = quantum dimension: %s; up to an overall monomial: %s" % (P1 == Q, shift_of(P1, Q)))
    out["equal_qdim_up_to"] = str(shift_of(P1, Q))
    tag = os.path.basename(path).replace("brane_", "").replace(".json.gz", "")
    json.dump(out, open(os.path.join(HERE, "22_data", "unknot_%s.json" % tag), "w"), indent=1)
