"""
09 §8: the intertwiner (Phi-) model of one gluing step is a problem of ideal membership.

    sage -python 09_phi_model.py [CASE ...]        (default: all dumps)

In the intertwiner cube of a stack (06 §4) the reverse move Psi_j of slot j is an exact
null-homotopy of the labelled polynomial P_j = prod_{z inner to j} q_{jz} * q_{jW}
(09 Prop. 8.2), so on the Phi-model of the cube X (x) p (x) Y a labelled polynomial is
null-homotopic by a homotopy  sum_j c_j Psi_j  iff it lies in the ideal I = (P_j : j in X u Y).
The Phi-model square of a step (09 Def. 8.3) is a complex iff

    e_Y * zeta_Y^2 * P_X  -  s * e_X * zeta_X^2 * P_Y   in   I          (s = +1 or -1)

with P_X = prod_{z in J} q_{pz} * (u_k x_p)^{[c(p)=k]},  P_Y = prod_{z in K'} q_{pz} * (u_{k*} x_p)^{[c(p)=k*]},
zeta_X = prod_{y in J, c(y)=c(p)} (x_p - x_y), zeta_Y likewise, e_X, e_Y as in 09 §2;
q_{ab} = t_{c(a)c(b)} x_a + t_{c(b)c(a)} x_b (adjacent colours), r_c^2 (equal colours), 1 otherwise;
P_j = prod_{z < j} q_{jz} * (u_k x_j)^{[c(j)=k]} for j in J (left stack: inner = below),
P_j = prod_{z > j} q_{jz} * (u_{k*} x_j)^{[c(j)=k*]} for j in K' (right stack: inner = above).
Checked by Groebner basis over QQ[parameters, labelled dots], after saturating I by the product of the
parameters (i.e. membership over the Laurent ring in r, t, u; a monomial multiple lies in I).  Pure polynomial algebra.
"""
import sys, os, json
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "glue"))
from sage.all import PolynomialRing, QQ  # noqa
from degree_model import edges as dynkin_edges  # noqa


def poset(case):
    D = json.load(open(os.path.join(ROOT, "glue", "data", case + ".json")))
    envs = D["envelopes"]
    canon, cnt = [], Counter()
    for c in envs[-1]["left_word"] + envs[-1]["right_word"]:
        cnt[c] += 1; canon.append((c, cnt[c]))
    name = {x: "p%d" % (i + 1) for i, x in enumerate(canon)}
    colour = {name[x]: x[0] for x in canon}
    ideal = {}
    for e in envs:
        cnt = Counter(); J = set()
        for c in e["left_word"]:
            cnt[c] += 1; J.add(name[(c, cnt[c])])
        ideal[e["index"]] = frozenset(J)
    elems = ["p%d" % (i + 1) for i in range(len(canon))]
    below = {p: {q for q in elems if q != p and all(q in J for J in ideal.values() if p in J)} for p in elems}
    return D, elems, colour, ideal, below


def run(case, verbose=True):
    D, elems, colour, ideal, below = poset(case)
    E = dynkin_edges(D["cartan_type"])
    kL, kR = int(D["left_framing"][1:]), int(D["right_framing"][1:])
    cols = sorted(set(colour.values()))
    pnames = ["r_%d" % c for c in cols] + ["t_%d_%d" % (a, b) for a in cols for b in cols if frozenset((a, b)) in E] \
        + ["u_%d" % c for c in cols]
    R = PolynomialRing(QQ, pnames + ["x_" + p for p in elems], order="degrevlex")
    g = dict(zip(pnames + ["x_" + p for p in elems], R.gens()))
    x = {p: g["x_" + p] for p in elems}

    def q(a, b):
        ca, cb = colour[a], colour[b]
        if ca == cb:
            return g["r_%d" % ca] ** 2
        if frozenset((ca, cb)) in E:
            return g["t_%d_%d" % (ca, cb)] * x[a] + g["t_%d_%d" % (cb, ca)] * x[b]
        return R.one()
    out = []
    for k in ideal:
        for l in ideal:
            if not (ideal[l] < ideal[k] and len(ideal[k]) == len(ideal[l]) + 1):
                continue
            (p,) = ideal[k] - ideal[l]
            c = colour[p]
            J = ideal[l]
            Kp = frozenset(elems) - ideal[k]
            PX = R.one()
            for z in J:
                PX *= q(p, z)
            if c == kL:
                PX *= g["u_%d" % c] * x[p]
            PY = R.one()
            for z in Kp:
                PY *= q(p, z)
            if c == kR:
                PY *= g["u_%d" % c] * x[p]
            zX = R.prod([x[p] - x[y] for y in J if colour[y] == c])
            zY = R.prod([x[p] - x[y] for y in Kp if colour[y] == c])
            eX = R.prod([g["r_%d" % c] ** 2 for y in J if colour[y] == c]) * R.prod(
                [g["t_%d_%d" % (c, colour[y])] for y in J if frozenset((c, colour[y])) in E]) * (g["u_%d" % c] if c == kL else 1)
            eY = R.prod([g["r_%d" % c] ** 2 for y in Kp if colour[y] == c]) * R.prod(
                [g["t_%d_%d" % (c, colour[y])] for y in Kp if frozenset((c, colour[y])) in E]) * (g["u_%d" % c] if c == kR else 1)
            gens = []
            for j in J:
                Pj = R.prod([q(j, z) for z in below[j]])
                if colour[j] == kL:
                    Pj *= g["u_%d" % colour[j]] * x[j]
                gens.append(Pj)
            for j in Kp:
                Pj = R.prod([q(j, z) for z in elems if j in below[z]])
                if colour[j] == kR:
                    Pj *= g["u_%d" % colour[j]] * x[j]
                gens.append(Pj)
            I0 = R.ideal(gens) if gens else R.ideal([R.zero()])
            # membership over the Laurent ring in the parameters: saturate by their product
            prodpar = R.prod([g[n] for n in pnames])
            I = I0.saturation(R.ideal([prodpar]))[0] if gens else I0
            res = {}
            for s in (1, -1):
                f = eY * zY ** 2 * PX - s * eX * zX ** 2 * PY
                res[s] = (f in I) if gens else f.is_zero()
            # also: is the bare (unrenormalised) square possible?  P_X, P_Y proportional mod I ?
            bare = any(((eY * PX - s * eX * PY) in I) if gens else (eY * PX - s * eX * PY).is_zero() for s in (1, -1))
            out.append((k, l, p, c, res, bare))
            if verbose:
                print("  S_%d -> S_%d  p=%s (c%d)  N_X=%d N_Y=%d:  e_Y zY^2 P_X -/+ e_X zX^2 P_Y in I: %s ;  without zeta's: %s" % (
                    k, l, p, c, sum(1 for y in J if colour[y] == c), sum(1 for y in Kp if colour[y] == c), res, bare))
    return out


if __name__ == "__main__":
    cases = sys.argv[1:] or ["A1_w1", "A2_w1", "A3_w1", "A4_w1", "A5_w1", "A3_w2", "A4_w2", "D4_w1"]
    allok = True
    for case in cases:
        print("case", case, flush=True)
        res = run(case)
        ok = sum(1 for r in res if any(r[4].values()))
        print("  -> %d / %d steps: the renormalised Phi-square closes" % (ok, len(res)), flush=True)
        allok &= ok == len(res)
    print("ALL OK" if allok else "SOME FAIL")
