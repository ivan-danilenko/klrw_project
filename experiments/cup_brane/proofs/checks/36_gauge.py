"""
36 -- step 6: from the propagated relations R' (front 34's procedure, 36_prop.py) to the relations R(Phi) of the EXPLICIT
arrows Phi_TU.  This is the one step of the pipeline in which products of arrows enter, and it is kept as small as the
gauge allows.

Why it is needed.  36_prop determines R only up to the group G_0 of arrow sign changes preserving the known diagonal spaces:
its output R' is the unique candidate in the SLICE {bits at the pivot positions F of an echelon basis of G_0's image = 0}
(34 §1.4).  The relations of the explicit elements Phi_TU are R(Phi) = g . R' for some unknown g in G_0 (if the hypotheses
of 34 hold, R(Phi) lies in the candidate set S = G_0 . R').  Since the projection of G_0's image onto the pivot positions F
is bijective (34 §1.4), g is determined by the TRUE values of the |F| pivot bits of R(Phi); nothing else is needed.
At covered types D_rule(T) is already in the Phi normalisation (Rule 32.8 is computed from Phi), and G_0 preserves it.

The true value of a pivot bit j = (T, V, U, U_0) is read from the products P_X = Phi_TX Phi_XV in the block (T, V),
computed in the modular evaluation form of the faithful polynomial representation (36_lib.EvalRep):
  shape P (all 2-paths proportional):  P_U = sigma P_{U0},  bit = 0 iff sigma = +1;
  shape C (one relation P_{U0} + sum c_X P_X = 0): the left kernel of the k products, normalised at U_0, c_U = (-1)^bit.
A ratio / coefficient that is not +-1 is reported (it would falsify (H-lambda) / the +-1 normalisation of Conj. 31.3).

Output 36_data/rel_CASE.json.gz: the relation spaces R(Phi) block by block (34's template with the corrected bits, and the
diagonal spaces), plus the statistics of the gauge fixing (number of pivot bits, blocks and 2-path products used).

    sage -python 36_gauge.py CASE [--tag TAG]
"""
import os
import sys
import time
from fractions import Fraction
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib  # noqa: E402
X = importlib.import_module("36_lib")
L = importlib.import_module("36_lib34")
log = X.log


class Arrows:
    """Phi_TU in the evaluation representation, built from 36's states / idempotents (cached)"""

    def __init__(self, case, ty, E):
        self.RL = X.r32()
        self.rep = self.RL.Rep(case, len(X.parse_state(ty["states"][0])), keep=False)
        self.adj = X.edges(X.CASES[case])
        self.st = [X.parse_state(s) for s in ty["states"]]
        self.gj = ty["g_json"]
        self.E = E
        self.g = {}
        self.phi = {}
        self.info = {}

    def G(self, T):
        if T not in self.g:
            self.g[T] = self.E.from_json(self.st[T], self.gj[T])
        return self.g[T]

    def data(self, T, U):
        if (T, U) not in self.info:
            self.info[(T, U)] = X.PhiData(self.RL, self.rep, self.adj, self.st[T], self.st[U])
        return self.info[(T, U)]

    def Phi(self, T, U):
        if (T, U) not in self.phi:
            pd = self.data(T, U)
            w1, t1 = self.E.word(self.st[T], pd.wd)
            w2, t2 = self.E.word(self.st[U], pd.ww)
            self.phi[(T, U)] = self.E.comp_ops(self.E.comp_ops(self.G(T), w1), self.E.comp_ops(w2, self.G(U)))
        return self.phi[(T, U)]


def block_relation(E, prods, p_idx=0):
    """left kernel of the list of operators (mod the first prime, first value set), rational reconstruction, and an exact
    re-check (mod every prime / value set) of every kernel vector.  Returns (rank, kernel rows as Fractions, ok)"""
    p = int(E.mods[p_idx])
    vecs = [P[:, p_idx, :].reshape(-1) for P in prods]
    rk, ker = X.modrank_kernel(vecs, p)
    rows = []
    ok = True
    for v in ker:
        fr = [X.ratrec(int(c), p) for c in v]
        if any(f is None for f in fr):
            ok = False
            continue
        Z = E.lin([(c, P) for c, P in zip(fr, prods) if c])
        if Z.any():
            ok = False
        rows.append(fr)
    return rk, rows, ok


def main():
    case = sys.argv[1]
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
    t0 = time.time()
    ty = X.jload(os.path.join(X.DATA, "types_%s.json.gz" % case))
    C = L.Case(case, use_rule=True, partial=False)
    known0 = [T for T in range(C.n) if C.known(T)]
    # ---- G_0 and the slice, exactly as 36_prop.py (34_prop.py) computes them
    gens, nedges, nclasses = C.global_gauge_images(known0, {})
    piv = {}
    for kind, info, v in gens:
        while v:
            h = v.bit_length() - 1
            if h in piv:
                v ^= piv[h]
            else:
                piv[h] = v
                break
    F = sorted(piv)
    rec = X.jload(os.path.join(X.DATA, "recon_%s%s.json.gz" % (case, ("_" + tag) if tag else "")))
    log("%s: %d sign bits; G_0 from %d known diagonal spaces, image dim %d (= slice of the propagation: %d); "
        "propagation complete: %s" % (case, C.nb, len(known0), len(F), rec["slice"], rec["complete"]))
    assert rec["slice"] == len(F) and rec["complete"]
    assert all(rec["bits"][j] == "0" for j in F), "the slice bits of R' are not 0"
    unknown0 = [T for T in range(C.n) if not C.known(T)]
    if unknown0:
        log("NOTE: %d types were unknown at the start; G_0 acts on their D(T) by coordinate signs -- not implemented "
            "(all-whole cases only)" % len(unknown0))
        raise SystemExit(2)
    # ---- true pivot bits from the explicit arrows
    E = X.EvalRep(case, X.parse_state(ty["states"][0]))
    A = Arrows(case, ty, E)
    true = {}
    st = Counter()
    blocks = {}
    for j in F:
        T, V, U, U0 = C.bits[j]
        blocks.setdefault((T, V), []).append(j)
    nprod = 0
    nonpm = []
    for (T, V), js in sorted(blocks.items()):
        sh, k = C.shape[(T, V)]
        Us = C.mids[(T, V)]
        if sh == "P":
            need = sorted(set([Us[0]] + [C.bits[j][2] for j in js]))
        else:
            need = Us
        P = {Xm: E.comp_ops(A.Phi(T, Xm), A.Phi(Xm, V)) for Xm in need}
        nprod += len(need)
        if sh == "P":
            for j in js:
                U = C.bits[j][2]
                if not ((P[U] - P[Us[0]]) % E._mq).any():
                    true[j] = 0
                elif not ((P[U] + P[Us[0]]) % E._mq).any():
                    true[j] = 1
                else:
                    nonpm.append((T, V, U))
            st["P blocks"] += 1
        else:
            rk, rows, ok = block_relation(E, [P[Xm] for Xm in Us])
            if not ok or len(rows) != 1 or rows[0][0] == 0:
                nonpm.append((T, V, "C block: rank %d, kernel %d, ok %s" % (rk, len(rows), ok)))
                continue
            r = rows[0]
            for j in js:
                U = C.bits[j][2]
                c = r[Us.index(U)] / r[0]
                if c == 1:
                    true[j] = 0
                elif c == -1:
                    true[j] = 1
                else:
                    nonpm.append((T, V, U, str(c)))
            st["C blocks"] += 1
    log("true pivot bits: %d of %d determined from %d blocks (%s) with %d products of 2-paths; not +-1 / failed: %d %s"
        " (%.0f s)" % (len(true), len(F), len(blocks), dict(st), nprod, len(nonpm), nonpm[:5], time.time() - t0))
    assert not nonpm and len(true) == len(F)
    # ---- the gauge element g with g_F = true_F (R'_F = 0)
    need = 0
    for j, v in true.items():
        if v:
            need |= 1 << j
    g = 0
    for h in sorted(F, reverse=True):
        if ((g ^ need) >> h) & 1:
            g ^= piv[h]
    assert all(((g >> j) & 1) == true[j] for j in F)
    bits = [int(b) ^ ((g >> j) & 1) for j, b in enumerate(rec["bits"])]
    nflip = sum(1 for j, b in enumerate(rec["bits"]) if int(b) != bits[j])
    log("gauge element: %d of %d bits of R' change; R(Phi) = g . R'" % (nflip, C.nb))
    # ---- relation spaces of the explicit arrows
    rel = {}
    mids = {}
    for (T, V), Us in C.mids.items():
        mids["%d,%d" % (T, V)] = Us
        if T == V:
            rel["%d,%d" % (T, V)] = [[[U, str(c)] for U, c in sorted(r.items())] for r in C.D[T]] if C.D[T] is not None \
                else None
            continue
        rows = []
        for (r, bm) in C.Rel[(T, V)]:
            row = dict(r)
            sh = C.shape[(T, V)][0]
            for U, jb in bm.items():
                if bits[jb]:
                    if sh == "P":
                        row[U] = -row[U]          # p_Ui - sigma p_U0 : the bit sits on U0's coefficient
                    else:
                        row[U] = -row[U]
            rows.append([[U, str(c)] for U, c in sorted(row.items())])
        rel["%d,%d" % (T, V)] = rows
    # D from the reconstruction (equal to D_rule at the known types)
    for Ts, rows in rec["D"].items():
        key = "%s,%s" % (Ts, Ts)
        rel[key] = rows
    X.jdump(dict(case=case, source="36_gauge.py: R' of 36_prop.py, gauge fixed by the true pivot bits of the explicit "
                                   "arrows Phi_TU", mids=mids, rel=rel, bits="".join(map(str, bits)),
                 gauge=dict(pivots=len(F), blocks=len(blocks), products=nprod, bits_changed=nflip, nbits=C.nb)),
            os.path.join(X.DATA, "rel_%s.json.gz" % case))
    log("RESULT %s: relation spaces of the explicit arrows written (36_data/rel_%s.json.gz); gauge fixing used %d products "
        "of 2-paths (of %d 2-paths in all) (%.0f s)" % (case, case, nprod, sum(len(v) for v in C.mids.values()),
                                                     time.time() - t0))


if __name__ == "__main__":
    main()
