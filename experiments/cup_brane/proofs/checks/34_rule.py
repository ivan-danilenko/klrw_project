"""
34 -- Rule 32.8 (32 §3; R32 §4): the diagonal relation spaces D(T) from the states, WITHOUT any KLRW product and
WITHOUT reading any stored relation.  Written after R32_rule.py (the referee's version); it imports the referee's library
R32_lib (read-only; own code from 01 Def. A.2, validated against klrw in R32 §2.0).

Inputs (all products-free):
  * states of the types and the stored idempotents g_T (g_json) of the whole types, from the part file
    SCRATCH/{31_parts,koszul4_parts}/CASE_part_0_of_M.pkl  (its "products" entry is dropped unread by R32_lib.load_case);
  * the arrows = {[q^1]C' = 1}, from 34_data/cartan_CASE.json.gz (34_cartan.py); compared with the part file's list.
For every WHOLE type T with neighbours N(T):
  * Id_U (identity component of the 2-cycle through a WHOLE neighbour U): closed formula r^{f_T+f_U} pi_*(E/e_K)
    (32 Prop. 32.4(c)) for inversion-free moves; identity component of the operator of Phi_TU Phi_UT (polynomial
    representation; Phi_TU = g_T psi_d psi_{w^U} g_U) at moves with same-colour inversions;
  * evaluation at |N(T)| + 8 random integer points (exact over Q), more points if the rank is short;
  * dim B_2(T,T) = #runs + #{delta = 2 self double cosets} (Lemma 32.0, R32_lib);
  * covered T (all neighbours whole): certificate rank(Id) = dim B_2(T,T)  =>  D_rule(T) := kernel (R32 §4);
  * uncovered whole T: the same over the whole neighbours only.  If rank(Id over whole nbrs) = dim B_2(T,T), the
    whole-neighbour 2-cycles span B_2(T,T), Id is injective on B_2(T,T), and the kernel is D(T) cap Q^{whole nbrs}
    ("partial rule", an OPTIONAL extra input of 34; recorded, used only where 34 says so).
Output 34_data/rule_CASE.json.gz: per type: nbrs, whole flags, dimB2, rank, cert, kernel rows (over the neighbour
INDEX in sorted nbrs; for uncovered types over the whole neighbours only, still indexed in sorted nbrs).

    sage -python 34_rule.py CASE [--covered-only]
"""
import os
import sys
import time
import json
import gzip
import random
from collections import Counter, defaultdict
from fractions import Fraction
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R32_lib as L  # noqa: E402

T0 = time.time()


def log(*a):
    print("[%7.1fs]" % (time.time() - T0), *a, flush=True)


def rank_and_kernel(cols):
    from sage.all import matrix, QQ
    if not cols:
        return 0, []
    M = matrix(QQ, [list(c) for c in cols]).transpose()
    K = M.right_kernel().basis()
    return M.rank(), [{i: Fraction(int(v[i].numerator()), int(v[i].denominator())) for i in range(len(v)) if v[i]}
                      for v in K]


def lemma320(adj, s):
    cos = L.double_cosets(adj, s, s)
    nid = sum(1 for c in cos if c["delta"] == 0)
    n2 = sum(1 for c in cos if c["delta"] == 2)
    return len(L.runs(s)) + n2, nid


def main():
    case = sys.argv[1]
    P0, whole = L.load_case(case)
    st = [L.parse_state(x) for x in P0["states"]]
    with gzip.open(os.path.join(HERE, "34_data", "cartan_%s.json.gz" % case), "rt") as f:
        cart = json.load(f)
    arrows = sorted(tuple(a) for a in cart["arrows"])
    assert cart["whole"] == whole
    same = arrows == sorted(tuple(a) for a in P0["arrows"])
    log("%s: arrows from [q^1]C' %d; equal to the part file's arrow list: %s" % (case, len(arrows), same))
    assert same
    nb = defaultdict(list)
    for (a, b) in arrows:
        nb[a].append(b)
    types = [T for T in range(len(st)) if whole[T]]
    covered = [T for T in types if all(whole[U] for U in nb[T])]
    todo = covered if "--covered-only" in sys.argv else types
    log("%s: %d types, %d whole, %d covered; processing %d" % (case, len(st), len(types), len(covered), len(todo)))
    R = L.Rep(case, len(st[0]), keep=False)
    gop = {}

    def G(X):
        if X not in gop:
            gop[X] = R.from_json(st[X], P0["g_json"][X])
        return gop[X]
    phic = {}

    def Phi(T, U, M):
        if (T, U) not in phic:
            opd, _ = R.word(st[T], L.bubble(M.d))
            opw, _ = R.word(st[U], L.bubble(M.wU))
            phic[(T, U)] = R.comp(R.comp(G(T), opd), R.comp(opw, G(U)))
            if len(phic) > 4000:
                phic.clear()
        return phic[(T, U)]
    stat = Counter()
    rnd = random.Random(34)
    out = {}
    for cnt, T in enumerate(todo):
        s = st[T]
        Us = sorted(nb[T])
        n = len(Us)
        dimB2, nid = lemma320(R.adj, s)
        assert nid == 1
        ids = []
        idx = []
        ninv = 0
        for i, U in enumerate(Us):
            if not whole[U]:
                continue
            M = L.Move(R, s, st[U])
            assert M.ok
            if not M.ncc:
                ids.append(M.id_formula())
            else:
                ninv += 1
                MU = L.Move(R, st[U], s)
                cyc = R.sym(R.comp(Phi(T, U, M), Phi(U, T, MU)), s)
                ids.append(cyc.get(R.ident, R.zero))
            idx.append(i)
        cov = (len(idx) == n)
        rid, ker = 0, []
        for attempt in range(4):
            m = len(idx) + 8 + 8 * attempt
            pts = []
            while len(pts) < m:
                p = [rnd.randint(-10 ** 6, 10 ** 6) for _ in range(len(s))]
                if all(f.denominator()(p) != 0 for f in ids):
                    pts.append(p)
            cols = [[L.qev(f, p) for p in pts] for f in ids]
            rid, ker = rank_and_kernel(cols)
            if rid >= dimB2 or rid == len(idx):
                break
        cert = (rid == dimB2)
        kerU = [{idx[i]: c for i, c in row.items()} for row in ker]
        tag = "covered" if cov else "uncovered whole"
        stat["%s: certificate rank(Id) = dim B_2(T,T) %s" % (tag, "holds" if cert else "fails")] += 1
        stat["%s: with inversion arrows" % tag if ninv else "%s: inversion-free" % tag] += 1
        out[str(T)] = dict(nbrs=Us, covered=cov, whole_idx=idx, dimB2=dimB2, rank=rid, cert=cert, ninv=ninv,
                           ker=[[[i, str(c)] for i, c in sorted(row.items())] for row in kerU])
        if (cnt + 1) % 100 == 0:
            log("   %d / %d types; %s" % (cnt + 1, len(todo), dict(stat)))
    with gzip.open(os.path.join(HERE, "34_data", "rule_%s.json.gz" % case), "wt") as f:
        json.dump(dict(case=case, types=out, stat=dict(stat)), f)
    log("RESULT %s:" % case)
    for k, v in sorted(stat.items()):
        log("   %s: %d" % (k, v))


if __name__ == "__main__":
    main()
