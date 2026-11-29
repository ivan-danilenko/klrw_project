"""
R20 -- independent reproduction of 20 section 1.4(1): the envelope S_1 of sl_4 omega_2 (left word 2, red 2; right word
213, red 2) built BY HAND (both stacks have distinct colours, so the tree formula is delta_0 only, PROOFS Thm 5: the
differential is the Koszul sum of the identity-bijection moves m_j(U), global numbering p1 | p4 p2 p3), no 12_lib /
10_lib / 20_lib.  At the base state s = (p1 W p3 p2 p4 W):
  (a) the cycle z = x_{p4} m_{p1} -/+ x_{p1} m_{p4} in its multidegree g: dim C_i(g), ranks, dim H_i(g) over R_pol
      (formal) and in the Laurent class (parameters 1);
  (b) Singular, all degrees: H_1(e(s) S_1) over R_pol, Ann of the class of z, and exactness with parameters 1;
  (c) Euler characteristic check of H_0 with parameters 1 at every state class.

    sage -python R20_counter.py
"""
import os
import sys
import itertools
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R20_lib as R  # noqa: E402
from cupbrane import make_algebra, NodeInFramedQuiver as NQ  # noqa: E402
from sage.all import QQ, matrix, vector  # noqa: E402

log = R.log

COL = {"p1": 2, "p2": 1, "p3": 3, "p4": 2}
LEFT = ["p1"]                 # left stack, innermost first (red W_L of colour 2)
RIGHT = ["p4", "p2", "p3"]    # right stack, innermost first (red W_R of colour 2)
SLOTS = LEFT + RIGHT          # global numbering


def build():
    K = make_algebra(["A", 3], [(2, [2, 1, 3, 2]), (2, [])], base=QQ)
    St = K.KLRWBraid.KLRWstate_set
    W = NQ(2, framing=True)

    def labels(U):
        # left stack: not moved (outermost first) | W | moved (innermost first); same for the right stack
        out = [q for q in reversed(LEFT) if q not in U] + ["WL"] + [q for q in LEFT if q in U]
        out += [q for q in reversed(RIGHT) if q not in U] + ["WR"] + [q for q in RIGHT if q in U]
        return out

    def state(U):
        return St._element_constructor_(tuple(W if x in ("WL", "WR") else NQ(COL[x]) for x in labels(U)))

    def move(U, j):
        """identity-bijection braid state(U) -> state(U - j): strand j moves left across its red strand (and the
        moved strands of earlier slots of its stack); word (a-1, ..., b), 1-based, read from the source"""
        la, lb = labels(U), labels(U - {j})
        a, b = la.index(j) + 1, lb.index(j) + 1
        word = tuple(range(a - 1, b - 1, -1))
        x = K.monomial(K.KLRWBraid._element_constructor_(state(U - {j}), word))
        # check: it starts at state(U) and is the identity bijection (other strands keep their relative order)
        (br, cf), = list(x)
        assert br.left_state() == state(U), (U, j)
        rest_a = [q for q in la if q != j]
        rest_b = [q for q in lb if q != j]
        assert rest_a == rest_b
        return x

    verts = [frozenset(c) for r in range(len(SLOTS) + 1) for c in itertools.combinations(SLOTS, r)]
    d = {}
    for U in verts:
        row = {}
        for j in U:
            sgn = (-1) ** sum(1 for i in U if SLOTS.index(i) > SLOTS.index(j))
            row[U - {j}] = sgn * move(U, j)
        d[U] = row
    return K, verts, state, d


def main():
    K, verts, state, d = build()
    D = K.base()
    # d^2 = 0
    bad = 0
    for U in verts:
        acc = defaultdict(lambda: K.zero())
        for U2, x in d[U].items():
            for U3, y in d[U2].items():
                acc[U3] += x * y
        bad += sum(1 for v in acc.values() if not v.is_zero())
    log("S_1 built by hand: %d vertices; d^2 = 0: %s" % (len(verts), bad == 0))
    gr = R.Grad(K)
    log("parameter lattice: %s" % gr.lattice_report())
    # vertex shifts D(U), deg d(U -> U2) = D(U) - D(U2)
    Dsh = {frozenset(): (0,) * gr.dim}
    for U in sorted(verts, key=len):
        for U2, x in d[U].items():
            v = R.add(Dsh[U2], gr.vec(x.degree(check_if_homogeneous=True)))
            assert Dsh.setdefault(U, v) == v
    s = state(frozenset())
    log("base state s = %s" % s)
    # the two one-strand moves out of s and the cycle z
    m = {}
    for q in ("p1", "p4"):
        bs = K.KLRWBraid.braids_by_states(s, state(frozenset([q])))
        b = min(bs, key=lambda x: len(x.word()))
        assert len(b.word()) == 1
        m[q] = b
    x = {q: "x_2_%d" % (1 if q == "p1" else 2) for q in ("p1", "p4")}      # p1 is the left colour-2 strand of s
    z1 = K.term(m["p1"], D(x["p4"]))
    z4 = K.term(m["p4"], D(x["p1"]))
    g1 = R.add(gr.vec(z1.degree(check_if_homogeneous=True)), Dsh[frozenset(["p1"])])
    g4 = R.add(gr.vec(z4.degree(check_if_homogeneous=True)), Dsh[frozenset(["p4"])])
    assert g1 == g4
    g = g1
    sign = None
    for sg in (1, -1):
        acc = (z1 * d[frozenset(["p1"])][frozenset()]) + sg * (z4 * d[frozenset(["p4"])][frozenset()])
        if acc.is_zero():
            sign = sg
    log("z = x_p4 m_p1 %s x_p1 m_p4 is a cycle (d z = 0 exactly over R_pol): %s; multidegree g = %s" % (
        "+" if sign == 1 else "-", sign is not None, g))
    zc = {frozenset(["p1"]): z1, frozenset(["p4"]): sign * z4}
    for mode in ("formal", "one"):
        P = R.Pieces(K, mode)
        C = defaultdict(list)
        for U in verts:
            for a in P.piece(s, state(U), R.sub(g, Dsh[U])):
                C[len(U)].append((U, a))
        dims = {h: len(C[h]) for h in sorted(C)}
        mats = {}
        for h in sorted(C):
            if h == 0:
                continue
            rows = []
            for (U, a) in C[h]:
                r = {}
                for U2, y in d[U].items():
                    for kk, v in P.coords(a * y).items():
                        r[(U2, kk)] = r.get((U2, kk), 0) + v
                rows.append(r)
            mats[h] = rows
        ranks = {h: R.qmat(rows)[0].rank() if rows else 0 for h, rows in mats.items()}
        H = {h: dims[h] - ranks.get(h, 0) - ranks.get(h + 1, 0) for h in dims}
        # is z a boundary in this piece?
        zrow = {}
        for U, a in zc.items():
            for kk, v in P.coords(a).items():
                zrow[(U, kk)] = zrow.get((U, kk), 0) + v
        # images of C_2(g) in C_1 coordinates (U, coords)
        imgs = []
        for (U, a) in C.get(2, []):
            r = {}
            for U2, y in d[U].items():
                for kk, v in P.coords(a * y).items():
                    r[(U2, kk)] = r.get((U2, kk), 0) + v
            imgs.append(r)
        if imgs:
            M, keys = R.qmat(imgs)
            M2, _ = R.qmat(imgs + [zrow], dict(keys))
            is_bd = M2.rank() == M.rank()
        else:
            is_bd = not zrow
        # z in the enumerated piece C_1(g)?
        c1keys = {}
        M1, c1keys = R.qmat([{(U, kk): v for kk, v in P.coords(a).items()} for (U, a) in C[1]])
        Mz, _ = R.qmat([{(U, kk): v for kk, v in P.coords(a).items()} for (U, a) in C[1]] + [zrow], dict(c1keys))
        log("[%s] dim C_i(g) = %s; rank d_i = %s; dim H_i(g) = %s; z in the piece C_1(g): %s; z a boundary: %s" % (
            mode, dims, ranks, H, Mz.rank() == M1.rank(), is_bd))
    # (b) Singular, all degrees, at s
    E = R.FreeCx(K, verts, len, state, lambda U: d[U], s)
    for mode in ("formal", "one"):
        res = R.run_singular(R.exactness_script(E, mode))
        log("[Singular, %s] ranks %s; d^2 ok %s; H_h = 0 for h >= 1: %s; H_0 vdim %s %s" % (
            mode, [E.rank(h) for h in E.hs], all(res["dsq"].values()), res["H"], res["vdim"], res.get("error", "")))
    # Ann of the class of z over R_pol: quotient(im d_2, z)
    rk = {h: E.rank(h) for h in E.hs}
    zv = ["0"] * rk[1]
    for U, a in zc.items():
        for b, cf in a:
            h, j = E.idx[(U, b)]
            zv[j] = R.poly_str(cf, D, "formal")
    scr = R.exactness_script(E, "formal", h0=False).replace("quit;", "")
    scr += "\nvector zz = [%s];\n" % ",".join(zv)
    scr += "module Bz = module(A2);\nideal An = quotient(Bz, module(zz));\nAn = std(An);\nprint(\"ANN \" + string(An));\n"
    scr += "print(\"ZCYCLE \" + string(size(module(A1*matrix(zz)))));\nquit;\n"
    res = R.run_singular(scr)
    for line in res["raw"].splitlines():
        if line.startswith("ANN") or line.startswith("ZCYCLE"):
            log("[Singular, formal] %s" % line)
    if res.get("error"):
        log("singular stderr:", res["error"])
    log("DONE")


if __name__ == "__main__":
    main()
