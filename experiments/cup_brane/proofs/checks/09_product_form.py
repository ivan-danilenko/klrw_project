"""
09 §3: normal forms of the gluing map of one adjacent step S_K -> S_L.

    sage -python 09_product_form.py CASE K L [conditions...]

Unknown: g = G_AB + G_BC + G_BB + G_AC on the cone S_K -> S_L (complete ansatz of the degree
of the gluing map, polynomial algebra over QQ), equation  d g + g d = 0.  Conditions that can be
imposed (any combination):
  product   G_AB is the identity on the strands of Y (right stack of S_L minus p) and G_BC the
            identity on the strands of X (left stack), G_BB a sum of terms that are the identity
            on Y or on X, G_AC = 0;
  dotfree   no dots;
  monotone  no strand crosses a red strand from right to left;
  noexch    no two strands of the same colour exchange their slots (sigma preserves states'
            slots: sigma = identity);
  natural:X  G_AB = lambda * (the natural map Psi^X / zeta) is not imposed; see 09_division.py.
Prints the dimension of the space of solutions, of the null-homotopic solutions (homotopies
respecting the same conditions), and whether the gluing map of the dump lies in the space.
"""
import sys, os, importlib, time
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("09_lib")
SQ = importlib.import_module("09_square")
from sage.all import QQ, matrix, vector  # noqa


def crossings(B, v, braid):
    """list of (left label, right label) of the crossings of the braid read from v."""
    lab = list(B.V[v].labels)
    out = []
    for i in braid.word():
        out.append((lab[i - 1], lab[i]))
        lab[i - 1], lab[i] = lab[i], lab[i - 1]
    return out


def make_allowed(B, k, l, conds):
    p, a, b1, b2, c = SQ.split(B, k, l)
    X = set(B.ideal[l])
    Y = set(B.elems) - set(B.ideal[k])
    a, b1, b2, c = set(a), set(b1), set(b2), set(c)

    def ok(v, w, b):
        ((braid, mon),) = list(b)
        sigma = B.sigma_of(v, w, braid)
        cr = crossings(B, v, braid)
        dots = [name for name in mon.variables() if str(name).startswith("x_")] if hasattr(mon, "variables") else []
        if "dotfree" in conds and any(str(x).startswith("x_") for x in mon.variables()):
            return False
        if "noexch" in conds and any(sigma[q] != q for q in B.elems):
            return False
        if "monotone" in conds:
            for (s, t) in cr:
                # s left of t before the crossing; s moves right, t moves left
                if s in ("WL", "WR"):
                    return False      # a black strand t crosses a red strand from right to left
        if "noAC" in conds and v in a and w in c:
            return False
        if "product" in conds:
            moved = {q for q in B.elems if sigma[q] != q or B.V[v].st[q] != B.V[w].st[sigma[q]]}
            touched = set()
            for s, t in cr:
                touched |= {s, t}
            dotted = set()
            for x in mon.variables():
                nm = str(x)
                if nm.startswith("x_"):
                    cc, idx = map(int, nm[2:].split("_"))
                    seen = 0
                    for lab in B.V[v].labels:
                        if lab not in ("WL", "WR") and B.colour[lab] == cc:
                            seen += 1
                            if seen == idx:
                                dotted.add(lab)
            inv = (moved | touched | dotted) - {p}
            if v in a and w in c:
                return False
            if v in a and w in b2:
                return not (inv & (Y | {"WR"}))
            if v in b1 and w in c:
                return not (inv & (X | {"WL"}))
            if v in b1 and w in b2:
                return not (inv & (Y | {"WR"})) or not (inv & (X | {"WL"}))
        return True
    return ok


def solve(B, k, l, conds, verbose=True):
    """Work in the complete ansatz; the conditions cut out a coordinate subspace S.
    chain = dim(chain maps in S), nullhomotopic = dim(null-homotopic maps (any homotopy) in S)."""
    Sk, Sl = B.by_env[k], B.by_env[l]
    dk, dl = B.env_d(k), B.env_d(l)
    allowed = make_allowed(B, k, l, conds) if conds else (lambda v, w, b: True)
    t = time.time()
    sysM = L.MapSystem(B, Sk, Sl, dk, dl, hshift=B.dd)
    M = sysM.matrix()
    N = len(sysM.vars)
    keep = [i for i, (v, w, b) in enumerate(sysM.vars) if allowed(v, w, b)]
    drop = [i for i in range(N) if i not in set(keep)]
    # chain maps supported on keep
    Mk = M.matrix_from_columns(keep)
    kerk = Mk.right_kernel_matrix()
    # null-homotopic maps
    sysH = L.MapSystem(B, Sk, Sl, dk, dl, hshift=0)
    vecs = []
    for (v, w, b) in sysH.vars:
        h = {v: {w: b}}
        img = B.add(B.compose(B.restrict(dk, tgt=lambda u: u == v), h), B.compose(h, dl), coeffs=[1, -1])  # gauge (1+h)D(1-h)
        vec, miss = sysM.vector_of(img)
        assert not miss
        vecs.append(vec)
    Hm = matrix(QQ, vecs) if vecs else matrix(QQ, 0, N)
    # null-homotopic maps supported on keep: combinations of rows of Hm vanishing on drop
    if Hm.nrows():
        Hd = Hm.matrix_from_columns(drop) if drop else matrix(QQ, Hm.nrows(), 0)
        comb = Hd.left_kernel_matrix()
        NH = (comb * Hm).matrix_from_columns(keep) if comb.nrows() else matrix(QQ, 0, len(keep))
        rNH = NH.rank()
    else:
        NH, rNH = matrix(QQ, 0, len(keep)), 0
    g = B.component(k, l)
    vg, miss = sysM.vector_of(g)
    in_space = (not miss) and all(vg[i] == 0 for i in drop)
    res = dict(ansatz=len(keep), chain=kerk.nrows(), nullhomotopic=rNH, quotient=kerk.nrows() - rNH,
               dump_in_space=in_space, seconds=round(time.time() - t, 1))
    if verbose:
        print("S_%d -> S_%d  conditions %s: %s" % (k, l, conds or "none", res))
    # solutions as full vectors
    full = []
    for i in range(kerk.nrows()):
        x = vector(QQ, N, sparse=True)
        for j, idx in enumerate(keep):
            x[idx] = kerk[i, j]
        full.append(x)
    return sysM, full, NH, res


if __name__ == "__main__":
    case, k, l = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    conds = sys.argv[4:]
    B = L.Brane(case)
    sysM, full, NH, res = solve(B, k, l, [c for c in conds if c != "--print"])
    if "--print" in conds:
        for i, x in enumerate(full):
            G = sysM.assemble(x)
            print("--- solution", i)
            for v in sorted(G):
                for w in sorted(G[v]):
                    print("  ", B.V[v], "->", B.V[w])
                    print(B.show(v, w, G[v][w], "      "))
