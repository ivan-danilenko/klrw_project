"""
09 §12: corrected dot homotopies when a block contains a same-coloured pair.

    sage -python 09_dotfix.py CASE K L

Candidate: the corrected reverse move of a chain element y is the TRANSPOSE of the part of the
block differential whose mover is y (the elementary move of y together with all tree terms with
mover y: exchange pairs hanging on y), read on the b-cube (p a spectator):
    H~_y(v -> u) = transpose of d_{b2}(u -> v'')  for the terms of d with mover y,   v'' = partner of v.
Test: is  d H~_y + H~_y d  diagonal after a vertex sign twist?  Then rerun Rule 11.1 with H~ in place
of the bare reverse moves and check D^2 = 0 on the cone.
"""
import sys, os, importlib, itertools, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("09_lib")
SQ = importlib.import_module("09_square")
DV = importlib.import_module("09_division")
GEN = importlib.import_module("09_generator")
MI = importlib.import_module("09_mirror")


def mover_of(B, u, w, sigma):
    for q in B.elems:
        s0, s1 = B.V[u].st[q], B.V[w].st[sigma[q]]
        if (s0, s1) in (("BL", "A"), ("C", "BR")):
            return q
    return None


def corrected_H(B, p, k, l, y, b1, b2, db2):
    """transpose of the mover-y part of d on b2, as a map b1 -> b2."""
    low = {"A": "BL", "BR": "C"}
    H = {}
    for v in b1:
        if B.V[v].st[y] not in low:
            continue
        v2 = DV.partner(B, p, v, l, "BR")
        # terms of d_{b2} ending at v2 with mover y
        for u, row in db2.items():
            if v2 not in row:
                continue
            x = row[v2]
            part = B.KLRW.zero()
            for braid, coeff in x:
                sig = B.sigma_of(u, v2, braid)
                if mover_of(B, u, v2, sig) == y:
                    part += B.KLRW.term(braid, coeff)
            if part.is_zero():
                continue
            xt = MI.transpose_el(B, part)          # v2 -> u
            el = B.el(v, v2) * xt
            H.setdefault(v, {})
            H[v][u] = H[v].get(u, B.KLRW.zero()) + el
    return H


def diag_twist(B, p, H, db1, db2, block):
    basic = [(q, st) for q in block for st in ("A", "BL", "BR", "C")
             if len(set(B.V[v].st[q] == st for v in H)) == 2]
    for r in range(len(basic) + 1):
        for comb in itertools.combinations(basic, r):
            f = lambda v: sum(1 for (q, st) in comb if B.V[v].st[q] == st) % 2
            Ht = {v: {w: (-1) ** f(v) * x for w, x in row.items()} for v, row in H.items()}
            img = B.add(B.compose(db1, Ht), B.compose(Ht, db2))
            if all(all(B.V[w].st[q] == B.V[v].st[q] for q in B.elems if q != p) for v, row in img.items() for w in row):
                return Ht, img
    return None, None


if __name__ == "__main__":
    case, k, l = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    B = L.Brane(case)
    pr = GEN.predicted(B, k, l)
    p = pr["p"]
    _, a, b1, b2, c = SQ.split(B, k, l)
    dk, dl = B.env_d(k), B.env_d(l)
    db1, db2 = SQ.sub(B, dk, b1, b1), SQ.sub(B, dl, b2, b2)
    X = set(B.ideal[l]); Y = set(B.elems) - set(B.ideal[k])
    print("p =", p, "chains", pr["chX"], pr["chY"])
    for y in pr["chX"] + pr["chY"]:
        H = corrected_H(B, p, k, l, y, b1, b2, db2)
        nterms = sum(len(list(x)) for r in H.values() for x in r.values())
        lead = GEN.piece(B, p, b1, l, "BR", y, "BL" if y in X else "C")
        lt = GEN.propagate(B, lead, db1, db2, skip=lambda v, v2: B.V[v].st[y] != B.V[v2].st[y])
        Ht = img = None
        if lt is not None:
            sg = {}
            for v, row in lt.items():
                (w,) = row
                # leading (identity-bijection, dot-free) part of H~ at v -> w
                ld = B.KLRW.zero()
                for braid, coeff in H.get(v, {}).get(w, B.KLRW.zero()):
                    sig = B.sigma_of(v, w, braid)
                    if all(sig[q] == q for q in B.elems):
                        ld += B.KLRW.term(braid, coeff)
                kap = GEN.ratio(row[w], ld)
                if kap is None:
                    print("     leading term of H~ differs from the bare reverse move at", B.V[v])
                    kap = 1
                sg[v] = kap
            Ht = {v: {w: sg[v] * x for w, x in row.items()} for v, row in H.items()}
            img = B.add(B.compose(db1, Ht), B.compose(Ht, db2))
            if not all(all(B.V[w].st[q] == B.V[v].st[q] for q in B.elems if q != p) for v, row in img.items() for w in row):
                bad = [(v, w) for v, row in img.items() for w in row if any(B.V[w].st[q] != B.V[v].st[q] for q in B.elems if q != p)]
                print("     off-diagonal components:", len(bad), "e.g.", B.V[bad[0][0]], "->", B.V[bad[0][1]])
                print(B.show(bad[0][0], bad[0][1], img[bad[0][0]][bad[0][1]], "        "))
                Ht = None
        else:
            print("     sign propagation failed")
        print("  y =", y, "H~ terms", nterms, " [d,H~] diagonal after a twist:", Ht is not None, flush=True)
        if Ht is not None:
            v = sorted(img)[0]
            for w, x in img[v].items():
                print("     e.g. at", B.V[v], ":", B.show(v, w, x, ""))
