"""
12 -- print a stored N-representative (adjacent components) in 12's conventions (tree envelopes,
twist (-1)^{|U|} applied for tree records), grouped by move pattern, with the exterior sign of the
naive rule for comparison:  ext = sign of P o (in-place replacement along the vertex change).

    python3 12_show.py A3_w2_tree 1 [--sources]
"""
import os
import sys
import importlib
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("12_lib")
DA = importlib.import_module("12_data")
log = L.log


def naive_ext(step, U, U2):
    """P o (replace the removed generators by the added ones, in increasing slot order)"""
    S, T = step.S, step.T
    rem = sorted(U - U2, key=lambda q: S.slot_of[q])
    add = sorted(U2 - U, key=lambda q: T.slot_of[q])
    if len(rem) != len(add):
        return None
    return L.ext_sign(S, U, T, U2, dict(zip(rem, add)))


def terms_of(step, M, tree):
    out = []
    for U, row in M.items():
        for U2, x in row.items():
            for b, cf in x:
                lab = list(step.S.labels(U))
                for letter in b.word():
                    lab[letter - 1], lab[letter] = lab[letter], lab[letter - 1]
                sig = {a: c for a, c in zip(lab, step.T.labels(U2)) if a not in ("WL", "WR")}
                c = cf * ((-1) ** len(U) if tree else 1)
                out.append((U, U2, L.describe(step.S, U, step.T, U2, sig), c, sig))
    return out


if __name__ == "__main__":
    case, k = sys.argv[1], int(sys.argv[2])
    tree = case.endswith("_tree")
    for ci, ctx, kk, j, p, step, M, n in DA.load_case(case):
        if kk != k:
            continue
        log("S_%d -> S_%d, p = %s; chains src %s tgt %s" % (k, j, p, step.chains["src"], step.chains["tgt"]))
        groups = defaultdict(list)
        for U, U2, mv, c, sig in terms_of(step, M, tree):
            groups[mv].append((U, U2, c))
        for mv in sorted(groups, key=lambda m: (len(m.split()), m)):
            lst = groups[mv]
            log("  [%s]  %d sources" % (mv, len(lst)))
            for U, U2, c in sorted(lst, key=lambda z: L.fmt_st(step.S, z[0])):
                e = naive_ext(step, U, U2)
                st = step.S.st(U)
                log("      %-34s  %-40s ext %s  ratio %s" % (
                    " ".join("%s=%s" % (q, st[q]) for q in sorted(st, key=lambda z: int(z[1:])) if q != p),
                    str(c), e, (c / e) if e else None))
