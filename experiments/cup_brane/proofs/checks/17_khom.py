"""
17 -- discovery: the division equation with a normalisation nu,

    nu Psi = zeta' R + d_L k - k d_R          (complete homogeneous ansatz for R : C_L -> C_R and k : C_L -> C_R, |K| = |I| + 2)

solved exactly over QQ; k is sparsified (greedy, k-variables only; R re-solved), and R, k are printed by move pattern.
The solution R is then re-checked by direct composition (anti-chain; bare coefficient nu) and stored.

    python3 17_khom.py TYPE RANK RED WORD nu=<monomial> [--nosparse] [--store]
"""
import os
import sys
import json
import time
import importlib
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("17_lib")
T = importlib.import_module("16_lib")
log = L.log


def sparsify_k(res, rounds=1):
    """greedy: drop k-variables while the system stays solvable (R variables always kept)."""
    from sage.modules.free_module_element import vector
    A, b, x = res["A"], res["b"], res["x"]
    nR = res["nR"]
    keep_R = list(range(nR))
    active_k = [i for i in range(nR, len(x)) if x[i] != 0]
    for _ in range(rounds):
        changed = False
        for i in list(active_k):
            trial = [j for j in active_k if j != i]
            cols = keep_R + trial
            Asub = A.matrix_from_columns(cols)
            try:
                y = Asub.solve_right(b)
            except ValueError:
                continue
            active_k = trial
            x = vector(x.base_ring(), len(x), sparse=True)
            for j, val in zip(cols, y):
                x[j] = val
            changed = True
        if not changed:
            break
    return x


def run(ct, red, word, nu, sparse=True, store=False, verbose=True):
    t0 = time.time()
    st = L.Stack(ct, red, word)
    res = st.division(nu)
    if not res["solvable"]:
        log("  not solvable [%.1fs]" % (time.time() - t0))
        return st, None, None
    A = res["A"]
    ker = A.right_kernel_matrix()
    log("  kernel dimension of the (R, k) system: %d [%.1fs]" % (ker.nrows(), time.time() - t0))
    x = sparsify_k(res) if sparse else res["x"]
    sysm = res["sys"]
    km = sysm.assemble(res["ku"], x)
    Rm = sysm.assemble(res["Ru"], x)
    Rmap = defaultdict(dict)
    for (I, K), el in Rm.items():
        Rmap[I][K] = el
    kmap = defaultdict(dict)
    for (I, K), el in km.items():
        kmap[I][K] = el
    bad = st.anti_chain_defects(dict(Rmap))
    nk = sum(len(list(el)) for el in km.values())
    nR = sum(len(list(el)) for el in Rm.values())
    log("  k: %d components, %d terms; R: %d components, %d terms; R anti-chain defects (direct composition): %d [%.1fs]" % (
        len(km), nk, len(Rm), nR, len(bad), time.time() - t0))
    if verbose:
        log(" k:")
        L.print_map(st.S, dict(kmap), "k")
        log(" R:")
        L.print_map(st.S, dict(Rmap), "R")
    if store:
        path = os.path.join(HERE, "17_data", "edge_%s_%s_red%d_nu%s.json" % ("".join(map(str, ct)), L.wstr(word), red, nu.replace("*", "").replace("^", "")))
        json.dump(dict(ct=ct, red=red, word=L.wstr(word), nu=nu, R=T.map_to_json(dict(Rmap)), k=T.map_to_json(dict(kmap))),
                  open(path, "w"))
        log("  stored %s" % path)
    return st, dict(Rmap), dict(kmap)


if __name__ == "__main__":
    ct = [sys.argv[1], int(sys.argv[2])]
    red = int(sys.argv[3])
    word = [int(ch) for ch in sys.argv[4]]
    kw = dict(a.split("=", 1) for a in sys.argv[5:] if "=" in a)
    run(ct, red, word, kw.get("nu", "1"), sparse="--nosparse" not in sys.argv, store="--store" in sys.argv)
