"""
17 -- Task B: the edge in the ROLE ANSATZ (17 section 3).  Roles of a word w = w'.m (minuscule-type):
    a  = the consecutive twin of m, a1 = the other twin (N = 2),
    z  = the innermost linker of (a, m) carrying the normalisation nu_z, z0 = its consecutive twin (z0 < a, Lemma 1.1),
    y  = the innermost free linker of the arc (z0, z) other than a,
    z1 = the innermost free linker of the arc (a1, m) (N = 2).
Allowed terms (bijection sigma, raised slot t with K = sigma(I) + t):
    S0  (id, m)                                   bare move
    S1  ((a m), z)                                hand-over of the consecutive twin, z raised
    S2-6 ((a m)(z0 z), t in {z0, z, y})           hand-over with the pair (z0, z) exchanged
    S7  ((a1 m), z1)                              hand-over of the other twin, free linker raised       (N = 2)
    S8-11 (3-cycles a1 -> a -> m -> a1 and inverse, t in {a1, m, z1})                                    (N = 2)
The local lift is run in this ansatz with the local kernels reported (kernel 0 = the edge is unique in the ansatz),
re-checked by direct composition, stored, and its coefficients are printed by shape with fitted sign rules (17_signfit).

    python3 17_rule_e.py TYPE RANK RED WORD [z=<slot>]
"""
import os
import sys
import json
import time
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("17_lib")
LF = importlib.import_module("17_lift")
CP = importlib.import_module("17_campaign")
RD = importlib.import_module("17_rdiv")
T = importlib.import_module("16_lib")
log = L.log


def roles(st, z=None):
    S, m = st.S, st.m
    a = st.same[-1]
    _, pred = CP.predicted(st)
    if z is None:
        gens = CP.minimal_gens(S.D, [nu for _, nu in pred])
        cands = [zz for zz, nu in pred if nu in gens]
        # prefer the linker whose twin lies between the last two twins of m (17 section 3.2)
        lo = st.same[-2] if st.N >= 2 else 0
        good = [zz for zz in cands if RD.twin_of(S, zz) and RD.twin_of(S, zz) > lo]
        z = (good or cands)[0]
    nu = dict(pred)[z]
    z0 = RD.twin_of(S, z)
    d = S.col(z)
    ys = [y for y in range(z0 + 1, z) if y != a and y not in st.same and L6adj(S, S.col(y), d) and RD.is_free(S, y)]
    y = ys[0] if ys else None
    r = dict(m=m, a=a, z=z, z0=z0, y=y, nu=nu)
    if st.N >= 2:
        a1 = st.same[-2]
        # z1: the linker of (a1, a) other than z0 (free); else the innermost free linker of (a1, m)
        z1s = [t for t in RD.linkers_of_arc(S, a1, a) if t != z0 and RD.is_free(S, t)]
        z1s = z1s or [t for t in RD.linkers_of_arc(S, a1, m) if RD.is_free(S, t)]
        r.update(a1=a1, z1=z1s[0] if z1s else None)
    return r


def L6adj(S, c1, c2):
    L6 = importlib.import_module("06_lib")
    return L6.adjacent(S, c1, c2)


def patterns(rl):
    m, a, z, z0, y = rl["m"], rl["a"], rl["z"], rl["z0"], rl["y"]
    pats = [({}, {m}), ({a: m, m: a}, {z}), ({a: m, m: a, z0: z, z: z0}, {z0, z} | ({y} if y else set()))]
    if "a1" in rl:
        a1, z1 = rl["a1"], rl["z1"]
        if z1:
            pats.append(({a1: m, m: a1}, {z1}))
        pats.append(({a1: a, a: m, m: a1}, {a1, m} | ({z1} if z1 else set())))
        pats.append(({a1: m, a: a1, m: a}, {a1, m} | ({z1} if z1 else set())))
    return pats


def make_allowed(rl, mm):
    pats = []
    for sd, ts in patterns(rl):
        sig = tuple(sd.get(s, s) for s in range(1, mm + 1))
        pats.append((sig, ts))

    def allowed(I, sig, K):
        for s2, ts in pats:
            if sig == s2:
                img = frozenset(sig[s - 1] for s in I)
                extra = K - img
                return len(extra) == 1 and next(iter(extra)) in ts
        return False
    return allowed


def run(ct, red, word, z=None, store=True):
    t0 = time.time()
    st = L.Stack(ct, red, word)
    rl = roles(st, z)
    Lf = LF.Lifter(st, rl["nu"], 12, monotone=True, allowed=make_allowed(rl, st.m))
    ok = Lf.run(joint=1, verbose=False)
    bad = len(st.anti_chain_defects(Lf.R)) if ok else None
    nt = sum(len(list(e)) for r in Lf.R.values() for e in r.values()) if ok else 0
    log("  role ansatz %s red %d roles %s: %s, %d terms, total local kernel %d [%.1fs]" % (
        L.wstr(word), red, rl, ("edge exists (anti-chain defects %d)" % bad) if ok else "NOT solvable", nt, Lf.kernel, time.time() - t0))
    path = None
    if ok and bad == 0 and store:
        path = os.path.join(HERE, "17_data", "rolee_%s_%s_red%d_z%d.json" % ("".join(map(str, ct)), L.wstr(word), red, rl["z"]))
        json.dump(dict(ct=ct, red=red, word=L.wstr(word), nu=rl["nu"], roles=rl, R=T.map_to_json(Lf.R)), open(path, "w"))
    return ok and bad == 0, Lf.kernel, rl, path


if __name__ == "__main__":
    ct = [sys.argv[1], int(sys.argv[2])]
    red = int(sys.argv[3])
    word = [int(ch) for ch in sys.argv[4]]
    kw = dict(a.split("=", 1) for a in sys.argv[5:] if "=" in a)
    ok, ker, rl, path = run(ct, red, word, int(kw["z"]) if "z" in kw else None)
    if path:
        SF = importlib.import_module("17_signfit")
        SF.main(path, "R")
