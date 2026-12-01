"""
27 round 2 -- comparison of the canonical basis B of VV_0 computed by 27_cb_run.py (quantum group only) with front 26's
types.  Front 26's data enter ONLY here, as the objects compared against:
  26_data/terms_CASE.json      (each type: integer combination of states = its class [P'_T] by 26's construction; Ext)
  26_data/kosz26L_CASE.json.gz (the stored minimal resolution: summands with type and homological degree)

(a) each of 26's classes, mapped to VV_0 by s -> m_s, is expanded in B (exact, interpolated): (II) predicts a single
    element with coefficient 1, distinct for distinct types; this gives the bijection type <-> B (forced by equality of
    vectors).  Then E_T (coefficient of [L]) vs 26's Ext and vs the summand counts of the stored resolution.
(b) the Euler-form Gram matrix of B -- computed from MY structured states (b = sum_s C_s m_s, C = M^-1 P) with the
    word pairing of 27_cb_lib.StatePairing -- against 26's C' (the same pairing applied to 26's combinations), at
    several points, under the bijection of (a).  Also a factorisation check of the pairing through VV_0 (extra random
    states paired two ways).
    sage -python 27_cb_cmp26.py CASE [--gram-points 3]
"""
import sys, os, json, gzip, importlib, time, random
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("27_cb_lib")
p = L.PRIME


def sage_inverse(Mk):
    from sage.all import GF, matrix
    M = matrix(GF(p), Mk.tolist())
    return np.array(M.inverse().list(), dtype=np.int64).reshape(Mk.shape)


def main():
    case = sys.argv[1]
    args = sys.argv[2:]
    ngp = int(args[args.index("--gram-points") + 1]) if "--gram-points" in args else 3
    t0 = time.time()

    def log(*a):
        print(*a, "(%.0f s)" % (time.time() - t0), flush=True)

    ld = L.Loaded(case, HERE, log=lambda *a: None)
    cs = ld.cs
    d = ld.d
    log("%s: my canonical basis loaded (dim %d), numeric machinery at %d fresh points" % (case, ld.dim, len(ld.pts)))
    t26 = json.load(open(os.path.join(HERE, "26_data", "terms_%s.json" % case)))
    types = t26["types"]
    combos = [[(s, int(c)) for s, c in T["combination"]] for T in types]
    ncomp = sum(1 for cb in combos if len(cb) > 1)
    log("26's types: %d (%d given by a combination of >= 2 states); distinct states involved: %d"
        % (len(types), ncomp, len(set(s for cb in combos for s, _ in cb))))
    exps, bad, _ = ld.expand_states(None, combos)
    log("(a) expansions of 26's classes in B interpolated; inconsistent entries: %d" % bad)
    single = [len(e) == 1 and list(e.values())[0] == {0: 1} for e in exps]
    nsingle = sum(single)
    fails = [i for i, s in enumerate(single) if not s]
    log("(a) 26's classes equal to ONE element of B with coefficient 1: %d / %d (complements among them: %d / %d)"
        % (nsingle, len(types), sum(1 for i, cb in enumerate(combos) if len(cb) > 1 and single[i]), ncomp))
    for i in fails[:10]:
        log("   FAIL type %d %s: expansion %s" % (i, combos[i][:3], {k: v for k, v in list(exps[i].items())[:6]}))
    bij = {i: list(exps[i])[0] for i in range(len(types)) if single[i]}
    inj = len(set(bij.values())) == len(bij)
    log("(a) bijection type -> B: %d types mapped, injective: %s, onto: %s" % (len(bij), inj,
                                                                              len(set(bij.values())) == ld.dim))
    json.dump({"case": case, "type_to_b": {str(i): int(k) for i, k in bij.items()},
               "complement_types": [i for i, cb in enumerate(combos) if len(cb) > 1]},
              open(os.path.join(HERE, "27_data", "cb_bij26_%s.json" % case), "w"))
    mfile = os.path.join(HERE, "27_data", "cb_mono_%s.json" % case)
    if os.path.exists(mfile):
        mono = json.load(open(mfile))
        nm_set = set(mono["nonmonomial"])
        comp_img = set(bij[i] for i, cb in enumerate(combos) if len(cb) > 1 and i in bij)
        log("(c) non-monomial elements of B (27_cb_mono.py) = images of 26's complement types: %s (%d vs %d)"
            % (nm_set == comp_img, len(nm_set), len(comp_img)))
    # E vs 26's Ext
    def strip(x):
        x = list(x or [])
        while x and x[-1] == 0:
            x.pop()
        return x
    eq = sum(1 for i, k in bij.items() if strip(d["E"][k]) == strip(types[i]["ext"]))
    log("(a) E_T (coefficient of [L] in my B) = 26's Ext, type by type: %d / %d" % (eq, len(bij)))
    # stored minimal resolution
    kfile = os.path.join(HERE, "26_data", "kosz26L_%s.json.gz" % case)
    if os.path.exists(kfile):
        kz = json.load(gzip.open(kfile, "rt"))
        cnt = defaultdict(lambda: defaultdict(int))
        byh = defaultdict(int)
        for sm in kz["summands"]:
            cnt[sm["type"]][sm["h"]] += 1
            byh[sm["h"]] += 1
        hmax = max(byh)
        log("    stored resolution %s: %d summands, by degree %s" % (os.path.basename(kfile), len(kz["summands"]),
                                                                   [byh[h] for h in range(hmax + 1)]))
        eqk = 0
        eqk26 = 0
        for i, k in bij.items():
            poly = [cnt[i][h] for h in range(hmax + 1)]
            if strip(poly) == strip(d["E"][k]):
                eqk += 1
            if strip(poly) == strip(types[i]["ext"]):
                eqk26 += 1
        log("(a) summands of the stored resolution per type and degree = E_T of my B: %d / %d  (= 26's Ext: %d)"
            % (eqk, len(bij), eqk26))
        log("    my terms by h %s, total %d" % (d["terms"], sum(d["terms"])))
    # ---- (b) Gram matrices
    sp = L.StatePairing(cs)
    nm = ld.nm
    st_my = d["structured_states"]
    parse = lambda s: L.Engine.parse(s, cs)
    my_parsed = [parse(_fix(s, cs)) for s in st_my]
    st26 = list(dict.fromkeys(s for cb in combos for s, _ in cb))
    p26 = [parse(s) for s in st26]
    sidx = {s: i for i, s in enumerate(st26)}
    Cm = np.zeros((len(st26), len(types)), dtype=np.int64)
    for ti, cb in enumerate(combos):
        for s, c in cb:
            Cm[sidx[s], ti] = (Cm[sidx[s], ti] + c) % p
    order_my = [bij[i] for i in range(len(types))] if len(bij) == len(types) else None
    rnd = random.Random(5)
    for k in range(ngp):
        pw = nm.pw[:, k]
        cpn = 1
        for _ in range(cs.N):
            cpn = cpn * int(nm.c[k]) % p
        qfi = {a: int(nm.qfinv[a][k]) for a in nm.qfinv}
        # 26's C'
        G26 = sp.gram_at(p26, p26, pw, nm.EMAX, cpn, qfi)
        Cp = L.matmul_mod(L.matmul_mod(Cm.T, G26), Cm)
        # mine: b = sum_s C_s m_s over my structured states
        M = ld.eng.vectors(my_parsed, k)[ld.perm]
        Pk = ld.P_at(k)
        Cs = L.matmul_mod(sage_inverse(M), Pk)
        Gs = sp.gram_at(my_parsed, my_parsed, pw, nm.EMAX, cpn, qfi)
        GB = L.matmul_mod(L.matmul_mod(Cs.T, Gs), Cs)
        if order_my is not None:
            o = np.array(order_my)
            same = int(np.sum(GB[np.ix_(o, o)] == Cp))
            log("(b) point %d: Euler-form Gram of my B (from my structured states) = 26's C' under the bijection: "
                "%d / %d entries" % (k, same, Cp.size))
        # factorisation check: random extra states (the 26 states) paired two ways
        sample = rnd.sample(range(len(st26)), min(200, len(st26)))
        Xs = [p26[i] for i in sample]
        V = ld.eng.vectors(Xs, k)[ld.perm]                        # e-coords
        coef = L.matmul_mod(sage_inverse(M), V)                    # m_x = sum_s coef_s m_s
        G_direct = sp.gram_at(Xs, my_parsed[:300], pw, nm.EMAX, cpn, qfi)
        G_via = L.matmul_mod(coef.T, Gs[:, :300])
        log("    point %d: factorisation of the pairing through VV_0 (200 x 300 pairs, direct vs via the basis): %s"
            % (k, bool(np.all(G_direct == G_via))))
    log("done")


def _fix(s, cs):
    """structured states are stored with 'W' for both reds; give them the case's red labels"""
    toks = s.split()
    out = []
    r = 0
    for tk in toks:
        if tk == "W":
            out.append(cs.red_left if r == 0 else cs.red_right)
            r += 1
        else:
            out.append(tk)
    return " ".join(out)


if __name__ == "__main__":
    main()
