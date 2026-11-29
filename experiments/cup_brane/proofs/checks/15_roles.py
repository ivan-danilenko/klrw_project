"""
15 -- the multiplicities mu(q) of the raises (iii q) (p: BL>BR, q: BR>C, identity bijection, no dots) in an
N-representative (15_first record), against 12's role rule (12 section 6.2), on the Y side (right stack).

    python3 15_roles.py 15_data/first_A5_w2_s0.json [--q p6] [--all]

mu_N(q, U) = coeff * strand_sign * kappa(q), kappa(q) = eta(q)(-1)^{N(q)} (12 section 6.2), at every source U
with p up (BL) and q down (BR), q comparable with p.  Printed per q with at least one role: the roles of q
(pair, role, states of b', a, z_in, z_out) and the table  (states of the elements of the pairs) -> mu_N, mu_12.
"""
import os
import sys
import json
import importlib
from collections import defaultdict, Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("12_lib")
FG = importlib.import_module("12_full")


def load_step(R):
    case = R.get("case")
    if case is None:
        tag = R["tag"]
        t, rest = tag[0], tag[1:]
        rank = int(rest.split("_")[0])
        node = int(rest.split("_")[1][1:])
        case = [t, rank, node]
    P = L.Poset.minuscule(case[0], case[1], case[2])
    ctx = L.Ctx(P)
    ch = R["chains"]
    chains = dict(src=(list(ch["src"][0]), list(ch["src"][1])), tgt=(list(ch["tgt"][0]), list(ch["tgt"][1])))
    step = L.StepData(ctx, frozenset(R["J"]), R["p"], chains=chains)
    return P, ctx, step


def mu_table(R, P, step, gY):
    """(q, U) -> (mu_N, mu_12) for the Y-side raises"""
    S, p = step.S, step.p
    N = defaultdict(int)
    for t in R["N_terms"]:
        if t["sigma"]:
            continue
        mv = t["moves"].split()
        if len(mv) != 2 or "%s:BL>BR" % p not in mv:
            continue
        other = [m for m in mv if not m.startswith(p + ":")][0]
        q, st = other.split(":")
        if st != "BR>C" or t["dots"]:
            continue
        U = frozenset(z for z, s in t["source"].items() if s in ("BL", "C"))
        N[(q, U)] += int(t["coeff"]) * t["strand_sign"] * gY.sign_iii(q)
    out = {}
    for U in S.vertices():
        if p not in U:
            continue
        gen = {}
        for rec in gY.raw_terms(U):
            if rec[0] == "iii":
                gen[rec[6]["q"]] = rec[4]
        for q in step.Kp:
            if q in U or not P.comparable(p, q):
                continue
            out[(q, U)] = (N.get((q, U), 0), gen.get(q, 0))
    return out


def roles_of(gY, q):
    out = []
    for pi in gY.pairs["R"]:
        if pi["nz"] != 2:
            continue
        own = pi["b"] == gY.p
        if q == pi["zin"]:
            out.append(("zin", pi, own))
        if q == pi["a"]:
            out.append(("a", pi, own))
        if q == pi["zout"]:
            out.append(("zout", pi, own))
        if q == pi["b"]:
            out.append(("b", pi, own))
    return out


def main():
    R = json.load(open(sys.argv[1]))
    P, ctx, step = load_step(R)
    gY = FG.FullGen(step)
    tab = mu_table(R, P, step, gY)
    onlyq = sys.argv[sys.argv.index("--q") + 1] if "--q" in sys.argv else None
    print("%s: p=%s; right-stack pairs (a, b', z_in, z_out): %s" % (R["tag"], step.p,
          [(d["a"], d["b"], d["zin"], d["zout"]) for d in gY.pairs["R"]]))
    byq = defaultdict(list)
    for (q, U), v in tab.items():
        byq[q].append((U, v))
    for q in sorted(byq, key=lambda z: int(z[1:])):
        if onlyq and q != onlyq:
            continue
        rl = roles_of(gY, q)
        bad = sum(1 for U, (a, b) in byq[q] if a != b)
        if not rl and not bad and "--all" not in sys.argv:
            continue
        print("\n== q = %s: roles %s; sources %d, mu_N != mu_12 at %d" % (
            q, [(r, (pi["a"], pi["b"]), "own" if own else "spect") for r, pi, own in rl], len(byq[q]), bad))
        rel = []
        for r, pi, own in rl:
            for z in (pi["a"], pi["b"], pi["zin"], pi["zout"]):
                if z not in rel and z != q and z != step.p:
                    rel.append(z)
        cnt = Counter()
        for U, (a, b) in byq[q]:
            key = " ".join("%s=%s" % (z, "u" if z in U else "d") for z in rel)
            cnt[(key, a, b)] += 1
        for (key, a, b), c in sorted(cnt.items()):
            print("   %s : mu_N=%d mu_12=%d  (%d sources)%s" % (key, a, b, c, "" if a == b else "   <--"))


if __name__ == "__main__":
    main()
