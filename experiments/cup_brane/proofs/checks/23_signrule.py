"""
23, round 4 -- search for a sign rule for the arrow scalars lambda of 23_closedA3.py (sl_4 omega_2).
lambda is defined up to the trivial rescalings lambda_a -> c mu_t / mu_s; with lambda = +-1 the question is whether
sign(lambda_a) * (-1)^{f(a)} is a coboundary (+ constant c) over GF(2) for a statistic f of the KLRW arrow diagram.
Statistics of the basis braid b of alpha_{T0 T1} (word read from the state of T0): crossings with the left / right red
strand (by direction: black strand moving left or right), black-black crossings of equal / adjacent / far colours, length,
sign of the coefficient of b in alpha (parameters 1), idempotent kinds of source / target.  Every subset of the
statistics is tested.  Pure Python.

    python3 23_signrule.py 23_data/closed_A3_w2.json
"""
import sys
import json
import itertools
from fractions import Fraction


def crossings(state, word):
    toks = state.split()
    lab = []
    nr = 0
    for t in toks:
        if t.startswith("W"):
            lab.append(("R", "L" if nr == 0 else "R"))
            nr += 1
        else:
            lab.append(("B", int(t[1:])))
    st = {}
    cur = list(lab)
    keys = ["RL+", "RL-", "RR+", "RR-", "same", "adj", "far"]
    for k in keys:
        st[k] = 0
    for i in word:
        a, b = cur[i - 1], cur[i]
        if a[0] == "R" or b[0] == "R":
            red, mv = (a, "+") if a[0] == "R" else (b, "-")      # '+': red strand moves right (black moves left)
            st["R" + red[1] + mv] += 1
        else:
            d = abs(a[1] - b[1])
            st["same" if d == 0 else ("adj" if d == 1 else "far")] += 1
        cur[i - 1], cur[i] = b, a
    st["len"] = len(word)
    return st


def gf2_solvable(rows, rhs, nvar):
    """solve A x = b over GF(2); rows = list of sets of variable indices"""
    piv = {}
    for r, b in zip(rows, rhs):
        r = set(r)
        b = b % 2
        while r:
            p = min(r)
            if p in piv:
                pr, pb = piv[p]
                r ^= pr
                b ^= pb
            else:
                piv[p] = (r, b)
                break
        else:
            if b:
                return False
    return True


def main():
    D = json.load(open(sys.argv[1]))
    lam, arr, ty = D["lam"], D["arrows"], D["types"]
    names = sorted(ty)
    vid = {n: i for i, n in enumerate(names)}
    data = []
    for key, a in arr.items():
        s, t = key.split("->")                 # representation arrow s -> t; KLRW element from t's state to s's state
        T0, T1 = a["klrw_from"], a["klrw_to"]
        st = crossings(ty[T0]["state"], a["basis_braid"])
        # sign of the coefficient of the basis braid in alpha (parameters 1)
        c = Fraction(0)
        for term in a["element"]:
            if term["word"] == a["basis_braid"] and not term["dots"]:
                c += Fraction(term["coeff"])
        st["coef<0"] = 1 if c < 0 else 0
        st["src_serre"] = 0 if ty[T0]["idempotent_kind"] == "e_s" else 1
        st["tgt_serre"] = 0 if ty[T1]["idempotent_kind"] == "e_s" else 1
        lv = Fraction(lam[key])
        data.append((s, t, 1 if lv < 0 else 0, st, c))
    keys = sorted(data[0][3])
    print("statistics:", keys)
    print("coefficient of the basis braid in alpha (parameters 1):", sorted(set(str(d[4]) for d in data)))
    nvar = len(names) + 1
    found = []
    for k in range(0, len(keys) + 1):
        for S in itertools.combinations(keys, k):
            rows, rhs = [], []
            for (s, t, sg, st, c) in data:
                rows.append({vid[s], vid[t], nvar - 1} - ({vid[s]} & {vid[t]}))
                rhs.append(sg + sum(st[x] for x in S))
            if gf2_solvable(rows, rhs, nvar):
                found.append(S)
        if found:
            break
    print("smallest subsets S with sign(lambda) * (-1)^{sum_S} a coboundary + constant:", found[:20])
    # kappa analysis
    byp = {}
    for (s, t, sg, st, c) in data:
        byp[(s, t)] = (sg, st)
    print("2-cycles: kappa = -1 iff ... (statistics of both directions summed):")
    good = []
    for k in range(0, 4):
        for S in itertools.combinations(keys, k):
            ok = True
            for (s, t), (sg, st) in byp.items():
                if (t, s) not in byp or s > t:
                    continue
                sg2, st2 = byp[(t, s)]
                if (sg + sg2) % 2 != sum(st[x] + st2[x] for x in S) % 2:
                    ok = False
                    break
            if ok:
                good.append(S)
        if good:
            break
    print("  smallest subsets explaining all 90 kappa:", good[:20])


if __name__ == "__main__":
    main()
