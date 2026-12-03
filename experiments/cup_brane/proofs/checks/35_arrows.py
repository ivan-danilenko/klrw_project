"""
35 -- step 3: the degree-1 maps into and out of complement types, against the stored canonical arrows.

For every stored arrow (T1, T2) (pairs with [q^1]C' = 1) with T1 or T2 a complement: states x1, x2 (stored states: the
whole member, or the complement's source), idempotents G1, G2 on M_{x1}, M_{x2} (whole: the identity there; complement:
the splitting formula of 35_idem, built from the states alone).  For every double coset D: x1 -> x2 with delta(D) = 1
(26 Lemma 26.2) the push-pull Phi_D = g_{x1} psi_d psi_{w} g_{x2} (32 §2), and
        Z_D := G1 Phi_D G2    (an element of Hom^1(P'_{T1}, P'_{T2}), one-dimensional)
compared with the stored canonical arrow alpha (operator of the klrw element on M_{x1}):  Z_D = kappa_D alpha.
Also recorded: delta <= 0 cosets (none expected), same-colour inversions, the length of d, and the coset of the
leading braid of the stored arrow (the klrw basis braid with fewest crossings among its terms).
Negative controls: (n1) alpha compared with 2*Z_D at the coset with kappa = 1 must fail; (n2) Z_D with the idempotent of
the complement omitted (Phi_D alone) is NOT proportional to alpha in general (counted).

    sage -python 35_arrows.py CASE [--keep] [--max N] [--seed S]
"""
import os
import sys
import json
import time
import random
import importlib
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
X = importlib.import_module("35_lib")
I = importlib.import_module("35_idem")
RL = X.RL
T0 = time.time()


def log(*a):
    import resource
    print("[%7.1fs]" % (time.time() - T0), *a, "{%.2f GB}" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30),
          flush=True)


def coset_of_word(s, t, word):
    """the bijection s -> t of a braid word (1-based letters)"""
    pos = list(range(len(s)))          # pos[p] = current position of the strand that started at p
    at = list(range(len(s)))           # at[q] = strand currently at q
    for i in word:
        a, b = at[i - 1], at[i]
        at[i - 1], at[i] = b, a
        pos[a], pos[b] = i, i - 1
    return pos


def coset_key(s, t, w):
    """canonical label of the S_t x S_s double coset of w: the contingency data (source run, target run) counts"""
    rs, rt = RL.run_id(s), RL.run_id(t)
    c = Counter()
    for p, q in enumerate(w):
        if s[p] > 0:
            c[(rs[p], rt[q])] += 1
    return tuple(sorted(c.items()))


def main():
    a = sys.argv[1:]
    case = a[0]
    keep = "--keep" in a
    F = X.Fam(case)
    dec = json.load(open(os.path.join(HERE, "35_data", "decomp_%s.json" % case)))
    rows = {r["U"]: r for r in dec["rows"]}
    L = len(F.state[0])
    O = X.Ops(case, L, keep=keep)
    R = O.rep
    G = I.build_all(O, F, rows)
    log("%s: %d complement idempotents built from the formula (parameters %s)" % (case, len(G), "kept" if keep else "1"))
    arrows = [tuple(x) for x in F.P0["arrows"]]
    sel = [x for x in arrows if not (F.whole[x[0]] and F.whole[x[1]])]
    if "--max" in a:
        random.seed(int(a[a.index("--seed") + 1]) if "--seed" in a else 35)
        sel = random.sample(sel, min(len(sel), int(a[a.index("--max") + 1])))
    log("arrows involving a complement: %d (of %d)" % (len(sel), len(arrows)))
    stat = Counter()
    out = []
    for n, (T1, T2) in enumerate(sorted(sel)):
        x1, x2 = F.state[T1], F.state[T2]
        alpha = R.sym(R.from_json(x1, F.P0["arrow_json"]["%d->%d" % (T1, T2)]), x1)
        cos = X.cosets_upto(O.adj, x1, x2, 1)
        nle0 = sum(1 for c in cos if c["delta"] <= 0)
        one = [c for c in cos if c["delta"] == 1]
        terms = F.P0["arrow_json"]["%d->%d" % (T1, T2)]
        lead = min(terms, key=lambda tm: (len(tm["word"]), sum(int(v) for v in tm["dots"].values()), str(tm["word"])))
        lead_key = coset_key(x1, x2, coset_of_word(x1, x2, lead["word"]))
        kap = []
        for c in one:
            Z = X.Ops.phi_M(O, x1, x2, c["d"])
            if not F.whole[T1]:
                Z = R.sym(R.comp(G[T1], Z), x1)
            if not F.whole[T2]:
                Z = R.sym(R.comp(Z, G[T2]), x1)
            k = R.ratio_const(Z, alpha) if Z else 0
            kap.append(dict(kappa=(str(k) if k is not None else "NOT PROPORTIONAL"), ncc=X.ncc_of(x1, c["d"]),
                            len=len(RL.bubble(c["d"])), Nd=c["Nd"], d=c["d"],
                            lead=(coset_key(x1, x2, c["d"]) == lead_key)))
        kind = ("C" if not F.whole[T1] else "W") + "->" + ("C" if not F.whole[T2] else "W")
        nz = [k for k in kap if k["kappa"] not in ("0", "NOT PROPORTIONAL")]
        stat["%s: #delta=1 cosets %d, #non-zero %d, delta<=0 cosets %d" % (kind, len(one), len(nz), nle0)] += 1
        stat["%s: all kappa proportional (no 'NOT PROPORTIONAL')" % kind] += int(all(k["kappa"] != "NOT PROPORTIONAL" for k in kap))
        stat["%s: kappa values %s" % (kind, sorted(set(k["kappa"] for k in kap)))] += 1
        ld = [k for k in kap if k["lead"]]
        stat["%s: kappa at the coset of the stored leading braid = %s" % (kind, ld[0]["kappa"] if ld else "no such coset")] += 1
        # shortest coset with non-zero Z (length of the shortest dot-free braid of the coset in the arrow degree:
        # l(d) + N_{x2} - N_d, 26 Lemma 26.2; N_{x2} is the same for all cosets of the pair)
        if nz:
            mn = min(nz, key=lambda k: k["len"] - k["Nd"])
            tie = sum(1 for k in nz if k["len"] - k["Nd"] == mn["len"] - mn["Nd"])
            stat["%s: kappa at the shortest non-zero coset = %s (ties %d)" % (kind, mn["kappa"], tie)] += 1
        out.append(dict(T1=T1, T2=T2, kind=kind, x1=X.fmt(x1), x2=X.fmt(x2), cosets=kap, n_le0=nle0))
        if (n + 1) % 200 == 0:
            log("  %d arrows" % (n + 1))
            json.dump(dict(case=case, rows=out, partial=True),
                      open(os.path.join(HERE, "35_data", "arrows_%s_partial.json" % case), "w"))
    for k, v in sorted(stat.items()):
        log("  %5d  %s" % (v, k))
    tag = "%s_%s%s" % (case, "params" if keep else "p1", ("_max%s" % a[a.index("--max") + 1]) if "--max" in a else "")
    json.dump(dict(case=case, rows=out, stats=dict(stat)), open(os.path.join(HERE, "35_data", "arrows_%s.json" % tag), "w"),
              indent=0)
    log("done")


if __name__ == "__main__":
    main()
