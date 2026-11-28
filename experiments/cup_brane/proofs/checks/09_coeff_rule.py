"""
09 §2: the coefficient rule for the leading terms (i), (ii) of every adjacent gluing step.

    cd experiments/cup_brane && python3 proofs/checks/09_coeff_rule.py A3_w2 A4_w2 D4_w1 A3_w1 ...

For every pair of envelopes S_{J'} -> S_J with J' = J + {p} (adjacent weights), collect
  (i)  p: A -> B_R, every other element unchanged, identity bijection, no dots,
  (ii) p: B_L -> C, the same.
Check that each has a constant coefficient lambda (resp. mu) up to sign, over all source
vertices, in the polynomial normalisation (glue_analyze.nonneg_rescaling), and compare with

    lambda * e_X == mu * e_Y,     e_X = r_c^{2 N_X} prod_{y in J, c(y)~c} t_{c,c(y)} * u_k^{[c = k]},
                                  e_Y = r_c^{2 N_Y} prod_{y in K', c(y)~c} t_{c,c(y)} * u_{k*}^{[c = k*]},

c = c(p), N_X = #{y in J : c(y) = c}, N_Y = #{y in K' = P - J' : c(y) = c}, k, k* the colours of
W_L, W_R.  (e_X is the leading coefficient of P_X / zeta_X^2, the "renormalised bigon" of p
with the left stack; 09 §2.)  Pure Python.
"""
import sys, os, json
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "glue"))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import poset_table as PT  # noqa: E402
from degree_model import edges as dynkin_edges  # noqa: E402


def mono_mul(a, b, s=1):
    out = dict(a)
    for x, e in b.items():
        out[x] = out.get(x, 0) + s * e
    return {x: e for x, e in out.items() if e}


def analyse(case, poly=True, verbose=True):
    d, elems, colour, rows = PT.load(case, poly)
    ct = d["cartan_type"]
    E = dynkin_edges(ct)
    adj = lambda a, b: frozenset((a, b)) in E
    kL = int(d["left_framing"][1:])
    kR = int(d["right_framing"][1:])
    # ideal of every envelope
    envs = d["envelopes"]
    names = {}
    canon = []
    cnt = Counter()
    for c in envs[-1]["left_word"] + envs[-1]["right_word"]:
        cnt[c] += 1
        canon.append((c, cnt[c]))
    name = {x: "p%d" % (i + 1) for i, x in enumerate(canon)}
    ideal = {}
    for e in envs:
        cnt = Counter()
        J = set()
        for c in e["left_word"]:
            cnt[c] += 1
            J.add(name[(c, cnt[c])])
        ideal[e["index"]] = frozenset(J)
    P = set(elems)
    results = []
    for k in ideal:
        for l in ideal:
            if not (ideal[l] < ideal[k] and len(ideal[k]) == len(ideal[l]) + 1):
                continue
            (p,) = ideal[k] - ideal[l]
            c = colour[p]
            J = ideal[l]
            Kp = P - ideal[k]
            NX = sum(1 for y in J if colour[y] == c)
            NY = sum(1 for y in Kp if colour[y] == c)
            eX = Counter()
            eY = Counter()
            if NX:
                eX["r_%d" % c] += 2 * NX
            if NY:
                eY["r_%d" % c] += 2 * NY
            for y in J:
                if adj(c, colour[y]):
                    eX["t_%d_%d" % (c, colour[y])] += 1
            for y in Kp:
                if adj(c, colour[y]):
                    eY["t_%d_%d" % (c, colour[y])] += 1
            if c == kL:
                eX["u_%d" % c] += 1
            if c == kR:
                eY["u_%d" % c] += 1
            lam, mu = Counter(), Counter()
            for r in rows:
                if r["src_env"] != k or r["tgt_env"] != l or r["dots"]:
                    continue
                if any(r["sigma"][q] != q for q in elems):
                    continue
                changed = [q for q in elems if r["st_s"][q] != r["st_t"][q]]
                if changed != [p]:
                    continue
                mono = tuple(sorted(r["params"].items()))
                if (r["st_s"][p], r["st_t"][p]) == ("A", "BR"):
                    lam[mono] += 1
                elif (r["st_s"][p], r["st_t"][p]) == ("BL", "C"):
                    mu[mono] += 1
            ok = None
            if len(lam) == 1 and len(mu) == 1:
                (lm,), (mm,) = lam.keys(), mu.keys()
                ok = mono_mul(dict(lm), eX) == mono_mul(dict(mm), eY)
            res = dict(step=(k, l), p=p, colour=c, NX=NX, NY=NY, eX=dict(eX), eY=dict(eY),
                       lam=dict(lam), mu=dict(mu), rule=ok)
            results.append(res)
            if verbose:
                print("  S_%d -> S_%d  p=%s (c%d)  N_X=%d N_Y=%d  e_X=%s e_Y=%s | (i) %s  (ii) %s | rule %s" % (
                    k, l, p, c, NX, NY, PT_mono(eX), PT_mono(eY),
                    {PT_mono(dict(m)): n for m, n in lam.items()},
                    {PT_mono(dict(m)): n for m, n in mu.items()}, ok))
    return results


def PT_mono(m):
    return "*".join(x if e == 1 else "%s^%d" % (x, e) for x, e in sorted(dict(m).items())) or "1"


if __name__ == "__main__":
    cases = sys.argv[1:] or ["A1_w1", "A2_w1", "A3_w1", "A4_w1", "A5_w1", "A6_w1", "A3_w2", "A4_w2", "D4_w1"]
    allok = True
    for case in cases:
        print("case", case)
        res = analyse(case)
        good = sum(1 for r in res if r["rule"])
        print("  -> %d / %d adjacent steps satisfy lambda e_X = mu e_Y" % (good, len(res)))
        allok &= good == len(res)
    print("ALL OK" if allok else "SOME FAIL")
