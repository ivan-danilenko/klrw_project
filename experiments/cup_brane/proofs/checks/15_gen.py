"""
15 -- 12's sigma-symmetric generator with the corrections extracted in 15_gluing_data.md section 5:

  (A) attachment rule (replaces 12's dot completion DX): for every Y-side term T with an exchanged pair and
      every pair pi2 = (a2 inner, b2 outer) of the right stack in the TREE STATE (a2 down, b2 up), disjoint from
      p and from the elements moved / exchanged by T, whose linkers contain exactly one CONNECTOR of T, the
      child T o swap(pi2) (labels of a2, b2 exchanged, regions kept; monomial from the degree) is added with
      sign  kappa(child) = kappa(T) * (-1)^{[connector is the outer member of its pair]}.
      Connectors: the members of the exchanged pairs of T that are linkers of pi2 -- there must be exactly one;
      if T is dotted, that connector must carry a dot of T (the child is undotted: the dot is consumed).  Children are undotted and are
      themselves parents (recursively), each set of attached pairs once.
  (M) multiplicity rule for (iii q) (flag 'mu1'): if q is the inner member a of a spectator pair pi and also the
      inner linker z_in of another pair pi' whose roles count (b'(pi') comparable with p, 12 section 6.2), and pi is
      interlaced with the own pair, the a-role contributes (value - 1) instead of value.
      Flag 'mu2' (rule M''): pi and pi' both spectator pairs (pi' not the own pair), b'(pi') comparable with p,
      without the condition "pi interlaced with the own pair".
      Flag 'mu3' (rule M3, the one kept): q = a(pi) = z_in(pi') with b'(pi') a linker of pi (pi and pi'
      interlaced through q), b'(pi) and b'(pi') both comparable with p (both roles count).  [fitted on sl_6 omega_2 step 0 only; see the write-up]

    python3 15_gen.py A 5 3 --steps 2 [--flags mu1] [--sample N] [--compare]   (--compare: against 15_data/first_<tag>.json)
"""
import os
import sys
import json
import time
import random
import importlib
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
L = importlib.import_module("12_lib")
FG = importlib.import_module("12_full")
SG = importlib.import_module("12_sigma")
SC = importlib.import_module("12_scale")
log = L.log
ORIG = FG.FullGen


class FullGen15(ORIG):
    def __init__(self, step, flags=None):
        flags = set(flags or []) | {"no_dotcorr"}
        ORIG.__init__(self, step, flags)
        self.attach_stats = Counter()

    def raw_terms(self, U):
        base = ORIG.raw_terms(self, U)
        st = self.S.st(U)
        if st[self.p] == "A":
            return base
        if "mu1" in self.flags or "mu2" in self.flags or "mu3" in self.flags:
            base = self.mu_fix(U, base)
        if "no_attach" in self.flags:
            return base
        return base + self.attachments(U, base)

    # -- (M)
    def mu_fix(self, U, recs):
        tst = dict(self.S.st(U))
        tst[self.p] = "BR"
        own = [pi for pi in self.pairs["R"] if pi["b"] == self.p and pi["nz"] == 2]
        out = []
        for rec in recs:
            if rec[0] != "iii":
                out.append(rec)
                continue
            q = rec[6]["q"]
            dec = 0
            for pi in self.pairs["R"]:
                if pi["nz"] != 2 or pi["a"] != q or pi["b"] == self.p:
                    continue
                if "mu3" in self.flags:
                    if not self.P.comparable(self.p, pi["b"]):
                        continue          # the a-role of q counts only if b'(pi) is comparable with p
                    # rule M3: pi' interlaced with pi through q: q = a(pi) = z_in(pi'), b'(pi') a linker of pi,
                    # and the roles of pi' count (b'(pi') comparable with p)
                    if not any(q == pj["zin"] and pj["b"] in (pi["zin"], pi["zout"]) and pj["b"] != self.p
                               and self.P.comparable(self.p, pj["b"])
                               for pj in self.pairs["R"] if pj is not pi and pj["nz"] == 2):
                        continue
                elif "mu2" in self.flags:
                    # rule M'': pi' a SPECTATOR pair (not the own pair) whose b' is comparable with p
                    if not any(q == pj["zin"] and pj["b"] != self.p and self.P.comparable(self.p, pj["b"])
                               for pj in self.pairs["R"] if pj is not pi and pj["nz"] == 2):
                        continue
                elif not any(q == pj["zin"] and (pj["b"] == self.p or self.P.comparable(self.p, pj["b"]))
                             for pj in self.pairs["R"] if pj is not pi and pj["nz"] == 2):
                    continue
                if "mu2" not in self.flags and "mu3" not in self.flags and not any(self.interlaced(pi, o) for o in own):
                    continue
                dec += 1
            if dec:
                m = rec[4] - dec
                if m == 0:
                    continue
                rec = (rec[0], rec[1], rec[2], rec[3], m) + tuple(rec[5:])
            out.append(rec)
        # (iii q) with mu_12 = 0 but a decrement: a new term with multiplicity -1
        have = set(r[6]["q"] for r in recs if r[0] == "iii")
        for q in self.P.elems:
            if q == self.p or q in have or self.up(tst, q) or not self.P.comparable(self.p, q):
                continue
            dec = 0
            for pi in self.pairs["R"]:
                if pi["nz"] != 2 or pi["a"] != q or pi["b"] == self.p:
                    continue
                if "mu3" in self.flags:
                    if not self.P.comparable(self.p, pi["b"]):
                        continue          # the a-role of q counts only if b'(pi) is comparable with p
                    # rule M3: pi' interlaced with pi through q: q = a(pi) = z_in(pi'), b'(pi') a linker of pi,
                    # and the roles of pi' count (b'(pi') comparable with p)
                    if not any(q == pj["zin"] and pj["b"] in (pi["zin"], pi["zout"]) and pj["b"] != self.p
                               and self.P.comparable(self.p, pj["b"])
                               for pj in self.pairs["R"] if pj is not pi and pj["nz"] == 2):
                        continue
                elif "mu2" in self.flags:
                    # rule M'': pi' a SPECTATOR pair (not the own pair) whose b' is comparable with p
                    if not any(q == pj["zin"] and pj["b"] != self.p and self.P.comparable(self.p, pj["b"])
                               for pj in self.pairs["R"] if pj is not pi and pj["nz"] == 2):
                        continue
                elif not any(q == pj["zin"] and (pj["b"] == self.p or self.P.comparable(self.p, pj["b"]))
                             for pj in self.pairs["R"] if pj is not pi and pj["nz"] == 2):
                    continue
                if "mu2" not in self.flags and "mu3" not in self.flags and not any(self.interlaced(pi, o) for o in own):
                    continue
                dec += 1
            if dec and q in self.depth and self.depth[q][0] == "R":
                out.append(("iii", (U - {self.p}) | {q}, None, None, -dec, self.sign_iii(q), dict(q=q)))
        return out

    def interlaced(self, p1, p2):
        """12 section 3.5: a(p1) is a linker of p2 and b(p2) a linker of p1, or vice versa"""
        z1, z2 = {p1["zin"], p1["zout"]}, {p2["zin"], p2["zout"]}
        return (p1["a"] in z2 and p2["b"] in z1) or (p2["a"] in z1 and p1["b"] in z2)

    # -- (A)
    def attachments(self, U, recs):
        tst = dict(self.S.st(U))
        tst[self.p] = "BR"
        pairs = [pi for pi in self.pairs["R"] if pi["nz"] == 2]
        outer = {}
        for pi in pairs:
            outer[pi["a"]] = False
            outer[pi["b"]] = True
        out = []
        seen = set()
        todo = []
        for rec in recs:
            sig = rec[2]
            if not sig:
                continue
            exch = [frozenset((x, y)) for x, y in sig.items() if x != y and sig.get(y) == x]
            if not exch:
                continue
            cons = set(x for e in exch for x in e)
            dotted = set(rec[3][1:]) if rec[3] is not None else None
            todo.append((rec, cons, frozenset(exch), dotted))
        while todo:
            rec, cons, exch, dotted = todo.pop()
            kind, U2, sig, dspec, mult, sgn = rec[:6]
            involved = set(x for e in exch for x in e) | {self.p}
            moved = set(z for z in self.P.elems if (z in U) != (z in U2) and z != self.p)
            for pi2 in pairs:
                a2, b2 = pi2["a"], pi2["b"]
                if {a2, b2} & (involved | moved):
                    continue
                if self.up(tst, a2) or not self.up(tst, b2):
                    continue
                lk = {pi2["zin"], pi2["zout"]}
                cc = [z for z in cons if z in lk]
                if len(cc) != 1:
                    if len(cc) > 1:
                        self.attach_stats["skipped_two_connectors"] += 1
                    continue
                z = cc[0]
                if dotted is not None and z not in dotted:
                    continue                  # a dotted parent: only a DOTTED connector (the dot is consumed)
                s = -1 if outer.get(z, False) else 1
                exch2 = exch | {frozenset((a2, b2))}
                key = (U2, exch2, rec[0] if dspec is None else "d")
                U3 = (U2 - {a2}) | {b2} if False else (U2 - {b2}) | {a2}
                sig3 = dict(sig)
                sig3[a2], sig3[b2] = sig.get(b2, b2), sig.get(a2, a2)
                k2 = (U3, tuple(sorted(sig3.items())))
                if k2 in seen:
                    self.attach_stats["duplicate"] += 1
                    continue
                seen.add(k2)
                child = ("A" + kind, U3, sig3, None, mult, sgn * s, dict(pair=(a2, b2), parent=kind, connector=z))
                out.append(child)
                self.attach_stats["children"] += 1
                todo.append((child, set(x for e in exch2 for x in e), exch2, None))
        return out


def install():
    FG.FullGen = FullGen15


def run(case, steps, flags, samples=None, compare=False, seed=0):
    install()
    P = L.Poset.minuscule(*case)
    ctx = L.Ctx(P)
    rng = random.Random(seed)
    summ = Counter()
    for i in steps:
        J, p = P.adjacent_steps()[i]
        step, how = SC.choose_chains(ctx, J, p, random.Random(0))
        tag = "%s%d_w%d_s%d" % (case[0], case[1], case[2], i)
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "15_data", "first_%s.json" % tag)
        if compare and os.path.exists(path):
            R = json.load(open(path))
            ch = R["chains"]
            chains = dict(src=(list(ch["src"][0]), list(ch["src"][1])), tgt=(list(ch["tgt"][0]), list(ch["tgt"][1])))
            step = L.StepData(ctx, frozenset(R["J"]), R["p"], chains=chains)
        t0 = time.time()
        sg = SG.SigmaGen(step, flags=flags)
        srcs = list(step.S.vertices())
        if samples and samples < len(srcs):
            srcs = rng.sample(srcs, samples)
        n, fails = L.check_all(step, sg.G, srcs)
        res = dict(step=i, p=p, chains=how, checked=n, failures=len(fails), attach=dict(sg.gY.attach_stats),
                   seconds=round(time.time() - t0, 1))
        if compare and os.path.exists(path):
            LD = importlib.import_module("15_load")
            N = LD.build_map(ctx, step.S, step.T, R["N_terms"])
            Fm = importlib.import_module("15_lib")
            A = Fm.map_coords(sg.G, srcs)
            B = Fm.map_coords(lambda U: N.get(U, {}), srcs)
            res["vs_N"] = dict(gen=len(A), N=len(B), equal=sum(1 for k in A if B.get(k) == A[k]),
                               only_gen=len(set(A) - set(B)), only_N=len(set(B) - set(A)),
                               differ=sum(1 for k in set(A) & set(B) if A[k] != B[k]))
            diff = Counter()
            for k in set(A) | set(B):
                if A.get(k) != B.get(k):
                    U, U2, w, e = k
                    br = ctx.Braid._element_constructor_(step.T.state(U2), w)
                    sig = L.term_sigma(step.S, U, step.T, U2, br)
                    diff[(L.describe(step.S, U, step.T, U2, sig), str(A.get(k, 0)), str(B.get(k, 0)))] += 1
            res["differences"] = [(m, "gen=%s N=%s" % (a, b), c) for (m, a, b), c in diff.most_common(12)]
            if not res["vs_N"]["equal"]:
                CP = importlib.import_module("12_compare")
                r2, oA, oB = CP.compare(step, sg.G, lambda U: N.get(U, {}), tree=True)
                res["vs_N_shifted"] = {a: str(b) for a, b in r2.items()}
                if oA:
                    res["only_gen"] = dict(CP.term_names(step, oA, sg.G))
                if oB:
                    res["only_N"] = dict(CP.term_names(step, oB, lambda U: N.get(U, {})))
        if fails:
            U, bad = min(fails, key=lambda f: len(f[0]))
            res["smallest_failing_source"] = L.fmt_st(step.S, U)
        summ["pass" if not fails else "FAIL"] += 1
        log("%s step %d: %s %s" % (case, i, "pass" if not fails else "FAIL", res))
    log("SUMMARY %s flags %s: %s" % (case, flags, dict(summ)))
    return summ


if __name__ == "__main__":
    opts = sys.argv[1:]
    valued = {"--steps", "--flags", "--sample", "--seed"}
    args = [a for i, a in enumerate(opts) if not a.startswith("--") and not (i and opts[i - 1] in valued)]
    case = (args[0], int(args[1]), int(args[2]))
    P = L.Poset.minuscule(*case)
    steps = [int(x) for x in opts[opts.index("--steps") + 1].split(",")] if "--steps" in opts else list(range(len(P.adjacent_steps())))
    flags = opts[opts.index("--flags") + 1].split(",") if "--flags" in opts else []
    samples = int(opts[opts.index("--sample") + 1]) if "--sample" in opts else None
    run(case, steps, flags, samples, "--compare" in opts)
