"""
R14 (referee of 14/15) -- an independent implementation of RULE A (attached swaps) of 15_gluing_data.md
section 4.1, written from the TEXT of that section (not from 15_gen.py), on top of 12's generator
(12_full.FullGen with 12's dot completion DX switched off, X side = sigma-image of the mirrored step via
12_sigma.SigmaGen).  Optional rule M3 (15 section 4.2), also from the text.

    sage -python R14_ruleA.py scan  A 7 2                      # per step: chains, interlacings, #children, M3 firing
    sage -python R14_ruleA.py test  A 7 2 --steps 3 [--sample 150] [--flags m3,noA,flipA,anylinkerM3] [--seed 0]
    sage -python R14_ruleA.py cmp   A 6 2 --steps 2 [--sample 64]   # term-by-term vs 15_gen.py (same chains)

Text of Rule A (15 section 4.1) as implemented, with the readings I had to choose marked [G1]..[G7]:
  T = a Y-side term of the generator (its record in FullGen.raw_terms, sources with p not in A);
  E(T) = members of the 2-cycles of sigma_T;
  for every pair pi2 = (a2, b2) of the right stack of S_J (12's pairs: consecutive same colour, comparable,
  two linkers [G1]) with a2 down, b2 up at the SOURCE [G2], a2, b2 not in E(T) + {p}, neither moved by T
  (state at the source != state at the target of T) [G3], such that exactly one z in E(T) is a linker of pi2,
  and, if T is dotted, z carries a dot of T (z among the elements in the dot polynomial of the record) [G6]:
  add T o swap(pi2): same source, target U2 - b2 + a2, bijection sigma_T o (a2 b2), no dots, monomial from the
  degree (12's ParamSolver + 12's global normalisation), kappa = kappa(T) * (-1)^[z outer member of ITS pair]
  where "its pair" = the 2-cycle of sigma_T containing z, outer = larger depth in the right stack of S_J [G5];
  children are parents (recursively, E grows by {a2, b2});
  "each set of attached pairs once" = one child per (root parent record, set of attached pairs) [G7].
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


class RuleAGen(ORIG):
    def __init__(self, step, flags=None):
        flags = set(flags or []) | {"no_dotcorr"}
        ORIG.__init__(self, step, flags)
        self.stats = Counter()
        self.monocheck = Counter()

    def raw_terms(self, U):
        base = ORIG.raw_terms(self, U)
        st = self.S.st(U)
        if st[self.p] == "A":
            return base
        if "m3" in self.flags:
            base = self.rule_m3(U, base)
        if "noA" in self.flags:
            return base
        return base + self.rule_a(U, base)

    # ---------------------------------------------------------------- rule A, from the text of 15 section 4.1
    def rule_a(self, U, base):
        P, p = self.P, self.p
        src = self.S.st(U)
        down = lambda q: src[q] in ("A", "BR")
        dep = {q: i + 1 for i, q in enumerate(self.T.right)}
        pairs = [pi for pi in self.pairs["R"] if pi["nz"] == 2]
        out = []
        seen = set()
        todo = []
        for idx, rec in enumerate(base):
            sig = rec[2] or {}
            cyc2 = [(x, y) for x, y in sig.items() if x != y and sig.get(y) == x and dep.get(x, 0) < dep.get(y, 0)]
            if not cyc2:
                continue
            dotted = set(rec[3][1:]) if rec[3] is not None else None
            todo.append((rec, idx, frozenset(), dotted))
        while todo:
            rec, root, attached, dotted = todo.pop()
            U2, sig = rec[1], dict(rec[2] or {})
            E = set(x for x, y in sig.items() if x != y and sig.get(y) == x)
            moved = set(q for q in P.elems if (q in U) != (q in U2))
            for pi2 in pairs:
                a2, b2 = pi2["a"], pi2["b"]
                if {a2, b2} & (E | {p}) or {a2, b2} & moved:
                    continue
                if not down(a2) or down(b2):
                    continue
                conn = [z for z in E if z in (pi2["zin"], pi2["zout"])]
                if len(conn) != 1:
                    if len(conn) > 1:
                        self.stats["two_connectors_skipped"] += 1
                    continue
                z = conn[0]
                if dotted is not None and z not in dotted:
                    self.stats["dotted_parent_connector_without_dot"] += 1
                    continue
                outer = dep[z] > dep[sig[z]]
                memb = [pi for pi in self.pairs["R"] if z in (pi["a"], pi["b"])]
                if len(memb) > 1:
                    self.stats["connector_member_of_two_pairs"] += 1
                    glob = {}
                    for pi in self.pairs["R"]:
                        if pi["nz"] == 2:
                            glob[pi["a"]], glob[pi["b"]] = False, True
                    if glob.get(z) != outer:
                        self.stats["outer_reading_differs_from_global_dict"] += 1
                s = -1 if outer else 1
                if "flipA" in self.flags and outer:
                    s = -s
                key = (root, attached | {(a2, b2)})
                if "nodedup" in self.flags:          # negative control: no "each set once"
                    key = (root, attached | {(a2, b2)}, len(seen))
                if key in seen:
                    self.stats["same_set_again"] += 1
                    continue
                seen.add(key)
                U3 = (U2 - {b2}) | {a2}
                sig3 = dict(sig)
                sig3[a2], sig3[b2] = b2, a2
                child = ("A" + rec[0], U3, sig3, None, rec[4], rec[5] * s,
                         dict(pair=(a2, b2), parent=rec[0], connector=z, outer=outer, depth=len(key[1]), prec=rec))
                out.append(child)
                self.stats["children"] += 1
                self.stats["children_outer_connector"] += int(outer)
                self.stats["children_level%d" % len(key[1])] += 1
                todo.append((child, root, key[1], None))
        # duplicates of (target, bijection) among the children (relevant for the dedup reading [G7])
        cnt = Counter((c[1], tuple(sorted(c[2].items()))) for c in out)
        self.stats["children_same_target_and_bijection"] += sum(v - 1 for v in cnt.values() if v > 1)
        return out

    # ---------------------------------------------------------------- rule M3, from the text of 15 section 4.2
    def rule_m3(self, U, recs):
        P, p = self.P, self.p
        tst = dict(self.S.st(U))
        tst[p] = "BR"
        spect = [pi for pi in self.pairs["R"] if pi["nz"] == 2 and pi["b"] != p]

        def dec_of(q):
            d = 0
            for pi in spect:
                if pi["a"] != q or not P.comparable(p, pi["b"]):
                    continue
                for pj in spect:
                    if pj is pi or pj["zin"] != q or not P.comparable(p, pj["b"]):
                        continue
                    ok = pj["b"] == pi["zout"] if "typeIonlyM3" in self.flags else pj["b"] in (pi["zin"], pi["zout"])
                    if ok:
                        d += 1
                        break
            return d
        out, have = [], set()
        for rec in recs:
            if rec[0] == "iii":
                q = rec[6]["q"]
                have.add(q)
                dq = dec_of(q) if self.depth[q][0] == "R" else 0
                if dq:
                    self.stats["m3_fired"] += 1
                    m = rec[4] - dq
                    if m == 0:
                        continue
                    rec = (rec[0], rec[1], rec[2], rec[3], m) + tuple(rec[5:])
            out.append(rec)
        for q in P.elems:
            if q == p or q in have or self.up(tst, q) or not P.comparable(p, q) or self.depth[q][0] != "R":
                continue
            dq = dec_of(q)
            if dq:
                self.stats["m3_fired_new"] += 1
                out.append(("iii", (U - {p}) | {q}, None, None, -dq, self.sign_iii(q), dict(q=q)))
        return out


def make_step(case, i, chains_json=None):
    P = L.Poset.minuscule(*case)
    ctx = L.Ctx(P)
    J, p = P.adjacent_steps()[i]
    if chains_json:
        ch = chains_json
        chains = dict(src=(list(ch["src"][0]), list(ch["src"][1])), tgt=(list(ch["tgt"][0]), list(ch["tgt"][1])))
        return L.StepData(ctx, frozenset(J), p, chains=chains), "given"
    return SC.choose_chains(ctx, J, p, random.Random(0))


def scan(case):
    P = L.Poset.minuscule(*case)
    ctx = L.Ctx(P)
    for i, (J, p) in enumerate(P.adjacent_steps()):
        step, how = SC.choose_chains(ctx, J, p, random.Random(0))
        cfg = SC.config(step)
        g = RuleAGen(step, {"m3"})
        st = Counter()
        for U in step.S.vertices():
            if p in U:
                g.raw_terms(U)
        # the mirrored step (X side)
        gm = RuleAGen(SG.mirror_step(step, SG.mirror_ctx(ctx)), {"m3"})
        for U in gm.S.vertices():
            if gm.p in U:
                gm.raw_terms(U)
        log("step %d p=%s how=%s cfg=%s | Y: %s | X(mirror): %s" % (i, p, how, cfg, dict(g.stats), dict(gm.stats)))


def install(flags):
    FG.FullGen = lambda step, fl=None: RuleAGen(step, set(fl or []) | set(flags))


def test(case, steps, flags, sample, seed):
    install(flags)
    P = L.Poset.minuscule(*case)
    for i in steps:
        t0 = time.time()
        step, how = make_step(case, i)
        sg = SG.SigmaGen(step)
        srcs = list(step.S.vertices())
        rng = random.Random(seed)
        if sample and sample < len(srcs):
            srcs = rng.sample(srcs, sample)
        # make sure the generator is evaluated with the full term set at every checked source
        n, fails = L.check_all(step, sg.G, srcs)
        neg = getattr(sg.gY, "neg_terms", 0), getattr(sg.gX, "neg_terms", 0)
        res = dict(step=i, p=step.p, chains=how, cfg=SC.config(step), checked=n, failures=len(fails),
                   Ystats=dict(sg.gY.stats), Xstats=dict(sg.gX.stats), neg_dropped=neg,
                   bad_degree=(len(sg.gY.bad_degree), len(sg.gX.bad_degree)), seconds=round(time.time() - t0, 1))
        if fails:
            U, bad = min(fails, key=lambda f: len(f[0]))
            res["smallest_failing_source"] = L.fmt_st(step.S, U)
        log("%s step %d flags %s: %s %s" % (case, i, sorted(flags), "PASS" if not fails else "FAIL", res))


def compare(case, steps, sample, seed, flags):
    """my rule A vs 15_gen's (FullGen15), same chains, same sources: term-by-term"""
    F15 = importlib.import_module("15_gen")
    Fm = importlib.import_module("15_lib")
    for i in steps:
        step, how = make_step(case, i)
        srcs = list(step.S.vertices())
        if sample and sample < len(srcs):
            srcs = random.Random(seed).sample(srcs, sample)
        install(flags)
        mine = SG.SigmaGen(step)
        A = Fm.map_coords(mine.G, srcs)
        fl15 = ["mu3"] if "m3" in flags else []
        FG.FullGen = F15.FullGen15
        theirs = SG.SigmaGen(step, flags=fl15)
        B = Fm.map_coords(theirs.G, srcs)
        diff = Counter()
        for k in set(A) | set(B):
            if A.get(k) != B.get(k):
                U, U2, w, e = k
                br = step.ctx.Braid._element_constructor_(step.T.state(U2), w)
                sig = L.term_sigma(step.S, U, step.T, U2, br)
                diff[(L.describe(step.S, U, step.T, U2, sig), str(A.get(k, 0)), str(B.get(k, 0)))] += 1
        log("%s step %d (%s): mine %d coords, 15_gen %d, equal %d, differing %d | my stats Y %s X %s | 15_gen Y %s X %s" % (
            case, i, how, len(A), len(B), sum(1 for k in A if B.get(k) == A[k]), sum(diff.values()),
            dict(mine.gY.stats), dict(mine.gX.stats), dict(theirs.gY.attach_stats), dict(theirs.gX.attach_stats)))
        for (m, a, b), c in diff.most_common(15):
            log("     %4d  %s   mine=%s 15_gen=%s" % (c, m, a, b))


if __name__ == "__main__":
    opts = sys.argv[1:]
    valued = {"--steps", "--flags", "--sample", "--seed"}
    args = [a for i, a in enumerate(opts) if not a.startswith("--") and not (i and opts[i - 1] in valued)]
    mode = args[0]
    case = (args[1], int(args[2]), int(args[3]))
    P = L.Poset.minuscule(*case)
    steps = [int(x) for x in opts[opts.index("--steps") + 1].split(",")] if "--steps" in opts else list(range(len(P.adjacent_steps())))
    flags = set(opts[opts.index("--flags") + 1].split(",")) if "--flags" in opts else set()
    sample = int(opts[opts.index("--sample") + 1]) if "--sample" in opts else None
    seed = int(opts[opts.index("--seed") + 1]) if "--seed" in opts else 0
    if mode == "scan":
        scan(case)
    elif mode == "test":
        test(case, steps, flags, sample, seed)
    elif mode == "cmp":
        compare(case, steps, sample, seed, flags)
