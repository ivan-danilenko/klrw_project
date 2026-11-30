"""
F13 extension (13 §4.4 (2), type-(2) failures "a cycle through a block"): a conjectural extra rule for h_k, read off
from the term solved by 13 for E6w1_15__7-11-12-14-15, tested on further pieces.

Candidate rule (B): in Def. 2.5'' (ii)(c) of 13, transport ALSO the involution-shaped terms t = a beta_tau of
d_{k-1}(V_s -> K) that are configuration-shaped with a FIXED mover -- tau(s) = s, tau = sigma_F for a set F of
disjoint same-coloured exchange pairs -- but are not tree terms (F not admissible for the mover s), subject to the
same (a) s not in K (automatic: tau(s) = s) and (b) K not a cyclic component.  (The involution-shaped terms that
(ii)(c) excludes because they break five words, 13 §3.5 last row, are pure pair-4-cycles whose crossing strand is
NOT fixed, tau(s) != s; they stay excluded.)

    sage -python F13_blocked.py piece PIECEFILE [rule=B|none] [solved=e6]
    sage -python F13_blocked.py tops TYPE RANK RED WORD "I0;I1;..." [rule=B|none]
    sage -python F13_blocked.py cube TYPE RANK RED WORD [rule=B|none] [ref08=FILE]

solved=e6 (piece mode): compare the terms that rule (B) adds at the last step with 13's l1-minimal solved correction
for E6w1_15__7-11-12-14-15 (13_logs/solve_E6w1_15__7-11-12-14-15_near1.log, lines 13-18; R13_piece.E6_EXTRA).
"""
import sys, os, importlib, json, time, itertools
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
F = importlib.import_module("F13_rec")
L6 = importlib.import_module("06_lib")
from formula import perm_sign       # noqa: E402

RULE = {"rule": "B"}

E6_SOLVED = [  # (source, sign): sigma (2 7)(3 11)(4 12)(6 14)(10 15), coefficient sign*(x_5_2 - x_5_3)*mono
    ((1, 7, 11, 12, 14, 15), -1), ((5, 7, 11, 12, 14, 15), +1), ((7, 8, 11, 12, 14, 15), +1),
    ((7, 9, 11, 12, 14, 15), +1), ((7, 11, 12, 13, 14, 15), -1), ((7, 11, 12, 14, 15), -1)]


class BRec(F.Rec):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.B_log = []            # (k, I, s, tau, K, kind, coeff)
        self.B_rows = defaultdict(lambda: defaultdict(lambda: self.zero))   # (k, I) -> J -> element added by (B)

    def classify(self, k, V, s, tau):
        """kind of the configuration-shaped term (mover s fixed, pairs F = transpositions of tau)"""
        Fp = [(x, tau[x - 1]) for x in range(1, self.m + 1) if tau[x - 1] > x]
        cs = self.col(s)
        kinds = []
        for a, b in Fp:
            if a < s < b and self.col(a) == cs:
                kinds.append("mover blocked by %s" % ((a, b),))
        for p, q in itertools.combinations(Fp, 2):
            if interl(p, q) and self.col(p[0]) == self.col(q[0]):
                kinds.append("block %s-%s" % (p, q))
        if not kinds:
            nl = sum(1 for p in Fp if p[0] < s < p[1] and self.adj(self.col(p[0]), cs))
            nl += sum(1 for p, q in itertools.combinations(Fp, 2) if interl(p, q) and self.adj(self.col(p[0]), self.col(q[0])))
            kinds.append("unblocked, links %d, pairs %d" % (nl, len(Fp)))
        return "; ".join(kinds), tuple(Fp)

    def handover_part(self, k, I, check_rows=None):
        row = super().handover_part(k, I, check_rows)
        if RULE["rule"] != "B":
            return row
        I = frozenset(I)
        for s in self.same(k):
            if s in I:
                continue
            V = frozenset((I - {k}) | {s})
            Vp = frozenset(x for x in V if x < k)
            cycK, cycK2 = self.cyc_targets(k, I, s)
            trees = set(self.prefix_stack(k).admissible(Vp, s))
            for K, el in self.D(k - 1, V).items():
                if s in K or K in cycK:
                    continue
                for tau, w, coeff in L6.terms_of(self.S, V, K, el):
                    if [x for x in V if tau[x - 1] not in K] != [s] or tau[s - 1] != s:
                        continue
                    if not all(tau[tau[x - 1] - 1] == x for x in range(1, self.m + 1)):
                        continue
                    Fp = tuple(sorted((x, tau[x - 1]) for x in range(1, self.m + 1) if tau[x - 1] > x))
                    if Fp in trees:
                        continue
                    kind, _ = self.classify(k, V, s, tau)
                    I2, J, e2 = self.T(k, V, K, tau, coeff, s)
                    row[J] += e2
                    self.B_rows[(k, I)][J] += e2
                    self.stats["(B) configuration-shaped non-tree terms transported"] += 1
                    self.stats["(B) kind: %s" % kind.split(" (")[0].split(" %")[0][:40]] += 1
                    self.B_log.append((k, tuple(sorted(I)), s, cycles(tau), tuple(sorted(K)), kind, str(self.S.D(coeff).factor())))
        return row


def interl(p, q):
    (a, b), (a2, b2) = sorted((p, q))
    return a < a2 < b < b2


def cycles(tau):
    seen, out = set(), []
    for x in range(1, len(tau) + 1):
        if x in seen or tau[x - 1] == x:
            continue
        c, y = [], x
        while y not in seen:
            seen.add(y); c.append(y); y = tau[y - 1]
        out.append("(" + " ".join(map(str, c)) + ")")
    return "".join(out)


def print_B(R, n=40):
    print("   (B) terms transported: %d" % len(R.B_log), flush=True)
    for b in R.B_log[:n]:
        print("     step %d I=%s s=%d tau=%s K=%s [%s] coeff %s" % b, flush=True)


def main(argv):
    opts = dict(a.split("=", 1) for a in argv if "=" in a)
    pos = [a for a in argv if "=" not in a]
    for kk, vv in opts.items():
        if kk in F.OPT:
            F.OPT[kk] = vv if kk in F.STR_OPTS else int(vv)
    RULE["rule"] = opts.get("rule", "B")
    t0 = time.time()
    if pos[0] == "piece":
        path = pos[1]
        data = json.load(open(path))
        ct, red, word = list(data["cartan_type"]), data["red"], tuple(data["word"])
        F.OPT["shortcut"] = int(opts.get("shortcut", 1))
        F.OPT["checkT"] = int(opts.get("checkT", 0))
        R = BRec(ct, red, word, shortcut=bool(F.OPT["shortcut"]))
        m = R.m
        verts = [frozenset(v) for v in data["vertices"]]
        srcs = [I for I in verts if m in I]
        print("== F13_blocked piece %s (%d vertices, %d sources) rule %s OPT %s" % (os.path.basename(path), len(verts),
              len(srcs), RULE["rule"], F.OPT), flush=True)
        for I in sorted(srcs, key=lambda I: (-len(I), sorted(I))):
            R.D(m, I)
        bad = F.check_d2(R, verts)
        print("   d^2 != 0 at %d of %d piece vertices  [%.0fs]" % (len(bad), len(verts), time.time() - t0), flush=True)
        nd = F.report_common(R, t0)
        print_B(R)
        data, ref, kernel = F.load_json(R, path)
        neq, ndf, ok = F.compare(R, ref, kernel, srcs, skip=lambda I, K: m in K)
        print("   vs stored N_T^mon, components out of the sources moving slot %d: %d equal, %d differ" % (m, neq, ndf), flush=True)
        if opts.get("solved") == "e6":
            from fast import braid_for
            sigma = list(range(1, m + 1))
            for a, b in ((2, 7), (3, 11), (4, 12), (6, 14), (10, 15)):
                sigma[a - 1], sigma[b - 1] = b, a
            mono = R.S.D("t_4_3") * R.S.D("t_4_2") * R.S.D("t_3_4") * R.S.D("t_2_4") * R.S.D("r_5") * R.S.D("r_3") \
                * R.S.D("r_2") * R.S.D("t_4_5") ** 2 * R.S.D("r_4") ** 4
            for src, sg in E6_SOLVED:
                I = frozenset(src)
                J = frozenset(sigma[x - 1] for x in I)
                _, _, braid = braid_for(R.S.cube, I, J, tuple(sigma))
                solved = R.S.KLRW.term(braid, sg * (R.S.D("x_5_2") - R.S.D("x_5_3")) * mono)
                added = R.B_rows.get((m, I), {}).get(J, R.zero)
                print("   solved term at %s -> %s: rule (B) adds %s" % (sorted(I), sorted(J),
                      "EXACTLY the solved term" if (added - solved).is_zero() else
                      ("minus the solved term" if (added + solved).is_zero() else
                       ("nothing" if added.is_zero() else "something else: %s" % added))), flush=True)
            other = [(k, sorted(I), sorted(J)) for (k, I), row in R.B_rows.items() for J, v in row.items()
                     if not v.is_zero() and not (k == m and tuple(sorted(I)) in [s for s, _ in E6_SOLVED])]
            print("   (B) components other than the six solved ones: %d %s" % (len(other), other[:10]), flush=True)
        verdict = "PASS" if not nd and not bad else "FAIL"
        print("RESULT %s %s rule %s: nondiv %s, d2-bad %d, stored: %s  [%.0fs]" % (verdict, os.path.basename(path), RULE["rule"],
              {k: len(v) for k, v in nd.items()} or 0, len(bad), "equal" if not ndf else "%d differ" % ndf,
              time.time() - t0), flush=True)
        return R
    if pos[0] == "tops":
        ct = [pos[1], int(pos[2])]; red = int(pos[3]); word = tuple(int(ch) for ch in pos[4])
        tops = [frozenset(int(x) for x in t.split(",")) for t in pos[5].split(";")]
        F.OPT["shortcut"] = int(opts.get("shortcut", 1))
        F.OPT["checkT"] = int(opts.get("checkT", 0))
        R = BRec(ct, red, word, shortcut=bool(F.OPT["shortcut"]))
        m = R.m
        print("== F13_blocked tops %s%d red %d %s %s rule %s" % (ct[0], ct[1], red, pos[4], [sorted(t) for t in tops],
              RULE["rule"]), flush=True)
        for I in tops:
            row = R.D(m, I)
            print("   source %s: %d components; non-divisible so far %s  [%.0fs]" % (sorted(I), len(row),
                  {k: len(v) for k, v in R.nondiv.items() if v}, time.time() - t0), flush=True)
        nd = F.report_common(R, t0)
        print_B(R)
        print("RESULT tops rule %s: nondiv %s  [%.0fs]" % (RULE["rule"], {k: len(v) for k, v in nd.items()} or 0,
              time.time() - t0), flush=True)
        return R
    if pos[0] == "cube":
        ct = [pos[1], int(pos[2])]; red = int(pos[3]); word = tuple(int(ch) for ch in pos[4])
        F.OPT["checkT"] = int(opts.get("checkT", 0))
        R = BRec(ct, red, word, shortcut=False)
        m = R.m
        for k in range(1, m + 1):
            for I in L6.subsets(m):
                if k in I:
                    R.D(k, I)
        verts = list(L6.subsets(m))
        bad = F.check_d2(R, verts)
        nd = F.report_common(R, t0)
        print_B(R)
        res = ""
        if "ref08" in opts:
            data, ref, kernel = F.load_json(R, opts["ref08"])
            neq, ndf, ok = F.compare(R, ref, kernel, verts)
            res = "ref08 %s" % ("equal" if not ndf else ("mod kernel" if ok else "DIFFERENT"))
        verdict = "PASS" if not nd and not bad else "FAIL"
        print("RESULT %s %s%d red %d %s rule %s: nondiv %s, d2-bad %d, %s  [%.0fs]" % (verdict, ct[0], ct[1], red, pos[4],
              RULE["rule"], {k: len(v) for k, v in nd.items()} or 0, len(bad), res, time.time() - t0), flush=True)
        return R


if __name__ == "__main__":
    main(sys.argv[1:])
