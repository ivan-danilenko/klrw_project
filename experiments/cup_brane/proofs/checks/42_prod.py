"""
42 -- production driver for the local pipeline at D_6 omega_6 (42 §5).  Front 42 and its fixer ran only `plan` and
`status` on the production root; the stages themselves are started by the coordinator (42 §5.7, exact commands).

    python3 42_prod.py plan   [--root DIR] [--rel-chunk 50] [--cartan-chunk 50] [--idem-parts 10] [--types FILE]
                              [--rel-budget 38096,198502]
    python3 42_prod.py run STAGE --part i/n [--root DIR] [--seed S]          (STAGE = cartan | idem | rel)
    python3 42_prod.py status [--root DIR] [--show N]
    python3 42_prod.py status --files F1[,F2,...] [--show N]       (any 42_rel.py outputs, e.g. a test run)

plan   : writes ROOT/lists/ (cartan_XXXX.txt: first types a .. a+CARTAN-1; idem_<i>.txt: the 10 170 complement types
         with K = 0, round robin over the idem parts; rel_XXXX.txt: consecutive first types inside one cartan chunk, at
         most REL of them, with sum s1 <= B1 and sum s2 <= B2 (s1 = 2-paths of the first type, s2 = sum of k^2 over its
         blocks; the budget is that of the chunk whose memory was measured, 42 §5.7); manifest.rel_cartan[j] = the
         cartan chunk of rel chunk j) and ROOT/manifest.json (written last).  --types FILE (tests only): the first
         types are those of FILE, and the idem lists hold only the complement types with K = 0 within distance 2 of
         them (all that their blocks use).
run    : runs the chunks of STAGE whose index is i mod n, one after the other, each in a FRESH python3 subprocess (memory
         returns to the system between chunks).  A chunk is skipped iff its output is COMPLETE (readable, not partial,
         for the right list of types); an output that is absent, unreadable, truncated or partial is (re)computed.
         A chunk that fails is logged and the part continues with the next chunk; at the end the part exits with
         code 3 and lists the failed chunks -- rerun the same command to retry them (finished chunks are skipped).
         The rel stage REFUSES to start (exit code 2) unless every idempotent file is complete and every row in it is
         built and certified, and every cartan chunk used by this part is complete with all its checks true.
         --seed S is passed to 42_idem.py / 42_rel.py (default: their own defaults, 42 and 4242).
status : chunks complete per stage (and outputs present but incomplete), totals of the per-chunk statistics with
         CHECK marks, the idempotent rows (built, certified, (Y-i)), and for the rel stage the FLAGGED blocks (a "fail"
         field: no rows stored), first types skipped, blocks skipped at the 14 K > 0 types (expected 105 868 when all
         chunks are done), block counts against the exact totals of 42 §5.1, and a verdict line.
Outputs: ROOT/cartan/cartan_XXXX.json.gz, ROOT/idem/idem_D6_w6_prod<i>.json.gz, ROOT/rel/rel_XXXX.json.gz.
ROOT defaults to CB/proofs/prod_D6_w6 (durable, inside the project, untracked: about 1-2 GB of chunk files).

CHANGES AFTER R42 (2026-12-04, front-42 fixer; the plan of 01:13 and every earlier use ran the version of 8ab99be):
  repair 2 -- completeness tests instead of "the file exists"; atomic writes (42_lib.jdump; lists and manifest via
  42_lib.atomic_text); the rel stage requires complete idempotent files (not partial, one row per listed type, every
  row built and certified) and complete, checked cartan chunks.  Repair 3 -- durable default root; absolute paths.
  Repair 12 -- a failed chunk is logged and the part continues.  Repair 1 -- status counts and lists flagged blocks.
  Idempotent outputs moved from 42_data/ to ROOT/idem/ (so that test roots leave 42_data untouched).  Default chunking
  50 first types per cartan chunk, rel chunks of at most 50 first types within the budget (s1, s2) of the measured
  chunk (memory, 42 §5.7: 50 consecutive first types have up to 3.8 x the 2-paths of the measured chunk) and
  10 idem parts.  --seed pass-through.  --types (test plans).
"""
import os
import sys
import json
import time
import subprocess
import importlib
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("42_lib")
CASE = "D6_w6"
NTYPES = 32948
NWHOLE = 22764
CB = os.path.dirname(os.path.dirname(HERE))
DEFAULT_ROOT = os.path.join(CB, "proofs", "prod_D6_w6")
# exact block counts of the whole production (42 §5.1, recounted by R42_kpos.py): all blocks / skipped at K > 0 types
EXPECT_ALL = dict(W=4827578, D=22764, C=4725736)
EXPECT_SKIPPED = dict(W=40484, D=631, C=64753)
# [after R42] budget of a rel chunk: (s1, s2) of the chunk of the 50 first types 32300-32349, whose memory was measured
# (42 §5.7: 2.29 GB after its 50 first types, log 42_logs/fix_mem_chunk323_100compl.log); no rel chunk exceeds it
REL_BUDGET = (38096, 198502)


def opt(a, name, default):
    return a[a.index(name) + 1] if name in a else default


def read_list(path):
    return [int(x) for x in open(path).read().split()]


def sizes(out, T):
    """(s1, s2) of the first type T: s1 = sum_V k_TV = its 2-paths, s2 = sum_V k_TV^2 (k_TV = #middles of the block
    (T, V)); the memory of a 42_rel.py chunk grows with the sums of both over its first types (42 §5.7)"""
    k = Counter()
    for U in out[T]:
        for V in out[U]:
            k[V] += 1
    return sum(k.values()), sum(x * x for x in k.values())


def plan(root, relc, carc, nid, types_file=None, budget=REL_BUDGET):
    os.makedirs(os.path.join(root, "lists"), exist_ok=True)
    dec = L.jload(os.path.join(L.DATA, "decomp_D6_w6.json.gz"))["rows"]
    k0 = sorted(int(T) for T, r in dec.items() if int(r["K"]) == 0)
    kpos = sorted(int(T) for T, r in dec.items() if int(r["K"]) > 0)
    out = defaultdict(set)
    for T, U, c in L.jload(os.path.join(HERE, "29_data", "arrows_D6_w6.json.gz"))["arrows"]:
        out[T].add(U)
        out[U].add(T)
    if types_file:
        firsts = sorted(set(read_list(types_file)))
        near = set(firsts)
        for T in firsts:
            for U in out[T]:
                near.add(U)
                near |= out[U]
        idem_types = sorted(set(k0) & near)
    else:
        firsts = list(range(NTYPES))
        idem_types = k0
    man = dict(case=CASE, created=time.strftime("%Y-%m-%d %H:%M:%S"), rel_chunk=relc, cartan_chunk=carc,
               rel_budget=list(budget), idem_parts=nid, n_types=NTYPES, n_whole=NWHOLE, complement_K0=len(k0),
               complement_Kpos=kpos, n_first_types=len(firsts), types_file=types_file, idem_types=len(idem_types),
               production=types_file is None, cartan=[], rel=[], rel_cartan=[], rel_size=[], idem=[],
               plan_code_sha=L.sha(os.path.abspath(__file__)))
    sz = {T: sizes(out, T) for T in firsts}
    rel_lists = []
    for j, a0 in enumerate(range(0, len(firsts), carc)):
        nm = "lists/cartan_%04d.txt" % j
        ct = firsts[a0:a0 + carc]
        L.atomic_text(" ".join(str(T) for T in ct) + "\n", os.path.join(root, nm))
        man["cartan"].append(nm)
        # [after R42] the rel chunks of this cartan chunk: consecutive first types, at most relc of them, and the sums
        # of s1 and s2 at most the budget (a single type above the budget is a chunk of its own)
        cur, c1, c2 = [], 0, 0
        for T in ct + [None]:
            if cur and (T is None or len(cur) == relc or c1 + sz[T][0] > budget[0] or c2 + sz[T][1] > budget[1]):
                rel_lists.append((cur, j, c1, c2))
                cur, c1, c2 = [], 0, 0
            if T is not None:
                cur.append(T)
                c1 += sz[T][0]
                c2 += sz[T][1]
    for j, (tl, jc, c1, c2) in enumerate(rel_lists):
        nm = "lists/rel_%04d.txt" % j
        L.atomic_text(" ".join(str(T) for T in tl) + "\n", os.path.join(root, nm))
        man["rel"].append(nm)
        man["rel_cartan"].append(jc)
        man["rel_size"].append([len(tl), c1, c2])
    for i in range(nid):
        nm = "lists/idem_%d.txt" % i
        L.atomic_text(" ".join(str(T) for T in idem_types[i::nid]) + "\n", os.path.join(root, nm))
        man["idem"].append(nm)
    L.atomic_text(json.dumps(man, indent=1), os.path.join(root, "manifest.json"))
    big = max(man["rel_size"], key=lambda x: (x[2], x[1]))
    L.log("plan written to %s: %d first types; %d cartan chunks of %d, %d rel chunks of at most %d first types within "
          "the budget s1 <= %d, s2 <= %d (largest by s2: %s first types, s1 %d, s2 %d; first types per chunk: %s), "
          "%d idem parts (%d types with K = 0%s); %d types with K > 0 (their blocks are skipped): %s" % (
              root, len(firsts), len(man["cartan"]), carc, len(man["rel"]), relc, budget[0], budget[1], big[0], big[1],
              big[2], sorted(Counter(x[0] for x in man["rel_size"]).items()), nid, len(idem_types),
              "" if types_file is None else ", within distance 2 of the first types", len(kpos), kpos))
    over = [(j, x) for j, x in enumerate(man["rel_size"]) if x[1] > budget[0] or x[2] > budget[1]]
    if over:
        L.log("   rel chunks of one first type above the budget: %s" % over)


def lists(root, man, stage):
    return [os.path.join(root, p) for p in man[stage]]


def outputs(root, man, stage):
    if stage == "cartan":
        return [os.path.join(root, "cartan", "cartan_%04d.json.gz" % j) for j in range(len(man["cartan"]))]
    if stage == "rel":
        return [os.path.join(root, "rel", "rel_%04d.json.gz" % j) for j in range(len(man["rel"]))]
    return [os.path.join(root, "idem", "idem_%s_prod%d.json.gz" % (CASE, i)) for i in range(len(man["idem"]))]


def complete(root, man, stage, j, data=False):
    """(True, '', d) iff the output of chunk j of STAGE is complete; else (False, reason, None).  Complete = readable
    (gzip and JSON intact), not partial, and made for the chunk's list of types."""
    p = outputs(root, man, stage)[j]
    if not os.path.exists(p):
        return False, "absent", None
    try:
        d = L.jload(p)
    except Exception as ex:
        return False, "unreadable (%s)" % type(ex).__name__, None
    want = read_list(lists(root, man, stage)[j])
    if stage == "cartan":
        ok = isinstance(d, dict) and "c2" in d and "checks" in d and d.get("types") == want
        why = "" if ok else "incomplete (keys or list of types)"
    elif stage == "idem":
        rows = d.get("rows") if isinstance(d, dict) else None
        if rows is None:
            ok, why = False, "incomplete (no rows)"
        elif d.get("partial", True):
            ok, why = False, "partial (%d of %d rows)" % (len(rows), len(want))
        elif sorted(int(r["T"]) for r in rows) != sorted(want):
            ok, why = False, "rows (%d) differ from the list (%d types)" % (len(rows), len(want))
        else:
            ok, why = True, ""
    else:
        ok = isinstance(d, dict) and "res" in d and "meta" in d and d["meta"].get("types") == want
        why = "" if ok else "incomplete (keys or list of types)"
    return ok, why, (d if (ok and data) else None)


def cartan_of(man, j):
    """the cartan chunk that holds the first types of rel chunk j"""
    if "rel_cartan" in man:
        return man["rel_cartan"][j]
    return j * man["rel_chunk"] // man["cartan_chunk"]      # plans written before the budget (all chunks equal)


def command(root, man, stage, j, seed):
    py = [sys.executable, os.path.join(HERE, "42_%s.py" % stage)]
    sd = ["--seed", str(seed)] if seed is not None else []
    if stage == "cartan":
        return py + ["--list", lists(root, man, "cartan")[j], "--emax", "3", "--threads", "1", "--out",
                     outputs(root, man, "cartan")[j]]
    if stage == "idem":
        return py + [CASE, "--list", lists(root, man, "idem")[j], "--tag", "prod%d" % j, "--resume",
                     "--out", outputs(root, man, "idem")[j]] + sd
    jc = cartan_of(man, j)
    idem = ",".join(outputs(root, man, "idem"))
    return py + [CASE, "--list", lists(root, man, "rel")[j], "--c2", outputs(root, man, "cartan")[jc], "--idem", idem,
                 "--tag", "prod_%04d" % j, "--out", outputs(root, man, "rel")[j],
                 "--Q", "4", "--QD", "8"] + sd     # 8 value sets for D and T = V blocks (42 §4.3); retries: 42_rel
                                                   # defaults (2 attempts, 12 value sets)


def rel_preconditions(root, man, todo):
    """[after R42, repair 2] reasons why the rel stage must not start (empty list: it may)"""
    bad = []
    for i in range(len(man["idem"])):
        ok, why, d = complete(root, man, "idem", i, data=True)
        if not ok:
            bad.append("idempotent file %d (%s): %s" % (i, outputs(root, man, "idem")[i], why))
            continue
        nb = [int(r["T"]) for r in d["rows"] if not (r.get("gmod") and r.get("cert") is True)]
        if nb:
            bad.append("idempotent file %d: %d rows not built or not certified (types %s)" % (i, len(nb), nb[:10]))
    for jc in sorted(set(cartan_of(man, j) for j in todo)):
        ok, why, d = complete(root, man, "cartan", jc, data=True)
        if not ok:
            bad.append("cartan chunk %d: %s" % (jc, why))
            continue
        fk = [k for k in d["checks"] if k.endswith(": False")]
        if fk:
            bad.append("cartan chunk %d: failed checks %s" % (jc, fk))
    return bad


def run(root, man, stage, part, seed):
    i, n = (int(x) for x in part.split("/"))
    assert 0 <= i < n
    outs = outputs(root, man, stage)
    os.makedirs(os.path.dirname(outs[0]), exist_ok=True)
    todo = [j for j in range(len(outs)) if j % n == i]
    state = {j: complete(root, man, stage, j)[:2] for j in todo}
    L.log("stage %s part %s (root %s): %d chunks, %d complete, %d present but incomplete" % (
        stage, part, root, len(todo), sum(1 for j in todo if state[j][0]),
        sum(1 for j in todo if not state[j][0] and state[j][1] != "absent")))
    if stage == "rel":
        bad = rel_preconditions(root, man, [j for j in todo if not state[j][0]])
        if bad:
            for b in bad:
                L.log("   NOT READY: %s" % b)
            L.log("REFUSED: the rel stage needs complete idempotent files (every row built and certified) and "
                  "complete, checked cartan chunks -- run / rerun the cartan and idem stages first")
            raise SystemExit(2)
    failed = []
    for j in todo:
        ok, why = state[j]
        if ok:
            continue
        if why != "absent":
            L.log("chunk %d: output present but %s: it is (re)computed" % (j, why))
        cmd = command(root, man, stage, j, seed)
        t0 = time.time()
        L.log("chunk %d: %s" % (j, " ".join(cmd)))
        r = subprocess.run(cmd, cwd=HERE)
        ok2, why2, _ = complete(root, man, stage, j)
        L.log("chunk %d: exit %d after %.0f s; output %s" % (j, r.returncode, time.time() - t0,
                                                            "complete" if ok2 else why2))
        if r.returncode != 0 or not ok2:
            failed.append(j)
            L.log("chunk %d FAILED -- logged; the part continues (rerun the same command to retry it)" % j)
    if failed:
        L.log("stage %s part %s: %d chunk(s) FAILED: %s -- rerun the same command to retry them" % (
            stage, part, len(failed), failed))
        raise SystemExit(3)
    L.log("stage %s part %s: all %d chunks complete" % (stage, part, len(todo)))


BAD = ("False", "FAIL", "NOT ", "failure", "not reconstructed", "skipped (an idempotent")


class RelAcc:
    """accumulates 42_rel.py outputs (one at a time): statistics, flagged blocks, skipped first types, block counts"""

    def __init__(self):
        self.tot, self.nblk = Counter(), Counter()
        self.flagged, self.skipped_first = [], []
        self.healed = 0

    def add(self, p, d):
        for k, v in d["meta"].get("stat", {}).items():
            if isinstance(v, int):
                self.tot[k] += v
        for key, rec in d["res"].items():
            T, V = (int(x) for x in key.split(","))
            kind = "S" if (rec["k"] == "C" and T == V) else rec["k"]
            self.nblk[kind] += 1
            if rec.get("fail") or rec.get("r") is None:
                self.flagged.append((p, key, kind, rec.get("fail") or "no rows"))
            elif rec.get("attempt"):
                self.healed += 1
        self.skipped_first += [(p, T) for T in d["meta"].get("first_types_skipped", [])]

    def report(self, show):
        for k, v in sorted(self.tot.items()):
            if not v:
                continue
            flag = "  <-- CHECK" if any(b in k for b in BAD) else ""
            if "a guard or check failed at this attempt" in k or k.startswith("retry: "):
                flag = "  (first attempts: see 'healed' and the FLAGGED blocks below)"
            L.log("   %10d  %s%s" % (v, k, flag))
        n = self.nblk
        L.log("   blocks stored: W %d, D %d, C (T != V) %d, C (T = V) %d; healed by a retry %d" % (
            n["W"], n["D"], n["C"], n["S"], self.healed))
        L.log("   FLAGGED blocks (a failed guard or check; no rows stored): %d" % len(self.flagged))
        for p, key, kind, why in self.flagged[:show]:
            L.log("      %s  %s  %s  (%s)" % (os.path.basename(p), key, kind, why))
        L.log("   first types skipped (an idempotent not built): %d %s" % (
            len(self.skipped_first), [(os.path.basename(p), T) for p, T in self.skipped_first[:show]]))


def status(root, man, show):
    verdict = []
    L.log("root %s (plan of %s, %s)" % (root, man.get("created"), "PRODUCTION" if man.get("production", True)
                                         else "test plan, types from %s" % man.get("types_file")))
    for stage in ("cartan", "idem", "rel"):
        outs = outputs(root, man, stage)
        done, partial = [], []
        size = 0
        tot, rows, acc = Counter(), Counter(), RelAcc()
        for j, p in enumerate(outs):            # each output is read once
            ok, why, d = complete(root, man, stage, j, data=True)
            if not ok:
                if why != "absent":
                    partial.append((j, why))
                continue
            done.append(j)
            size += os.path.getsize(p)
            if stage == "rel":
                acc.add(p, d)
                continue
            for k, v in (d.get("checks") or d.get("stat") or {}).items():
                if isinstance(v, int):
                    tot[k] += v
            if stage == "idem":
                for r in d["rows"]:
                    rows["rows"] += 1
                    rows["built"] += bool(r.get("gmod"))
                    rows["certified"] += r.get("cert") is True
                    rows["(Y-i) True"] += r.get("Yi") is True
        L.log("stage %s: %d / %d chunks complete, %.1f MB; present but incomplete: %d %s" % (
            stage, len(done), len(outs), size / 1e6, len(partial), partial[:show]))
        if len(done) < len(outs):
            verdict.append("%s: %d of %d chunks not complete" % (stage, len(outs) - len(done), len(outs)))
        if not done:
            continue
        if stage == "rel":
            acc.report(show)
            if acc.flagged:
                verdict.append("rel: %d FLAGGED blocks" % len(acc.flagged))
            if acc.skipped_first:
                verdict.append("rel: %d first types skipped" % len(acc.skipped_first))
            sk = sum(v for k, v in acc.tot.items() if k.startswith("blocks skipped"))
            if man.get("production", True) and len(done) == len(outs):
                exp = sum(EXPECT_ALL.values()) - sum(EXPECT_SKIPPED.values())
                got = sum(acc.nblk.values())
                L.log("   ALL CHUNKS DONE: blocks %d (expected %d: W %d, D %d, C %d); skipped %d (expected %d)" % (
                    got, exp, EXPECT_ALL["W"] - EXPECT_SKIPPED["W"], EXPECT_ALL["D"] - EXPECT_SKIPPED["D"],
                    EXPECT_ALL["C"] - EXPECT_SKIPPED["C"], sk, sum(EXPECT_SKIPPED.values())))
                if got != exp or sk != sum(EXPECT_SKIPPED.values()):
                    verdict.append("rel: block counts differ from 42 §5.1")
            else:
                L.log("   blocks skipped at the K > 0 types so far: %d" % sk)
            continue
        for k, v in sorted(tot.items()):
            if not v:
                continue
            flag = "  <-- CHECK" if any(b in k for b in BAD) else ""
            if flag:
                verdict.append("%s: '%s' (%d)" % (stage, k, v))
            L.log("   %10d  %s%s" % (v, k, flag))
        if stage == "idem":
            L.log("   rows %d, built %d, certified %d, (Y-i) %d" % (rows["rows"], rows["built"], rows["certified"],
                                                                    rows["(Y-i) True"]))
            if rows["built"] != rows["rows"] or rows["certified"] != rows["rows"]:
                verdict.append("idem: %d rows not built or not certified" % (rows["rows"] - rows["certified"]))
    L.log("VERDICT: %s" % ("all stages complete, nothing flagged" if not verdict else "; ".join(verdict)))


def main():
    a = sys.argv[1:]
    root = os.path.abspath(opt(a, "--root", DEFAULT_ROOT))
    show = int(opt(a, "--show", 20))
    if a[0] == "plan":
        plan(root, int(opt(a, "--rel-chunk", 50)), int(opt(a, "--cartan-chunk", 50)), int(opt(a, "--idem-parts", 10)),
             opt(a, "--types", None) and os.path.abspath(opt(a, "--types", None)),
             tuple(int(x) for x in opt(a, "--rel-budget", "%d,%d" % REL_BUDGET).split(",")))
        return
    if a[0] == "status" and "--files" in a:
        acc = RelAcc()
        for p in opt(a, "--files", "").split(","):
            acc.add(p, L.jload(p))
        acc.report(show)
        L.log("VERDICT: %s" % ("nothing flagged" if not (acc.flagged or acc.skipped_first) else
                               "%d FLAGGED blocks, %d first types skipped" % (len(acc.flagged), len(acc.skipped_first))))
        return
    man = json.load(open(os.path.join(root, "manifest.json")))
    if a[0] == "run":
        seed = opt(a, "--seed", None)
        run(root, man, a[1], opt(a, "--part", "0/1"), int(seed) if seed is not None else None)
    elif a[0] == "status":
        status(root, man, show)
    else:
        raise SystemExit("unknown command %s" % a[0])


if __name__ == "__main__":
    main()
