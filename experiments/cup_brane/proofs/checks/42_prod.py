"""
42 -- production driver for the local pipeline at D_6 omega_6 (42 §5).  Front 42 ran only `plan` and `status`; the stages
themselves are NOT started by front 42.

    python3 42_prod.py plan   [--root DIR] [--rel-chunk 100] [--cartan-chunk 100] [--idem-parts 3]
    python3 42_prod.py run STAGE --part i/n [--root DIR] [--mem-gb G]
    python3 42_prod.py status [--root DIR]

plan   : writes the chunk lists under ROOT/lists/:  cartan_XXXX.txt (first types a .. a+99, all 32 948 types; a chunk
         of 100 complement types has about 3200 states in its combinations: 7 min, 1.6 GB -- 42 §5.2),
         idem_<i>.txt (the 10 170 complement types with K = 0, round robin over the parts), rel_XXXX.txt (first types
         a .. a+99; rel chunk j lies in cartan chunk j*REL // CARTAN), and ROOT/manifest.json.
run    : runs the chunks of STAGE whose index is i mod n, one after the other, each in a FRESH python3 subprocess (memory
         returns to the system between chunks); a chunk whose output exists is skipped (checkpoint = one finished chunk;
         an interrupted chunk is redone).  Start each part under the watchdog from CB, e.g.
           caffeinate -i python3 proofs/checks/22_watch.py --mem-gb 3 --timeout 86400 \
             --log proofs/checks/42_logs/prod_rel_0of3.log -- python3 proofs/checks/42_prod.py run rel --part 0/3
         Stage order: cartan -> idem -> rel (rel needs both).  idem uses 42_idem.py's own checkpoints (--resume).
status : chunks done per stage, totals of the per-chunk statistics, any failing rule (a statistic whose text says
         False / FAILS / NOT / failure), blocks skipped, sizes.
Outputs: ROOT/cartan/cartan_XXXX.json.gz, 42_data/idem_D6_w6_prod<i>.json.gz (small), ROOT/rel/rel_XXXX.json.gz.
ROOT defaults to the scratch folder (42_parts/prod_D6_w6): the relation output is a few GB (42 §5.2) -- over the 50 MB
rule for the repository.
"""
import os
import sys
import json
import time
import subprocess
import importlib
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("42_lib")
CASE = "D6_w6"
NTYPES = 32948
NWHOLE = 22764


def opt(a, name, default):
    return a[a.index(name) + 1] if name in a else default


def plan(root, relc, carc, nid):
    os.makedirs(os.path.join(root, "lists"), exist_ok=True)
    dec = L.jload(os.path.join(L.DATA, "decomp_D6_w6.json.gz"))["rows"]
    k0 = sorted(int(T) for T, r in dec.items() if int(r["K"]) == 0)
    kpos = sorted(int(T) for T, r in dec.items() if int(r["K"]) > 0)
    assert carc % relc == 0
    man = dict(case=CASE, created=time.strftime("%Y-%m-%d %H:%M:%S"), rel_chunk=relc, cartan_chunk=carc,
               idem_parts=nid, n_types=NTYPES, n_whole=NWHOLE, complement_K0=len(k0), complement_Kpos=kpos,
               cartan=[], rel=[], idem=[])
    for j, a0 in enumerate(range(0, NTYPES, carc)):
        p = os.path.join(root, "lists", "cartan_%04d.txt" % j)
        open(p, "w").write(" ".join(str(T) for T in range(a0, min(NTYPES, a0 + carc))) + "\n")
        man["cartan"].append(p)
    for j, a0 in enumerate(range(0, NTYPES, relc)):
        p = os.path.join(root, "lists", "rel_%04d.txt" % j)
        open(p, "w").write(" ".join(str(T) for T in range(a0, min(NTYPES, a0 + relc))) + "\n")
        man["rel"].append(p)
    for i in range(nid):
        p = os.path.join(root, "lists", "idem_%d.txt" % i)
        open(p, "w").write(" ".join(str(T) for T in k0[i::nid]) + "\n")
        man["idem"].append(p)
    json.dump(man, open(os.path.join(root, "manifest.json"), "w"), indent=1)
    L.log("plan written to %s: %d cartan chunks, %d rel chunks, %d idem parts (%d types with K = 0; %d with K > 0 "
          "skipped: %s)" % (root, len(man["cartan"]), len(man["rel"]), nid, len(k0), len(kpos), kpos))


def outputs(root, man, stage):
    if stage == "cartan":
        return [os.path.join(root, "cartan", "cartan_%04d.json.gz" % j) for j in range(len(man["cartan"]))]
    if stage == "rel":
        return [os.path.join(root, "rel", "rel_%04d.json.gz" % j) for j in range(len(man["rel"]))]
    return [os.path.join(L.DATA, "idem_%s_prod%d.json.gz" % (CASE, i)) for i in range(len(man["idem"]))]


def command(root, man, stage, j):
    py = [sys.executable, os.path.join(HERE, "42_%s.py" % ("cartan" if stage == "cartan" else stage))]
    if stage == "cartan":
        return py + ["--list", man["cartan"][j], "--emax", "3", "--threads", "1", "--out",
                     outputs(root, man, "cartan")[j]]
    if stage == "idem":
        return py + [CASE, "--list", man["idem"][j], "--tag", "prod%d" % j, "--resume"]
    jc = j * man["rel_chunk"] // man["cartan_chunk"]
    idem = ",".join(outputs(root, man, "idem"))
    return py + [CASE, "--list", man["rel"][j], "--c2", outputs(root, man, "cartan")[jc], "--idem", idem,
                 "--tag", "prod_%04d" % j, "--out", outputs(root, man, "rel")[j],
                 "--Q", "4", "--QD", "8"]          # 8 value sets for D and T = V blocks (42 §4.3)


def run(root, man, stage, part):
    i, n = (int(x) for x in part.split("/"))
    outs = outputs(root, man, stage)
    os.makedirs(os.path.dirname(outs[0]), exist_ok=True)
    todo = [j for j in range(len(outs)) if j % n == i]
    L.log("stage %s part %s: %d chunks (%d already done)" % (stage, part, len(todo),
                                                          sum(os.path.exists(outs[j]) for j in todo)))
    for j in todo:
        if stage != "idem" and os.path.exists(outs[j]):
            continue
        if stage == "idem" and os.path.exists(outs[j]) and not L.jload(outs[j]).get("partial"):
            continue
        if stage == "rel":
            jc = j * man["rel_chunk"] // man["cartan_chunk"]
            need = [outputs(root, man, "cartan")[jc]] + outputs(root, man, "idem")
            miss = [p for p in need if not os.path.exists(p)]
            assert not miss, ("rel chunk %d needs %s" % (j, miss))
        cmd = command(root, man, stage, j)
        t0 = time.time()
        L.log("chunk %d: %s" % (j, " ".join(cmd)))
        r = subprocess.run(cmd, cwd=HERE)
        L.log("chunk %d: exit %d after %.0f s" % (j, r.returncode, time.time() - t0))
        if r.returncode != 0:
            raise SystemExit("chunk %d failed (exit %d); rerun the part to retry" % (j, r.returncode))


BAD = ("False", "FAIL", "NOT ", "failure", "not reconstructed", "skipped (an idempotent")


def status(root, man):
    for stage in ("cartan", "idem", "rel"):
        outs = outputs(root, man, stage)
        done = [p for p in outs if os.path.exists(p)]
        tot = Counter()
        size = 0
        for p in done:
            size += os.path.getsize(p)
            d = L.jload(p)
            st = d.get("checks") or (d.get("meta") or {}).get("stat") or d.get("stat") or {}
            for k, v in st.items():
                if isinstance(v, int):
                    tot[k] += v
        L.log("stage %s: %d / %d chunks done, %.1f MB" % (stage, len(done), len(outs), size / 1e6))
        for k, v in sorted(tot.items()):
            flag = "  <-- CHECK" if any(b in k for b in BAD) else ""
            L.log("   %10d  %s%s" % (v, k, flag))


def main():
    a = sys.argv[1:]
    root = opt(a, "--root", os.path.join(L.PARTS, "prod_D6_w6"))
    if a[0] == "plan":
        plan(root, int(opt(a, "--rel-chunk", 100)), int(opt(a, "--cartan-chunk", 100)), int(opt(a, "--idem-parts", 3)))
        return
    man = json.load(open(os.path.join(root, "manifest.json")))
    if a[0] == "run":
        run(root, man, a[1], opt(a, "--part", "0/1"))
    elif a[0] == "status":
        status(root, man)


if __name__ == "__main__":
    main()
