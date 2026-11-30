"""
F22 (fixer of R22) -- tests of the code paths added after R22 to 22_brane.py, on sl_4 omega_2 (stored chains, 96
sources, seconds).  Outputs only under F22_data/ (the pipeline's HERE is redirected as in F22_rerun.py).

  (a) checkpoint header (G3): a run with --checkpoint writes components; the same run again reads every component
      and gives the same polynomial brane; a run with --piece 3 on the same directory is REFUSED; a checkpoint whose
      header carries another code version is REFUSED, and accepted with --ckpt-any-code; an old-format header
      (22-ckpt-v1) is refused, and accepted with --ckpt-any-code.
  (b) verify_passed fingerprint (G4): parallel D^2 check with block records; a second check skips every block; the
      fingerprint changes when one gluing coefficient is changed (and then the check FAILS) and when the code
      version changes.
  (c) run_info / code_version recorded in the summary.

    sage -python F22_unit.py
"""
import os
import sys
import json
import gzip
import glob
import shutil
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
BR = importlib.import_module("22_brane")
OUT = os.path.join(HERE, "F22_data", "rerun")
os.makedirs(os.path.join(OUT, "22_data"), exist_ok=True)
BR.HERE = OUT
CK = os.path.join(HERE, "F22_data", "ckpt_unit")
CHAINS = os.path.join(HERE, "15_data", "brane_A3_w2.json")
results = {}


def say(*a):
    print(*a, flush=True)


def ser(B):
    return {km: {tuple(sorted(U)): {tuple(sorted(U2)): str(x) for U2, x in r.items()} for U, r in G.items()}
            for km, G in B.gp.items()}


def run(extra, tag):
    return BR.run(["A", "3", "2", "--chains", CHAINS, "--tag", tag, "--no-save"] + extra)


def refused(extra, tag):
    try:
        run(extra, tag)
    except BR.PipelineError as e:
        say("   refused as expected: %s" % str(e)[:300])
        return True
    return False


shutil.rmtree(CK, ignore_errors=True)
say("== (a) checkpoint header")
B1 = run(["--checkpoint", CK], "unit_ckpt1")
nfiles = len(glob.glob(os.path.join(CK, "g_*.json.gz")))
hdr = json.load(gzip.open(sorted(glob.glob(os.path.join(CK, "g_*.json.gz")))[0], "rt"))["header"]
say("   %d checkpoint files; header keys %s; piece %s, levels %s, code %s, solver %s" % (
    nfiles, sorted(hdr), hdr["piece"], hdr["levels"], hdr["code"], hdr["solver"][:20]))
results["header_has_piece_levels_code"] = all(a in hdr for a in ("piece", "levels", "code", "solver", "ansatz"))
B2 = run(["--checkpoint", CK], "unit_ckpt2")
results["rerun_reads_all"] = B2.stats.get("ckpt_loaded", 0) == len(B1.selected_pairs())
results["rerun_same_brane"] = ser(B1) == ser(B2)
say("   rerun: %d components read from the checkpoint; same polynomial brane: %s" % (
    B2.stats.get("ckpt_loaded", 0), results["rerun_same_brane"]))
results["piece_mismatch_refused"] = refused(["--checkpoint", CK, "--piece", "3"], "unit_ckpt3")
# another code version in one header
f0 = sorted(glob.glob(os.path.join(CK, "g_*.json.gz")))[0]
rec = json.load(gzip.open(f0, "rt"))
rec0 = json.loads(json.dumps(rec))
rec["header"]["code"] = "0000000000000000"
with gzip.open(f0, "wt") as fh:
    json.dump(rec, fh)
results["other_code_refused"] = refused(["--checkpoint", CK], "unit_ckpt4")
B5 = run(["--checkpoint", CK, "--ckpt-any-code"], "unit_ckpt5")
results["other_code_accepted_with_flag"] = ser(B5) == ser(B1)
# old format
rec = json.loads(json.dumps(rec0))
for a in ("piece", "levels", "code", "solver", "ansatz"):
    rec["header"].pop(a, None)
rec["header"]["format"] = "22-ckpt-v1"
with gzip.open(f0, "wt") as fh:
    json.dump(rec, fh)
results["old_format_refused"] = refused(["--checkpoint", CK], "unit_ckpt6")
B7 = run(["--checkpoint", CK, "--ckpt-any-code"], "unit_ckpt7")
results["old_format_accepted_with_flag"] = ser(B7) == ser(B1)

say("== (b) verify_passed fingerprint")
VK = os.path.join(HERE, "F22_data", "verify_unit")
shutil.rmtree(VK, ignore_errors=True)
os.makedirs(VK)
B1.ckpt_dir = VK
B1.verify_parallel_min = 0
fp0 = B1.brane_fingerprint().hexdigest()
B1.verify(None, workers=2)
files = glob.glob(os.path.join(VK, "verify_passed_*.jsonl"))
nblocks = sum(1 for _ in open(files[0])) if files else 0
say("   first parallel check: %d record file(s), %d blocks passed" % (len(files), nblocks))
B1.verify(None, workers=2)          # the log line says how many blocks were skipped
results["second_check_same_file"] = len(glob.glob(os.path.join(VK, "verify_passed_*.jsonl"))) == 1
# change one gluing coefficient: other fingerprint, and the check fails
km = sorted(B1.gp)[0]
U = sorted(B1.gp[km], key=lambda u: sorted(u))[0]
U2 = sorted(B1.gp[km][U], key=lambda u: sorted(u))[0]
x = B1.gp[km][U][U2]
b, cf = list(x)[0]
B1.gp[km][U][U2] = x + B1.K.term(b, cf)
fp1 = B1.brane_fingerprint().hexdigest()
results["fingerprint_changes_with_term"] = fp1 != fp0
try:
    B1.verify(None, workers=2)
    results["changed_brane_fails"] = False
except BR.PipelineError as e:
    say("   changed brane: %s" % str(e)[:200])
    results["changed_brane_fails"] = True
B1.gp[km][U][U2] = x
BR._CODE = dict(BR.code_version(), **{"22_brane.py sha256": "ffffffffffffffff"})
results["fingerprint_changes_with_code"] = B1.brane_fingerprint().hexdigest() != fp0
BR._CODE = None
results["fingerprint_restored"] = B1.brane_fingerprint().hexdigest() == fp0

say("== (c) summary records the code version")
sm = json.load(open(os.path.join(OUT, "22_data", "summary_unit_ckpt1.json")))
say("   summary run info: %s" % json.dumps(sm.get("run")))
results["summary_has_run_info"] = "code" in sm.get("run", {}) and "solver" in sm.get("run", {})

say("RESULTS %s" % json.dumps(results))
say("ALL PASS" if all(results.values()) else "SOME FAILED: %s" % [a for a, v in results.items() if not v])
json.dump(results, open(os.path.join(HERE, "F22_data", "unit_results.json"), "w"), indent=1)
sys.exit(0 if all(results.values()) else 1)
