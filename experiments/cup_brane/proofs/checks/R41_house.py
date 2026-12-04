"""
R41 -- housekeeping of front 41 (own code; reads files and file times only; git is called read-only):
  * every log in 41_logs/: header (command, start time), last line (watchdog status), and whether the script it runs --
    or a 41_ module that script imports -- was last modified AFTER the log started;
  * the prediction file: modification time, SHA-256, and in which logs its SHA-256 appears;
  * the git history of the 41_ files (read-only: git log / git status).

    python3 R41_house.py
"""
import os
import re
import sys
import glob
import hashlib
import datetime
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
CB = os.path.dirname(os.path.dirname(HERE))
IMPORTS = {"41_cert.py": ["41_lib.py"], "41_idem.py": ["41_lib.py", "41_cert.py"], "41_d2member.py": ["41_lib.py"],
           "41_aggregate.py": ["41_lib.py"], "41_porttest.py": ["41_lib.py"], "41_klrwtest.py": ["41_lib.py"],
           "41_controls.py": ["41_lib.py", "41_cert.py"], "41_cost_d6.py": ["41_lib.py"], "41_batch.py": []}


def mtime(p):
    return datetime.datetime.fromtimestamp(os.path.getmtime(p))


def main():
    pred = os.path.join(HERE, "41_data", "pred_41_A6_w3.txt")
    psha = hashlib.sha256(open(pred, "rb").read()).hexdigest()
    print("prediction file: modified %s, SHA-256 %s" % (mtime(pred), psha))
    for f in sorted(glob.glob(os.path.join(HERE, "41_*.py"))):
        print("script %-18s modified %s  SHA-256 %s" % (os.path.basename(f), mtime(f),
                                                         hashlib.sha256(open(f, "rb").read()).hexdigest()[:16]))
    # which imports does each script really have?
    for f in sorted(glob.glob(os.path.join(HERE, "41_*.py"))):
        src = open(f).read()
        imp = sorted(set(re.findall(r"import_module\(\"(\d\d_\w+)\"\)", src)) | set(re.findall(r"^import (\w+)", src, re.M)))
        print("   %s imports %s" % (os.path.basename(f), imp))
    print()
    late = []
    for lg in sorted(glob.glob(os.path.join(HERE, "41_logs", "*.log"))):
        lines = open(lg, errors="replace").read().rstrip().splitlines()
        if not lines:
            print("EMPTY", lg)
            continue
        head, last = lines[0], lines[-1]
        m = re.search(r"start (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", head)
        start = datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S") if m else None
        scr = re.findall(r"(41_\w+\.py)", head)
        status = last[:60] if last.startswith("# watchdog") else ("NO WATCHDOG LINE: " + last[:60])
        has_pred = psha in open(lg, errors="replace").read()
        flag = []
        if start:
            for s in scr:
                for t in [s] + IMPORTS.get(s, []):
                    p = os.path.join(HERE, t)
                    if os.path.exists(p) and mtime(p) > start:
                        flag.append("%s modified %s" % (t, mtime(p).strftime("%H:%M:%S")))
        if flag:
            late.append((os.path.basename(lg), flag))
        print("%-62s start %s | %-34s | pred SHA %s | %s" % (os.path.basename(lg), start.strftime("%H:%M:%S") if start
                                                              else "?", status[:34], "yes" if has_pred else "no ",
                                                              "; ".join(flag) if flag else "-"))
    print()
    print("logs whose script (or an imported 41_ module) was modified after the log started: %d" % len(late))
    for x in late:
        print("   ", x)
    print()
    for cmd in (["git", "log", "--format=%h %ad %s", "--date=iso", "--", "proofs/checks/41_lib.py",
                 "proofs/checks/41_cert.py", "proofs/checks/41_data/pred_41_A6_w3.txt", "proofs/41_exact_certificate.md"],
                ["git", "status", "--short", "--", "proofs/checks/41_lib.py", "proofs/checks/41_cert.py",
                 "proofs/checks/41_idem.py", "proofs/checks/41_data", "proofs/checks/41_logs"]):
        r = subprocess.run(cmd, cwd=CB, capture_output=True, text=True)
        print("$ " + " ".join(cmd[:4]) + " ...")
        print("\n".join(x[:150] for x in r.stdout.splitlines()[:40]))


if __name__ == "__main__":
    main()
