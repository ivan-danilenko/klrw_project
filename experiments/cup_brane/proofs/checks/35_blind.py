"""
35 -- wrapper for the blind tests on D_5 w5: prints the date, the SHA-256 and the full contents of a prediction file,
then runs the test command (its output follows in the same log).  Use it under the watchdog:

    python3 22_watch.py --mem-gb N --timeout S --log 35_logs/LOG -- python3 35_blind.py 35_data/pred_NAME.txt -- CMD...
"""
import sys
import hashlib
import subprocess
import datetime


def main():
    a = sys.argv[1:]
    k = a.index("--")
    pred = a[0]
    cmd = a[k + 1:]
    data = open(pred, "rb").read()
    print("# blind test, started %s" % datetime.datetime.now().isoformat(timespec="seconds"), flush=True)
    print("# prediction file %s  SHA-256 %s" % (pred, hashlib.sha256(data).hexdigest()), flush=True)
    print("# ---------------- prediction (verbatim) ----------------", flush=True)
    print(data.decode("utf-8"), flush=True)
    print("# ---------------- test command: %s ----------------" % " ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
