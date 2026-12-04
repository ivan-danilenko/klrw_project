"""
R39 -- housekeeping of front 39: (a) which logs end with "# watchdog: exit 0"; (b) for every log, its watchdog start
time against the modification time of the script(s) it ran (a script changed after a log STARTED means the log was
made by an earlier version); (c) the prediction files: modification times, SHA-256, and the first log that prints them.

    python3 R39_house.py
"""
import os
import re
import hashlib
import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
L = os.path.join(HERE, "39_logs")


def mtime(p):
    return datetime.datetime.fromtimestamp(os.path.getmtime(p))


def main():
    scripts = {f: mtime(os.path.join(HERE, f)) for f in os.listdir(HERE) if f.startswith("39_") and
               (f.endswith(".py") or f.endswith(".sh"))}
    print("scripts and modification times:")
    for f, t in sorted(scripts.items(), key=lambda a: a[1]):
        print("   %s  %s" % (t.strftime("%Y-%m-%d %H:%M:%S"), f))
    rows = []
    for f in sorted(os.listdir(L)):
        if not f.endswith(".log"):
            continue
        txt = open(os.path.join(L, f), errors="replace").read()
        lines = txt.strip().splitlines()
        last = lines[-1] if lines else ""
        m = re.search(r"# watchdog: (.*?) \| mem limit .*? \| start (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", txt)
        start = datetime.datetime.strptime(m.group(2), "%Y-%m-%d %H:%M:%S") if m else None
        cmd = m.group(1) if m else ""
        used = sorted(set(re.findall(r"(39_[a-z_0-9]+\.py)", cmd)))
        later = [s for s in used if s in scripts and start and scripts[s] > start]
        # 39_lib / 39_idem / 39_rel are imported by others
        imp = []
        for s in used:
            p = os.path.join(HERE, s)
            if os.path.exists(p):
                src = open(p).read()
                imp += re.findall(r'import_module\("(39_[a-z_0-9]+)"\)', src)
        imp = sorted(set(i + ".py" for i in imp))
        later_imp = [s for s in imp if s in scripts and start and scripts[s] > start]
        rows.append((f, last.startswith("# watchdog: exit 0"), start, used, later, later_imp, last[:90]))
    print("\nlogs: name | ends with exit 0 | start | scripts | script modified after start | imported module "
          "modified after start")
    for r in rows:
        print("   %-62s %-5s %s %s %s %s" % (r[0], r[1], r[2].strftime("%H:%M:%S") if r[2] else "--------",
                                         ",".join(r[3]), ("LATER:" + ",".join(r[4])) if r[4] else "",
                                         ("IMPLATER:" + ",".join(r[5])) if r[5] else ""))
        if not r[1]:
            print("        last line: %s" % r[6])
    print("\nprediction files:")
    for f in sorted(os.listdir(os.path.join(HERE, "39_data"))):
        if f.startswith("pred_"):
            p = os.path.join(HERE, "39_data", f)
            h = hashlib.sha256(open(p, "rb").read()).hexdigest()
            print("   %s  %s  SHA-256 %s" % (mtime(p).strftime("%Y-%m-%d %H:%M:%S"), f, h))
            first = None
            for g in sorted(os.listdir(L)):
                if g.endswith(".log") and h in open(os.path.join(L, g), errors="replace").read():
                    m = re.search(r"start (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", open(os.path.join(L, g)).read())
                    t = m.group(1) if m else "?"
                    if first is None or t < first[0]:
                        first = (t, g)
            print("      earliest log printing this hash: %s" % (first,))


if __name__ == "__main__":
    main()
