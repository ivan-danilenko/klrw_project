"""
R42 -- housekeeping of front 42 (Q6): for every log in 42_logs/: does it end with "# watchdog: exit 0"; its start time
(watchdog header); the 42_* scripts it ran (from the header command, plus 42_lib / 42_idem through the imports of the
script, read from the source); whether any of them has a modification time AFTER the start of the log (then the log was
produced by an earlier version); whether the prediction file named with --pred existed before the start.
Reads file system metadata and log text only.

    python3 R42_house.py
"""
import os
import re
import time
import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "42_logs")


def imports(script, seen=None):
    seen = set() if seen is None else seen
    if script in seen or not os.path.exists(os.path.join(HERE, script)):
        return seen
    seen.add(script)
    src = open(os.path.join(HERE, script)).read()
    for m in re.findall(r'import_module\("(42_[a-z0-9_]+)"\)', src):
        imports(m + ".py", seen)
    return seen


def main():
    mt = {f: os.path.getmtime(os.path.join(HERE, f)) for f in os.listdir(HERE) if f.startswith("42_") and f.endswith(".py")}
    print("42 scripts, modification times:")
    for f in sorted(mt):
        print("   %s  %s" % (time.strftime("%m-%d %H:%M:%S", time.localtime(mt[f])), f))
    rows = []
    for lg in sorted(os.listdir(LOGS)):
        p = os.path.join(LOGS, lg)
        txt = open(p, errors="replace").read().splitlines()
        head = txt[0] if txt else ""
        last = txt[-1] if txt else ""
        m = re.search(r"start (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", head)
        start = time.mktime(datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timetuple()) if m else None
        scripts = set()
        for s in re.findall(r"(42_[a-z0-9_]+\.py)", head):
            scripts |= imports(s)
        later = sorted(s for s in scripts if start is not None and mt.get(s, 0) > start)
        pm = re.search(r"--pred (\S+)", head)
        pred = ""
        if pm:
            pp = os.path.join(HERE, "..", "..", pm.group(1))
            pp = pp if os.path.exists(pp) else os.path.join(os.path.dirname(HERE), "..", pm.group(1))
            if os.path.exists(pp):
                pred = "pred before start: %s" % (os.path.getmtime(pp) < start)
            else:
                pred = "pred file not found"
        ok = last.startswith("# watchdog: exit 0")
        rows.append((lg, m.group(1)[11:] if m else "-", "exit 0" if ok else ("NO WATCHDOG LINE" if not last.startswith(
            "# watchdog") else last[:40]), ",".join(sorted(scripts)) or "-", ",".join(later) or "-", pred))
    print("\nlog | start | last line | 42 scripts run (with imports) | of these modified AFTER the start | prediction")
    for r in rows:
        print(" | ".join(r))
    bad = [r for r in rows if r[2] != "exit 0"]
    print("\nlogs not ending with '# watchdog: exit 0': %d of %d" % (len(bad), len(rows)))
    for r in bad:
        print("   %s: %s" % (r[0], r[2]))
    print("logs whose scripts changed after their start: %d" % sum(1 for r in rows if r[4] != "-"))


if __name__ == "__main__":
    main()
