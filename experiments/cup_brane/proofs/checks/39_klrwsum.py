"""
39 -- summary of the exact klrw checks of the relations (39_klrw_full.py logs): only logs ending with "# watchdog: exit 0"
are used; the sampled first types are read from the line "random sample of K first types ...: [list]"; statistics are
summed from the RESULT block; distinct types (samples may overlap) and blocks counted.

    python3 39_klrwsum.py CASE
"""
import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    case = sys.argv[1]
    L = os.path.join(HERE, "39_logs")
    files = sorted(f for f in os.listdir(L) if (f.startswith("klrwsample_%s" % case) or f.startswith("klrwcompl_%s" % case))
                   and f.endswith(".log") and "_cut_" not in f)
    stat = Counter()
    types = set()
    used, skipped = [], []
    per_type_times = []
    for f in files:
        lines = open(os.path.join(L, f)).read().splitlines()
        if not lines or not lines[-1].startswith("# watchdog: exit 0"):
            skipped.append(f)
            continue
        used.append(f)
        tl = None
        res = False
        for ln in lines:
            m = re.search(r"random sample of \d+ first types .*: \[(.*)\]", ln)
            if m:
                tl = [int(x) for x in m.group(1).split(",") if x.strip()]
            if "RESULT" in ln:
                res = True
                continue
            if res:
                m = re.match(r"\[\s*[\d.]+s\]\s+(\d+)\s+(.*?)\s*\{", ln)
                if m:
                    stat[m.group(2)] += int(m.group(1))
            m = re.search(r"types done, last \d+ \(([\d.]+) s, ([\d.]+) s/type", ln)
        if tl:
            types |= set(tl)
        m = [ln for ln in lines if "types done" in ln]
        if m:
            mm = re.search(r"\(([\d.]+) s, ([\d.]+) s/type, ([\d.]+) s/product\)", m[-1])
            if mm:
                per_type_times.append((f, float(mm.group(2)), float(mm.group(3))))
    print("logs used (exit 0): %d; not used (cut or running): %s" % (len(used), skipped))
    nW = sum(1 for t in types if t < 6636) if case == "A6_w3" else None
    print("distinct sampled first types: %d (whole %s, complement %s)" % (len(types), nW,
                                                                          len(types) - nW if nW is not None else None))
    for k, v in sorted(stat.items()):
        print("   %9d  %s" % (v, k))
    for f, a, b in per_type_times:
        print("   %s: %.1f s/type, %.3f s/product" % (f, a, b))


if __name__ == "__main__":
    main()
