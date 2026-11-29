"""16 -- summary of the port logs (16_logs/port_*.log): per case steps, covered, pass, H_0, failures.  Pure python."""
import glob, re, os
HERE = os.path.dirname(os.path.abspath(__file__))
for f in sorted(glob.glob(os.path.join(HERE, "16_logs", "port_*.log"))):
    if f.endswith("DONE.log"):
        continue
    lines = [l for l in open(f) if l.startswith("step")]
    cov = [l for l in lines if "not covered" not in l]
    ok = [l for l in cov if re.search(r"d G \+ G d = 0 at (\d+)/\1 sources", l)]
    h0 = [l for l in cov if "H_0 non-trivial: True" in l]
    nc = {}
    for l in lines:
        m = re.search(r"not covered \((.*?)\)", l)
        if m:
            nc[m.group(1)[:30]] = nc.get(m.group(1)[:30], 0) + 1
    fails = [l.split(":")[0] for l in cov if l not in ok]
    done = any(l.startswith("SUMMARY") for l in open(f))
    print("%-28s steps %2d  covered %2d  pass %2d  H_0 %2d  fail %s  not covered %s%s" % (
        os.path.basename(f), len(lines), len(cov), len(ok), len(h0), fails, nc, "" if done else "  (running)"))
