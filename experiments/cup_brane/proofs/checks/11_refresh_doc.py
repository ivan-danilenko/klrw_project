"""Refresh the coverage table and the list of null-homotopic cases in 11_comparison_map.md §2.3 (python3)."""
import os, subprocess, re
HERE = os.path.dirname(os.path.abspath(__file__))
doc = os.path.join(HERE, "..", "11_comparison_map.md")
cov = subprocess.run(["python3", os.path.join(HERE, "11_coverage.py")], capture_output=True, text=True).stdout
tab, rest = cov.split("\n\n", 1)
special = "\n".join("    " + l.strip() for l in rest.splitlines()[1:] if l.strip())
s = open(doc).read()
a = s.index("| type, max mult |")
b = s.index("\n\n", a)
s = s[:a] + tab.strip() + s[b:]
a = s.index("Classes with null-homotopic chain maps (chain maps / null-homotopic):\n\n") + len("Classes with null-homotopic chain maps (chain maps / null-homotopic):\n\n")
b = s.index("\n\nFurther: `11_solve.py` on the 7-strand", a)
s = s[:a] + special + s[b:]
open(doc, "w").write(s)
print("refreshed")
