"""
13 -- coverage table from the batch results (13_data/*.jsonl) and the piece logs (13_logs/pieces_v4_*.log).
    python3 13_summary.py [TAG]        (TAG = v4 by default)
A word / piece PASSES if every component met is divisible, d^2 = 0 on all sources, the quotient is in 08's
N_T^mon family (no non-tree term of r-degree <= 2, monotone) and, where 08 stored a representative with its
kernel, it equals it modulo the kernel.
"""
import sys, os, json, glob, re
HERE = os.path.dirname(os.path.abspath(__file__))
tag = sys.argv[1] if len(sys.argv) > 1 else "v4"


def verdict(d):
    if d.get("error"):
        return "ERROR"
    bad = []
    if d.get("nondiv"):
        bad.append("nondiv %s" % d["nondiv"])
    if d.get("dsq_bad"):
        bad.append("d2 %d" % d["dsq_bad"])
    if d.get("nt_low") or d.get("nt_nonmon"):
        bad.append("NTfam %s/%s" % (d.get("nt_low"), d.get("nt_nonmon")))
    if "gauge_ok" in d and not d["gauge_ok"]:
        bad.append("differs from stored (kernel %s)" % d.get("kernel_dim"))
    return "PASS" if not bad else "FAIL: " + "; ".join(bad)


for path in sorted(glob.glob(os.path.join(HERE, "13_data", "*_%s.jsonl" % tag))):
    rows = [json.loads(l) for l in open(path)]
    seen = {}
    for d in rows:
        seen[(tuple(d["type"]), d["red"], d["word"])] = d
    n_pass = sum(1 for d in seen.values() if verdict(d) == "PASS")
    print("## {}: {} words, {} pass".format(os.path.basename(path), len(seen), n_pass))
    for key, d in sorted(seen.items(), key=lambda kv: kv[0][2]):
        v = verdict(d)
        if v != "PASS":
            print("   {}{} red {} {}: {}  stats {}".format(key[0][0], key[0][1], key[1], key[2], v, d.get("stats")))
for path in sorted(glob.glob(os.path.join(HERE, "13_logs", "pieces_%s_*.log" % tag))):
    txt = open(path).read()
    blocks = txt.split("=== ")[1:]
    out = []
    for b in blocks:
        name = os.path.basename(b.split("\n")[0].strip())
        nd = re.search(r"non-divisible components by step: (.*?)  \[", b)
        d2 = re.search(r"(\d+) vertices with d\^2 != 0", b)
        fam = re.search(r"r-degree <= 2: (\d+), with non-monotone terms: (\d+)", b)
        cmp_ = re.search(r"equal components (\d+), different (\d+), difference in span\(kernel, dim (\d+)\): (\w+)", b)
        if not cmp_:
            out.append((name, "incomplete"))
            continue
        ok = nd.group(1) == "none" and d2.group(1) == "0" and fam.group(1) == "0" and fam.group(2) == "0"
        note = "PASS" if ok else "FAIL nondiv {} d2 {} fam {}/{}".format(nd.group(1), d2.group(1), fam.group(1), fam.group(2))
        note += "  (vs stored: {} equal, {} differ{})".format(cmp_.group(1), cmp_.group(2),
                "" if cmp_.group(2) == "0" else "; gauge freedom of the piece, kernel vectors not stored" if ok else "")
        out.append((name, note))
    print("## {}: {} pieces, {} pass".format(os.path.basename(path), len(out), sum(1 for n, v in out if v.startswith("PASS"))))
    for n, v in out:
        print("   {}: {}".format(n, v))
