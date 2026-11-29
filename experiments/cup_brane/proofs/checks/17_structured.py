"""
17 -- Task B: is the edge supported on the bijections that permute only the colour-c strands {m} u Same and the pair
(z_0, z) of the linker z of the consecutive arc that carries the normalisation nu_z?  (17 section 3)

Local lift (17_lift.Lifter) with `moving` = {m} u Same u {z, z_0}: every other strand keeps its slot (its state may
change: exactly one slot is raised per term, as for any component of R).  Success at every source, re-checked by direct
composition, proves (for the word) that an edge with bare coefficient nu_z exists in this structured ansatz.

    python3 17_structured.py words TYPE RANK LEN N [max=<n>]
    python3 17_structured.py word TYPE RANK RED WORD
"""
import os
import sys
import time
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
L = importlib.import_module("17_lib")
LF = importlib.import_module("17_lift")
CP = importlib.import_module("17_campaign")
RD = importlib.import_module("17_rdiv")
WS = importlib.import_module("17_words")
log = L.log


def structured(ct, red, word, label=""):
    t0 = time.time()
    st = L.Stack(ct, red, word)
    a, pred = CP.predicted(st)
    out = []
    for z, nu in pred:
        if nu == "1":
            continue
        z0 = RD.twin_of(st.S, z)
        moving = {st.m} | set(st.same) | {z, z0}
        Lf = LF.Lifter(st, nu, 12, monotone=True, moving=moving)
        ok = Lf.run(joint=1, verbose=False)
        bad = len(st.anti_chain_defects(Lf.R)) if ok else None
        nt = sum(len(list(e)) for r in Lf.R.values() for e in r.values()) if ok else 0
        out.append((z, z0, nu, ok and bad == 0, nt))
        log("  %s %s red %d: z=%d z0=%d nu=%s, moving %s: %s (%d terms) [%.1fs]" % (
            label, L.wstr(word), red, z, z0, nu, sorted(moving),
            "edge exists in the structured ansatz (anti-chain, direct composition)" if ok and bad == 0 else
            ("lift FAILED" if not ok else "anti-chain defects %d" % bad), nt, time.time() - t0))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "word":
        structured([sys.argv[2], int(sys.argv[3])], int(sys.argv[4]), [int(c) for c in sys.argv[5]])
    else:
        ct = [sys.argv[2], int(sys.argv[3])]
        kw = dict(a.split("=", 1) for a in sys.argv[6:] if "=" in a)
        words = WS.scan(tuple(ct), int(sys.argv[4]), int(sys.argv[5]), allpair=True)
        mx = int(kw.get("max", len(words)))
        res = []
        for i, (red, w, same, ar) in enumerate(words[:mx]):
            res += structured(ct, red, [int(c) for c in w], "[%d/%d]" % (i + 1, len(words)))
        log("SUMMARY structured %s%d len %s N=%s: %d (word, linker) pairs, edge in the structured ansatz: %d" % (
            ct[0], ct[1], sys.argv[4], sys.argv[5], len(res), sum(1 for r in res if r[3])))
