"""
R38 -- does SOME state of the type of a given whole state satisfy (HI)?  (38 Theorem 38.4 needs (HI) at one state of the
type only: P32.2 at T is a statement about End(P'_T).)

States reached from s by exchanging two adjacent letters whose crossing has degree 0 and whose bigon is 1 (different,
non-adjacent black colours, or a black letter and a red of another colour -- psi^2 = 1, so P'_s ~ P'_{s'}, 26 §1;
also checked here: min delta(s, s') = 0 and both whole).  Breadth-first, up to --cap states; at every state the delta = 2
self cosets are tested for (HI) and (HCyc).

    python3 R38_class_hi.py CASE "STATE" [--cap N]
"""
import os
import sys
import time
from collections import Counter, deque
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import R38_lib as L  # noqa: E402
from R38_hi_walk import whole_and_delta2  # noqa: E402
from R38_hi_scan import analyse_d  # noqa: E402
T0 = time.time()


def main():
    name, stext = sys.argv[1], sys.argv[2]
    cap = int(sys.argv[sys.argv.index("--cap") + 1]) if "--cap" in sys.argv else 20000
    cs = L.case(name)
    s0 = L.parse(stext)
    seen = {s0}
    q = deque([s0])
    st = Counter()
    good = []
    while q and len(seen) <= cap:
        s = q.popleft()
        ok, d2 = whole_and_delta2(cs, s)
        st["states visited"] += 1
        st["whole: %s" % ok] += 1
        if not ok:
            continue
        nbad = sum(1 for d in d2 if not analyse_d(s, d)[0])
        nbadc = sum(1 for d in d2 if not analyse_d(s, d)[1])
        st["states with every delta=2 coset an involution (HI)"] += (nbad == 0)
        st["states with (HCyc) at every delta=2 coset"] += (nbadc == 0)
        st["delta=2 cosets per state = %d" % len(d2)] += 1
        if nbad == 0 and len(good) < 5:
            good.append(L.text(s))
        for j in range(len(s) - 1):
            a, b = s[j], s[j + 1]
            if a == b or (a < 0 and b < 0):
                continue
            if L.cdeg(cs.adj, a, b) != 0:
                continue
            t = list(s)
            t[j], t[j + 1] = b, a
            t = tuple(t)
            if t not in seen:
                seen.add(t)
                q.append(t)
    # isomorphism check of a few states with s0
    print("[%7.1fs] RESULT %s from %s" % (time.time() - T0, name, L.text(s0)))
    for k, v in sorted(st.items()):
        print("   %s: %d" % (k, v))
    for g in good:
        LD = L.LowDelta(cs, s0, L.parse(g))
        mind = min(LD.delta_of(a) for a in LD.enumerate(0)) if LD.enumerate(0) else None
        print("   (HI) holds at %s   (min delta to s0: %s)" % (g, mind))
    print("   queue exhausted: %s (class size %s)" % (not q, len(seen) if not q else ">= %d" % len(seen)))


if __name__ == "__main__":
    main()
