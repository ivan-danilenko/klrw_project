"""
24 (round 3, after R24b, repair E2) -- from mod p to characteristic 0 for the full-state characters used by R24b's
exhaustive region enumeration (R24b_regions.py reads 23_data/chars_CASE.json, computed mod p2 = 2^31 - 1).

Input:
  * 23_data/chars_CASE.json: graded characters ch(U) = (dim_q e(s)U)_s of the simples U of T~ over F_{p2}, ALL states;
  * 21_data/r8/CASE/types.jsonl + the brane's vertex states: the multiplicities m_T(s) = dim_q e(s)L_T at the VERTEX states
    s, computed mod p3 = 134217689 and certified to be the characteristic-0 multiplicities by exact Q-ranks of the trace
    forms at every vertex state (R21c s B.4 / 21 s11.5, logs R21c_logs/char0_CASE.log; r8 = r6 type by type, 21 s13.2).
Checks (24 s6.4, Lemma 24.24):
  (alpha) the vertex characters of 23's simples (restricted to the vertex states, normalised by one global shift per type)
          and those of 21's types coincide as sets, by a bijection;
  (beta)  the vertex characters of 23's simples are linearly independent over Q(q) (rank of the matrix at q = 1, and at
          q = 2 if needed: a dependence over Q(q) would kill every maximal minor identically in q).
If both hold, every characteristic-0 simple S reduces mod p2 to a single simple U_S (up to shift), so its full character at
EVERY state equals ch(U_S): the supports used by R24b_regions.py are the characteristic-0 supports.

    sage -python 24_char0transfer.py A3_w2 | D4_w1
"""
import gzip
import json
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
from sage.all import QQ, matrix  # noqa: E402

CASES = {"A3_w2": "22_data/brane_A3_w2.json.gz", "D4_w1": "22_data/brane_D4_w1_stored.json.gz"}


def tok(x):
    return x if x.startswith("W") else int(x[1:])


def sname(s):
    return " ".join(x if isinstance(x, str) else str(x) for x in s)


def normalise(ch):
    """ch: {state: Counter(degree -> dim)}; shift so that the global minimum degree is 0; frozen form"""
    ch = {s: c for s, c in ch.items() if sum(c.values())}
    if not ch:
        return None
    lo = min(min(c) for c in ch.values())
    return frozenset((s, frozenset((d - lo, m) for d, m in c.items() if m)) for s, c in ch.items())


def main():
    case = sys.argv[1]
    raw = json.load(gzip.open(os.path.join(HERE, CASES[case]), "rt"))
    st = [sname(tuple(tok(x) for x in p["state"])) for p in raw["projectives"]]
    vstates = sorted(set(st))
    rows = [json.loads(l) for l in open(os.path.join(HERE, "21_data", "r8", case, "types.jsonl"))]
    c23 = json.load(open(os.path.join(HERE, "23_data", "chars_%s.json" % case)))
    chars, prime = c23["chars"], c23["prime"]
    print("%s: %d vertex states; 21 types %d (mod 134217689, char-0 certified at vertex states); 23 simples %d "
          "(characters at all %s states, mod %d)" % (case, len(vstates), len(rows), len(chars), c23["nstates"], prime))
    # vertex characters of 21's types
    v21 = {}
    for r in rows:
        per = defaultdict(dict)
        for (v, m, rk) in r["spans"]:
            old = per[st[v]].get(m)
            assert old in (None, rk), "inconsistent spans at one state"
            per[st[v]][m] = rk
        v21[r["tid"]] = normalise({s: Counter(c) for s, c in per.items()})
    # (gamma) the r8 data (mod 134217689) agree with the round-6 data (mod 268435399) that R21c certified against exact
    # Q-ranks (R21c_logs/char0_CASE.log): same set of normalised vertex characters
    r6 = json.load(open(os.path.join(HERE, "21_data", "r6_probe_%s.json" % case)))["rows"]
    v6 = []
    for r in r6:
        per = defaultdict(dict)
        for sp in r["spans"]:              # round-6 spans carry a fourth field (unused here)
            v, m, rk = sp[:3]
            per[st[v]][m] = rk
        v6.append(normalise({s: Counter(c) for s, c in per.items()}))
    print("  (gamma) vertex characters of the r8 types = those of the R21c-certified round-6 types (as sets; round 6 "
          "stores one row per probe, %d rows): %s (%d distinct / %d types)" % (
              len(v6), set(v6) == set(v21.values()), len(set(v6)), len(v21)))
    # vertex characters of 23's simples (both orientations of the grading, since the conventions may differ)
    def ch23(U, sign):
        out = {}
        for s in vstates:
            c = chars[U].get(s)
            if c is None:
                continue
            it = c.items() if isinstance(c, dict) else enumerate(c)
            out[s] = Counter({sign * int(d): int(m) for d, m in it if int(m)})
        return normalise(out)
    for sign in (1, -1):
        v23 = {U: ch23(U, sign) for U in chars}
        inv23 = defaultdict(list)
        for U, x in v23.items():
            inv23[x].append(U)
        match = {T: inv23.get(x, []) for T, x in v21.items()}
        ok = all(len(m) == 1 for m in match.values()) and len(set(m[0] for m in match.values() if m)) == len(v21) == len(
            chars)
        print("  (alpha) orientation %+d: every 21 type matches exactly one 23 simple by its vertex character, bijectively: "
              "%s (unmatched 21 types %d; 23 simples with a non-unique vertex character %d)" % (
                  sign, ok, sum(1 for m in match.values() if not m), sum(1 for v in inv23.values() if len(v) > 1)))
        if ok:
            break
    # (beta) linear independence of 23's vertex characters
    cols = sorted(set((s, d) for U in chars for (s, c) in (v23[U] or ()) for (d, m) in c))
    for q0 in (1, 2):
        M = []
        for U in sorted(chars):
            row = Counter()
            for (s, c) in (v23[U] or ()):
                for (d, m) in c:
                    row[s] += m * q0 ** d
            M.append([row[s] for s in vstates])
        r = matrix(QQ, M).rank()
        print("  (beta) q = %d: rank of the %d x %d matrix of vertex characters = %d (full: %s)" % (
            q0, len(M), len(vstates), r, r == len(M)))
        if r == len(M):
            break
    # bonus: the support of every 23 simple meets the vertex states (no simple invisible at vertex states)
    print("  every 23 simple is non-zero at some vertex state: %s" % all(v23[U] for U in chars))
    print("SUMMARY %s: alpha %s, beta %s" % (case, ok, r == len(chars)))


if __name__ == "__main__":
    main()
