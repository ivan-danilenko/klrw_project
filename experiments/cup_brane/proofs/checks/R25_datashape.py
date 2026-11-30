"""
R25 (referee of 25_selfduality.md): test the SHAPE predicted by Theorem 25.6 / Cor. 25.7 on the stored minimal
resolutions (data the proof did not use).  Plain python3, read-only on the data files.

Prediction of Thm 25.6 + Cor 25.7 (+ property (S): T^* = T, computed elsewhere):
  (a) length exactly 2N;
  (b) the top term P_{2N} is ONE copy of the projective cover of L, at position 2N (positive normalisation);
  (c) linear: P_T<j> in P_h only for j = h (positive / self-dual normalisation);
  (d) m_{h,T} = m_{2N-h,T}  (Hom(P_.,A)^* is again the minimal resolution, shifted by <-2N>);
  (e) totals by h palindromic.
Also (f) in the explicit complex minres_A3_w2.json: the unique summand at h = 8 has the type of the summand at h = 0.

    python3 R25_datashape.py > R25_logs/datashape.log
"""
import json
import os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
D21 = os.path.join(HERE, "21_data")


def check_top(fname, N):
    d = json.load(open(os.path.join(D21, fname)))
    ok = True
    mult = defaultdict(lambda: defaultdict(int))     # type -> h -> mult
    pos_bad = 0
    tot = defaultdict(int)
    shifted = {}
    for row in d["table"]:
        T = row["type"]
        offs = {j - h for (h, j, m) in row["rows"]}
        # linear up to ONE shift per type (the normalisation offset c_T of 21 section 12; R24: = self-dual centre)
        if len(offs) != 1:
            pos_bad += 1
        elif offs != {0}:
            shifted[T] = offs.pop()
        for (h, j, m) in row["rows"]:
            mult[T][h] += m
            tot[h] += m
    H = max(tot)
    top = [(T, mult[T][H]) for T in mult if mult[T].get(H, 0)]
    bottom = [(T, mult[T][0]) for T in mult if mult[T].get(0, 0)]
    sym_bad = [T for T in mult if any(mult[T].get(h, 0) != mult[T].get(2 * N - h, 0) for h in range(0, 2 * N + 1))]
    print(f"{fname}: N={N}, types={len(mult)}, length={H} (2N={2*N}), totals by h={[tot[h] for h in range(H+1)]}")
    print(f"   bottom={bottom}, top={top}, types not linear up to one shift={pos_bad}, "
          f"types with table offset != 0 (normalisation c_T): {shifted}, "
          f"types violating h<->2N-h symmetry={sym_bad}")
    ok &= (H == 2 * N) and top == [(bottom[0][0], 1)] and len(bottom) == 1 and bottom[0][1] == 1
    ok &= bottom[0][0] not in shifted
    ok &= pos_bad == 0 and not sym_bad
    ok &= all(tot[h] == tot[2 * N - h] for h in range(2 * N + 1))
    print("   PASS" if ok else "   FAIL")
    return ok


def check_r8(fname, N):
    d = json.load(open(os.path.join(D21, fname)))
    ok = True
    tot = d["totals"]["by_h"]
    print(f"{fname}: N={N}, types={len(d['rows'])}, length={len(tot)-1}, totals={tot}")
    ok &= len(tot) - 1 == 2 * N and tot == tot[::-1]
    sym_bad, lin_bad, sd_none = [], [], 0
    top, bottom = [], []
    for r in d["rows"]:
        T = r["tid"]
        m = defaultdict(int)
        k = r.get("selfdual_shift")
        if k is None:
            sd_none += 1
        for (h, a, mu) in r["surviving"]:
            m[h] += mu
            # position in the self-dual normalisation: a - k_T
            if k is not None and a - k != h:
                lin_bad.append(T)
        if any(m.get(h, 0) != m.get(2 * N - h, 0) for h in range(2 * N + 1)):
            sym_bad.append(T)
        if m.get(2 * N):
            top.append((T, m[2 * N], [x for x in r["surviving"] if x[0] == 2 * N]))
        if m.get(0):
            bottom.append((T, m[0], [x for x in r["surviving"] if x[0] == 0]))
    print(f"   bottom={bottom}, top={top}")
    print(f"   types with selfdual_shift None: {sd_none}; non-linear in sd normalisation: {len(set(lin_bad))}; "
          f"types violating h<->2N-h symmetry: {len(sym_bad)} {sym_bad[:10]}")
    ok &= len(top) == 1 and len(bottom) == 1 and top[0][0] == bottom[0][0] and top[0][1] == 1 and bottom[0][1] == 1
    ok &= not sym_bad and not lin_bad
    print("   PASS" if ok else "   FAIL")
    return ok


def check_minres(fname):
    d = json.load(open(os.path.join(D21, fname)))
    S = d["summands"]
    H = max(s["h"] for s in S)
    t0 = [s["type"] for s in S if s["h"] == 0]
    tH = [s["type"] for s in S if s["h"] == H]
    print(f"{fname}: length {H}; types at h=0: {t0}; at h={H}: {tH}; states: "
          f"{[s['state'] for s in S if s['h'] in (0, H)]}")
    ok = len(t0) == 1 and tH == t0
    print("   PASS" if ok else "   FAIL")
    return ok


if __name__ == "__main__":
    res = []
    res.append(check_top("top_A3_w2.json", 4))
    res.append(check_top("top_A4_w2.json", 6))
    res.append(check_top("top_D4_w1.json", 6))
    res.append(check_r8("r8_types_A5_w3.json", 9))
    res.append(check_minres("minres_A3_w2.json"))
    print("ALL PASS" if all(res) else "SOME FAIL")
