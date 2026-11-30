"""
R24b -- numerical shadow of (SD) on the computed minimal resolutions (21_data/top_CASE.json, mod p): under (SD) and (S)
(T^* = T) the multiplicity table is symmetric, m_{h,T,j} = m_{2N-h,T,2N-j} (R24b s2.2).  rows = [h, j, mult] with j the
offset-corrected degree (j = h means linear).  Checks, per type: linear (j = h) and palindromic about N.
    python3 R24b_palin.py
"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
for case, N in (("A3_w2", 4), ("A4_w2", 6), ("D4_w1", 6)):
    d = json.load(open(os.path.join(HERE, "21_data", "top_%s.json" % case)))
    bad_lin, bad_pal, tot, nonzero_off = [], [], 0, []
    for row in d["table"]:
        m = {}
        for h, j, c in row["rows"]:
            m[(h, j)] = m.get((h, j), 0) + c
        tot += 1
        offs = set(j - h for h, j in m)          # c_T: offset of the type (21 s12); linear iff a single value
        if len(offs) != 1:
            bad_lin.append(row["type"])
        c_T = min(offs)
        nonzero_off.append(c_T) if c_T else None
        if any(m.get((2 * N - h, 2 * N - (j - c_T) + c_T), 0) != c for (h, j), c in m.items()):
            bad_pal.append(row["type"])
    print("%s (2N = %d): %d types; types with offset c_T != 0: %d; non-linear after the offset: %s; "
          "table NOT symmetric under (h, j-c_T) -> (2N-h, 2N-j+c_T): %s" % (case, 2 * N, tot, len(nonzero_off), bad_lin,
                                                                          bad_pal))
