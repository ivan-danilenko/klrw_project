# 12 — A generator for the adjacent gluing maps of the cup (I-) brane, tested by direct composition

## RESUME NOTES (keep up to date)

* **Finished:** library `checks/12_lib.py` (tree-formula envelopes built lazily per vertex, generated
  maps, direct-composition test `d_{J'}G + G d_J = 0`); `checks/12_unique.py` (Rule 11.1 with the closed
  exterior-algebra sign rule): sl_4 ω_2 all 4 unique-colour steps pass, negative controls detected,
  H_0 non-triviality test positive.
* **Doing now:** step 1 at scale (sl_5 ω_2, D_4, D_5 ω_1, sl_6 ω_2/ω_3, D_5 spinor, sl_7 ω_2).
* **Next:** step 2 (repeated moving colour), step 3 (scale), step 4 (higher components).
* **Where:** logs in `checks/12_logs/`.

