# 12 — A generator for the adjacent gluing maps of the cup (I-) brane, tested by direct composition

## RESUME NOTES (keep up to date)

* **Finished:** library `checks/12_lib.py` (tree-formula envelopes built lazily per vertex, generated
  maps, direct-composition test `d_{J'}G + G d_J = 0`); `checks/12_unique.py` (Rule 11.1 with the closed
  exterior-algebra sign rule): sl_4 ω_2 all 4 unique-colour steps pass, negative controls detected,
  H_0 non-triviality test positive.
* **Step 1 results so far:** closed sign rule passes at ALL unique-colour steps of sl_4 ω_2 (4), sl_5 ω_2 (6,
  incl. the two twin-pair steps where 09 failed), D_4 ω_1 (4), D_4 ω_3 (4) — full vertex sets, negative
  controls detected, H_0 test positive; term-by-term = N on all 18 data components (exact on tree
  records; vertex coboundary on klrw records; monomial factor r_3t_34 / r_2t_21 at 4 sl_5 components).
  Exchange residues of consecutive chain terms cancel (`12_residual.py`). Background (logs
  `12_logs/unique_*.log`): D_5 ω_1, sl_6 ω_2 (full), sl_6 ω_3, D_5 ω_5, sl_7 ω_2 (96 sampled vertices/step).
* **Step 2 findings so far:** strand-following exterior sign (`12_lib.strand_sign`) makes the
  coefficient ratio constant per term type on all tree records; sign rule: (i) `(−1)^{N_X}`, (ii)
  `(−1)^{N_Y}`, (iii y) `∓η(y)(−1)^{N(y)}` (η = Dynkin bipartite sign product, N(y) = same-colour
  elements inner to y), X(b)/X(y_in) = sign of (ii); spectator pair (a',b') terms T1..T4 with sign of
  (iii b'); ±2 = (iii a') doubled where T3 is absent/dotted (D_4 step 1).
* **Doing now:** `checks/12_full.py` (generator for a repeated moving colour, Y-side rules).
* **Next:** σ for side-L steps; test on data; scale; higher components.
* **Where:** logs in `checks/12_logs/`.

