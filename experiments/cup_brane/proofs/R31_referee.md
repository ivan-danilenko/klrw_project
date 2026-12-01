# R31 — Referee report on 31 (quadratic relations of the basic algebra; differential of the cup's minimal resolution)

## RESUME NOTES (keep at the top)

*Started 2026-12-01.* Referee of `31_differential.md`. My files: this report, `checks/R31_*.py`, `checks/R31_data/`,
`checks/R31_logs/`; large temporaries in `SCRATCH/R31_parts/` (SCRATCH =
`/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad`).
Rules: nothing under `klrw/` modified; no git state changes; jobs > 1 GB under `22_watch.py`, one at a time, `--mem-gb ≤ 8`.

* **Done:** read README_FOR_PROVERS, 31 (whole), 26 §§0, 4, 7.1, R26b §§0, 5; all of 31's scripts.
  14:20 check 1 + 2 DONE for all seven cases: `R31_rel.py CASE` (own loader `R31_lib.py`; products = R26b's own
  chunks `SCRATCH/R26b_full/*`, not 31's; logs `R31_logs/rel_*.log`, data `R31_data/rel_*.json.gz`). Shape rule, ±1
  (canonical arrows only), Laurent factorisation at every pair, faithfulness: all confirmed; counts = 31's.
* 14:22–14:36 Rule G (`R31_ruleg.py`, own solver; admissible sets enumerated on the complement of the projected gauge,
  exact by gauge invariance): sl_4 ω_2 (all verdicts re-checked over ℚ) dim X = 62 = dim G; D_4 ω_1 357 = 357;
  sl_5 ω_2 421 = 421; controls (corrupted input flagged; pair-flip gauge gives excess 5) — logs `R31_logs/ruleg_*.log`.
* 14:26–14:33 sign normalisations (`R31_signs.py`): table of 31 §3.2 reproduced in six cases (D_5 ω_5 pending);
  witnesses verified (arrow-even, odd rhs); CIR+ witness 12 faces in sl_6 ω_3; SQ− witnesses large (≈ 500 faces).
* 14:30 diagonal (`R31_diag.py`): rigidity certificate D(T) = Σ{Z_W ⊆ D(T)} at every type of sl_4, D_4, sl_5, D_5 ω_1
  ⇒ every same-dimension replacement of a single D(T) is detected (proof, given the data); controls ok.
* 14:30 literature: BLPW 1010.2001 and Webster 1611.06541 read from the TeX sources in SCRATCH/lit (w1010_clean.tex,
  w1611_clean.tex): quotes accurate; two imprecisions (see §7).
* **Running (since 14:36):** `python3 22_watch.py --mem-gb 8 --timeout 14400 --log R31_logs/ruleg_D5_w1.log -- python3
  R31_ruleg.py D5_w1 --e1 10 --cap 16 --rounds 8` (P31.6). If interrupted: rerun the same command.
* **Next:** signs + diag on sl_6 ω_3 / D_5 ω_5 (after the D_5 ω_1 run; memory); Koszul checks ([q^3]C′ by own series
  R26b_comb vs dim A_3 in `R31_data/dimA3_*.json.gz`); write the report body.

## 0. Verdicts

(to be filled)
