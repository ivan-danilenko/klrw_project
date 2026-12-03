# R36. Referee report on 36 (a minimal resolution of the cup for D_6 ω_1 by the new method)

## RESUME NOTES

### CURRENT STATE (2026-12-03 15:55) — reading done, no computation yet; nothing of mine running

* Read: 36 (all), 26 §1.1–1.2 (Lemma 26.1/26.2, Prop. 26.2/26.3), 26 §7.1 (Thm 26.12, (F1)–(F6)), §7.1′ (Lemma 26.15,
  Cor. 26.16), CONVENTIONS, README, STATUS row 26, 01 Thm A.5 (faithfulness), 32 notation/P32.4; scripts `36_lib.py`,
  `36_types.py`, `36_koszul.py`, `36_verify.py`, `36_klrw.py`, `36_klrw_full.py`, `36_gauge.py`, `36_rule.py`, `R32_lib.py`
  (Move, bubble, block_reversal), `28_hom.py` (tor mode), `R26b_d2.Lau`; logs types/cartan/koszul/verify/klrwfull D6_w1.
* Provisional findings (to be confirmed by my own runs):
  - Lemma 26.15 is stated for any field κ ⊇ ℚ and any p ∈ (κ^×)^m, so p = 1 over ℚ is covered; exactness is part of its
    conclusion (through Thm 26.12(b) = Cor. 25.7 + Webster positivity [lit], 21 Lemma 4.4); needs (F1)–(F4) and (F3′).
  - The reduction "d² = 0 ⇐ every d²-coefficient vector lies in R(Φ) (exact, ℚ) + every row of R(Φ) holds in A (klrw)"
    is valid and does not need R(Φ) to be the whole relation space; the klrw run covers all 110 608 blocks / 122 257 rows /
    983 942 vectors (sums of the 8 part logs re-added by me: equal).
  - Injectivity check in `36_koszul.py` is vacuous as coded (rows = a kernel basis are independent by construction).
  - P36.2(d) numbers (14 020, by h) and (e) (cover Ext) were on record before 36 (26's terms; STATUS row 26 "Predictions on
    record: D_6 ω_1 14 020"); (e) follows from (d).
  - Faithfulness at p = 1: 01 Thm A.5(v) is stated over ℤ[r,t,u]; its proof works verbatim at any non-zero point (the
    citation in 36 §1.2 is slightly imprecise; klrw check does not need it).
  - Products in the construction: 2-cycles at the 582 inversion arrows (Rule 32.8, `36_rule.py`, symbolic R32_lib) and
    15 548 2-path products in the gauge fixing (`36_gauge.py`, modular evaluation).
* Plan: own library `checks/R36_lib.py` (states, G_st series, whole/F1/F4, Kostant count, terms (26.6) to t^20, moves
  d/w^U, own reduced words, own polynomial representation over ℤ as dict-polynomials, zero test on the 16 basis
  polynomials of ℚ[y] over the colour-symmetric ones); then: full exact d² check in my representation; klrw element check
  (≥ 200 components); export vs my Φ; exactness with `28_hom.py tor` at ≥ 20 states; dry run spot check.
* Files: this report; scripts `checks/R36_*.py`; logs `checks/R36_logs/`; data `checks/R36_data/`; scratch
  `…/scratchpad/R36_parts/`.
