# 33 — The leading-state rule (Conjecture 29.A) when a root repeats

## RESUME NOTES (keep at the top)

* 2026-12-01 ≈ 14:10 started. Read: R29 §§0–2.5, §§5–7; 29 §1, §5 (Def. 29.2, Conj. 29.A, Lemma 29.4 = R29.1 with
  proof, Thm 29.B); 30 §0 (Thm 30.1), §§1.1–1.4, Lemma 30.5, Prop. 30.6, Lemma 30.7″.
* Sources (arXiv e-prints = latest versions, scratchpad `33_sources/`): KR 0909.1984v1 (only version), Kleshchev
  1210.6556v2, McNamara 1207.5860v3, BKM 1210.6900v4, Leclerc math/0209133v3, HMM 0912.2067v2 (HMM not used). What was
  read verbatim, with theorem numbers checked against these TeX files: §1.5 table.
* ≈ 14:20 predictions P33.1–P33.4 recorded (§P) before any computation; ≈ 14:50 P33.5.
* ≈ 14:30–15:00 computations (all mine, all finished unless listed under "Running"): `checks/33_lib.py`, `33_sweep.py`,
  `33_cases.py`, `33_scope.py`, `33_minuscule.py`; logs `checks/33_logs/`. Batch 1 (sweeps) finished; the E_7 part of
  batch 1 was stopped by me (too slow as designed) and replaced by `33_minuscule.py` (batch 2). 29's `29_tri.py` run once
  on D_5 ω_5 with order (2,4,5,1,3) (output in `checks/33_data/`), P33.5 confirmed.
* **State of the write-up (≈ 15:05):** §0 (theorem + scope), §P outcomes, §§1–10 written in this order below. If
  interrupted: the mathematics is complete in §§2–6; only §7's table needs the batch-2 numbers (`33_logs/min_*.log`).
* **Running:** `checks/33_logs/33_batch2.sh` (nohup; `33_minuscule.py` for D_7 ω_7, E_7 ω_7, D_8 ω_8 all orders, D_9 ω_9
  and D_10 ω_10 samples; each under `22_watch.py`, ≤ 3 GB, logs `33_logs/min_*.log`, `33_logs/batch2.out`). Mine.

---

## 0. Summary

**Theorem 33.0.** Let `g` be simply laced of finite type, `ω` minuscule, `ν = ω + ω*` (simple-root coordinates), and `<`
**any** total order on `I` (the alphabet). For a positive root `γ` let `l(γ)` be its good Lyndon word, `L_γ` the self-dual
cuspidal module of the KLR algebra `R(γ)` (Kleshchev–Ram §6), and `l(γ)⟨m⟩` the word in which every letter of `l(γ)` is
repeated `m` times.

**(a) The reduction [proved, modulo KR, BKM, VV and 30 Thm 30.1; §§2–5].** For every order, the triangularity part of
29.A holds. Conjecture 29.A holds for `(g, ω, <)` **if and only if**, for every non-simple positive root `γ` and every
`m ≥ 2` with `mγ ≤ ν`,
  `(U_root)(γ, m)`:  `dim e(l(γ)⟨m⟩) L_γ^{∘m} = (m!)^{ht γ}`  (ungraded dimension of a word space),
equivalently (Lemma 33.7): the only way to write `m·(1,…,1)` as a sum of `m` *pattern vectors* of `L_γ` (§5) is the trivial
one. For `m = 1` the condition always holds (Brundan–Kleshchev–McNamara Lemma 4.5: `κ_{l(γ)} = 1` for every order).
More precisely, for every Kostant partition `π = β_1^{m_1}⋯β_r^{m_r}` the coefficient of `b_π` in `θ^{(a_π)}` is the product
over the blocks of the coefficients of `b_{β_k^{m_k}}` in `θ^{(l(β_k)⟨m_k⟩)}` (Prop. 33.4).

**(b) Proved cases [proved, modulo the same literature].** `(U_root)(γ, m)` holds for all `m` whenever every simple root
occurs in `γ` with coefficient ≤ 2 and at most one with coefficient 2 (Prop. 33.11, a three-line lexicographic argument),
and whenever `L_γ` is homogeneous (more generally: `l(γ)` one-sided extremal, Cor. 33.8). Hence **29.A holds**
  (i) **for every alphabet order** in: every minuscule case of type A; `D_n ω_1` (all `n`); `D_4, D_5, D_6` with any
      minuscule `ω`; `E_6 ω_1, ω_6`. **This covers all six cases of the project — sl_6 ω_3, D_5 ω_5, sl_7 ω_3, D_6 ω_6,
      E_6 ω_1, sl_8 ω_4 — in every alphabet order** (in particular natural, reversed and every order 29 tested);
  (ii) for Kleshchev–Ram's natural order in every minuscule case of types A, D, E_6, E_7 (their cuspidal modules are
      homogeneous, KR Prop. 8.4; for D_n that order is the project's *reversed* alphabet `n < n−1 < ⋯ < 1`, §8(c)).

**(c) Computed [certified computation, §7].** The criterion of (a) holds for every order in `D_7 ω_6, ω_7`, and in all
orders run so far for `E_7 ω_7`, `D_8`, `D_9`, `D_10` spin (§7 table, batch 2); and, beyond what 29.A needs, for every
root and every order of `A_5, A_6, A_7, D_4, D_5, D_6, D_7, E_6` (all `m`, by a peeling certificate). No counterexample.

**(d) Open.** 29.A for general orders in `D_n ω_{n−1}, ω_n` with `n ≥ 8` and in `E_7 ω_7` (not covered by (b); computed
evidence only): Conjecture 33.C (§5). For `E_8` (no minuscule weight; irrelevant to the project) `(f-UT)` is open for
repeated roots with non-homogeneous cuspidals.

**What this means for the brief.** Lemma R29.1 is correct (checked line by line, §2). The referee's (R2) is literally KR
Lemma 5.9 (any order, any finite type). The referee's route through Kleshchev's extremal words is **not** the right
general criterion — `l(γ)` is extremal from neither side for some roots in 8 orders of `D_6`, 30 of `E_6`, 204 of `D_7`,
and Kleshchev's §2 is stated only for untwisted *affine* Cartan matrices — but the unit coefficient holds anyway; the
correct criterion is the pattern-vector condition of Lemma 33.7, an exact equivalence. The coefficients are more than
unit-triangular: `c_{ππ′} = \overline{dim_q e(j_π)L(π′)}/[j_π]!` (graded multiplicities of word spaces, §9).

## P. Predictions, recorded 2026-12-01 ≈ 14:20 (before any computation of cuspidal characters)

Setting: `L_γ` the self-dual cuspidal module of the root `γ` for a total order `<` on `I` (KR §6), `w = l(γ)` its good
Lyndon word with maximal runs `x_1^{a_1}⋯x_b^{a_b}`, `w⟨m⟩ = x_1^{ma_1}⋯x_b^{ma_b}`. "Right-extremal": no word of `L_γ` ends
with `x_k^{a_k+1}x_{k+1}^{a_{k+1}}⋯x_b^{a_b}` (any `k`) and `dim e(w)L_γ = ∏a_k!`; "left-extremal" likewise with prefixes.
(U_root)(γ, m): `dim e(w⟨m⟩) L_γ^{∘m} = ∏_k (m a_k)!` (ungraded).

* **P33.1** Type A, every order: every `L_γ` has all words multiplicity one and no repeated letter, so both extremality
  properties and (U_root) hold for all `m` (this is a proof, not a prediction; the computation is a control).
* **P33.2** KR's natural orders (D_n: in the project's Bourbaki labels the order `n < n−1 < n−2 < ⋯ < 1`, i.e. the
  project's "reversed" alphabet; E_6: the project's natural alphabet): all `L_γ` homogeneous (KR Prop. 8.4), so
  extremal on both sides, (U_root) for all `m`.
* **P33.3** (genuine prediction, low confidence) For other orders in D_4, D_5, D_6, E_6 some cuspidal modules are not
  homogeneous, but `l(γ)` is still extremal from at least one side, and (U_root) holds for every `(γ, m)` with `mγ ≤ ν`
  in the project's cases — because 29 found 29.A true in D_5 ω_5 for three orders and in D_6 ω_6 for the natural order.
* **P33.4** `κ_{l(γ)} = [l(γ)]!` (KR's κ equals the product of the quantum factorials of the runs) for every root and
  every order in D_4–D_6, E_6 (no counterexample expected outside E_8).

**P33.5** (recorded 2026-12-01 ≈ 14:50, before the run) *Independent KLRW-level test on a non-homogeneous order.* 29's
own test `29_tri.py` (Gram series against 26's stored D_5 ω_5 family = canonical basis) with the order `(2,4,5,1,3)`
(non-homogeneous cuspidal for the highest root (1,2,2,1,1), `l = (2,3,5,4,2,3,1)`, right- but not left-extremal):
prediction **all 1630 labels unit-triangular**, the label ↔ class map bijective. (29 tested D_5 ω_5 only in the orders
natural, reversed and (3,1,5,2,4), all three with homogeneous cuspidals.)

### P′. Outcomes

* **P33.1 holds** (`33_logs/sweep_A{5,6,7}_*.log`: every order of A_5, A_6, A_7, every root homogeneous, both-sided extremal,
  peeling certificate, direct counts `m ≤ 3` resp. `2`: 0 exceptions). It is proved in §6.
* **P33.2 holds** (natural/reversed rows of the sweep logs; `E_7` natural and reversed in `33_logs/min_E7_w7_all.log`).
* **P33.3 half right.** Non-homogeneous cuspidals do occur (D_5: 6 of 120 orders, D_6: 102 of 720, E_6: 248 of 720, D_7:
  1162 of 5040), and (U_root) holds in every computed case — but **"extremal from at least one side" is false**: a root
  extremal from neither side occurs in 8 orders of D_6, 30 of E_6, 204 of D_7 (always a root with `2γ ≰ ν` in the
  project's cases, where only `m = 1` is needed). The correct criterion is Lemma 33.7.
* **P33.4 holds**, and is a theorem for all orders (BKM Lemma 4.5, Lemma 33.6): `κ_{l(γ)} = 1`, and good Lyndon words
  never contain two equal adjacent letters in simply-laced types.
* **P33.5 holds** (`33_logs/tri_D5_w5_V2_o24513.log`): `UNIT-TRIANGULARITY D5_w5 V2: {'ok': 1630}; classes reached 1630 of
  1630` — an independent confirmation, at the level of the KLRW algebra and 26's certified family, on an order whose
  highest-root cuspidal is not homogeneous.
