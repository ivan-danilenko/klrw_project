# R31 — Referee report on 31 (quadratic relations of the basic algebra; differential of the cup's minimal resolution)

## RESUME NOTES (keep at the top)

*Started 2026-12-01 ≈ 14:05.* Referee of `31_differential.md`. My files: this report, `checks/R31_*.py`,
`checks/R31_data/`, `checks/R31_logs/`; no large temporaries were needed (`SCRATCH/R31_parts/` not created; SCRATCH =
`/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad`).
Rules: nothing under `klrw/` modified; no git state changes; jobs > 1 GB under `22_watch.py`, one at a time, `--mem-gb ≤ 8`.

* **Done:** read README_FOR_PROVERS, 31 (whole), 26 §§0, 4, 7.1, R26b §§0, 5, 30 §0 (via 31 and 26), all of 31's scripts.
  - 14:15–14:18 checks 1 + 2, all seven cases: `R31_rel.py CASE` (own loader `R31_lib.py`; products = R26b's own chunks
    `SCRATCH/R26b_full/*`, not 31's). Logs `R31_logs/rel_*.log`, data `R31_data/rel_*.json.gz`.
  - 14:22–14:36 Rule G: `R31_ruleg.py` on sl_4 ω_2 (`--exact-all`), D_4 ω_1, sl_5 ω_2 + two controls on sl_4 ω_2.
  - 14:26–14:47 sign normalisations + witnesses `R31_signs.py` (all seven), localisation `R31_sqloc.py` (sl_6 ω_3, D_5 ω_5).
  - 14:30–14:50 diagonal rigidity `R31_diag.py` (sl_4, D_4, sl_5, D_5 ω_1, sl_6 ω_3, D_5 ω_5); rescaling test
    `R31_rescale.py` (sl_4, sl_5, D_4, D_5 ω_1, sl_6 ω_2); Cartan check `R31_cubic.py` + `R31_cartan.py` (sl_4, D_4, sl_5,
    D_5 ω_1, sl_6 ω_2); literature from the TeX sources in `SCRATCH/lit/` (`w1010_clean.tex`, `w1611_clean.tex`).
* **Running:** see the last bullet of this list (kept current).
* **To resume:** every script is restartable with the command in its log's first line; P31.6 =
  `python3 22_watch.py --mem-gb 8 --timeout 14400 --log R31_logs/ruleg_D5_w1.log -- python3 R31_ruleg.py D5_w1 --e1 10 --cap 16 --rounds 8`
  (from `proofs/checks`).
* 15:12 **P31.6 DONE: holds** (`ruleg_D5_w1.log`, run 15:02:57–15:11:46: `dim X = dim G = 1766`, excess 0); §3.4.
  The first P31.6 run (14:35–15:02) was stopped by me in round 0 (fixed `X` per round; `…_v1_stopped_nonincremental.log`).
  sl_6 ω_3 Cartan check: 0 failures. D_5 ω_5 `dim A_3`: Σ 661 612. `R31_rescale.py A5_w3` stopped by me (too slow; no result).
* 15:50 D_5 ω_5 Cartan comparison DONE (0 failures at 2 656 900 pairs). **FINAL: nothing of mine is running; the report is
  complete.**

---------------------------------------------------------------------------------------------------------------------------

## 0. Verdicts

| claim of 31 | verdict |
|---|---|
| Shape rule (Obs. 31.1 / Conj. 31.3 / P31.1(a)) in the seven cases | **confirmed independently** (own analysis of R26b's independently computed products, exact over ℚ; all counts equal 31's) |
| Off-diagonal coefficients `±1` "with the canonical arrows" (P31.1(b)) | **confirmed independently, but only as a normalisation statement**; the invariant content (not stated in 31) is: a rescaling of the arrows making every off-diagonal coefficient `±1` exists and is **unique up to vertex rescaling, one common scalar and signs**; the canonical arrows realise it. With the stored-component arrows the coefficients are `2, ½, 3, …` |
| Laurent ring (P31.1(c), §1.3) | **confirmed independently, stronger**: the monomial factorisation holds at every pair (circuits and diagonal included), so ranks and kernels at every non-zero parameter point are those at 1 rescaled; the homogeneity "argument" of §1.3 rests on a check in sl_4 ω_2 only and is not needed |
| D_5 ω_5 as a **blind** test of P31.1 | **not verifiable and weak**: no record predates the outcome (earliest commit 10:23, an hour after the log); sl_6 ω_3, whose log preceded the prediction, already showed every new shape except (F) with `k = 3` |
| Diagonal coefficients `{±1, ±2, ±½}` (P31.1(e), §1.3) | **weaker than stated**: depends on the order of the 2-cycles; in sorted order sl_6 ω_3 has a 4 and D_5 ω_5 has 3 and 5/2. The 2's are **not** removable by any rescaling keeping the off-diagonal `±1` (answers 31's open question) |
| Lemma 31.2 | **proved** (proof correct; can be shortened) |
| Faithfulness (§1.4, P31.2(b)) and "every type and arrow used" | **confirmed independently** (seven cases) |
| "`d` and `R` determine each other; no subset of the relations can compute `d`" | **weaker than stated / partly wrong**: `d → R` is a computed fact in seven cases, not a proof; the second half does not follow and contradicts 31's own Rule G |
| Rule G, P31.4 on sl_4 ω_2, D_4 ω_1, sl_5 ω_2 | **confirmed independently** (own solver; sl_4 ω_2 with every verdict exact over ℚ; D_4, sl_5 with certified one-sided modular ranks) |
| Rule G linearity (P31.4(a), P31.5) | **confirmed where enumerated** (all pairs, full `GF(2)^bits` in sl_4, D_4; projections otherwise) — an observation, not a proof |
| 31's caveat that the gauge-quotient enumeration "uses linearity" | **unnecessary (in 31's favour)**: that enumeration is exact by gauge invariance, no linearity is needed |
| **P31.6 (Rule G on D_5 ω_1)** | **decided: HOLDS** (own solver, 529 s, 0.8 GB): `dim X = dim G = 1766`, excess 0; every admissible set enumerated is linear (§3.4) |
| Sign normalisations §3.2 / P31.3 | **confirmed independently** in all seven cases (same ranks); explicit verified witnesses produced (CIR+: 12 faces in sl_6 ω_3 and D_5 ω_5; SQ−: 547 / 169 faces); 31's counts of "inconsistent equations" are order-dependent, not invariants |
| Local rigidity of the diagonal relations (P31.7, P31.8) | **confirmed independently and strengthened**: a linear-algebra certificate at every type of six cases shows that **every** same-dimension replacement of a single `D(T)` is detected (31 tested samples) |
| "Diagonal relations not linearly forced" (§3.4) | **confirmed** (and in four more cases), but the wording "by the off-diagonal ones" is inaccurate and the conclusion "a non-linear (rank) problem" is wrong for a single type: `D(T)` is recovered linearly from the other relations and `[q^3]C′` |
| `dim A_3 = [q^3]C′` at every pair (§2.2) | **confirmed independently in all seven cases** (own `C′` from R26b's series code, own `dim A_3`, every pair of types: 2 656 900 pairs in D_5 ω_5; also `[q^1]`, `[q^2]` against the arrows and the 2-path ranks); planted errors detected |
| `B_3 = B_1^3` (five cases) | **confirmed with the author's data only** (script logic checked; no independent 3-path products) |
| Numerical Koszulity of all columns, D_5 ω_5 | **confirmed with the author's data only** (log read; float64 arithmetic but exact in the range used) |
| Literature §3.5 | **quotes accurate**, two imprecisions (the Steinberg category is Higgs-side in Webster's own organisation; (†) vs (†′)); one paraphrase of BLPW is inaccurate (shape (F) cannot occur in a quotient of the cube algebra) |

---------------------------------------------------------------------------------------------------------------------------

## 1. Check 1 — the shape rule and the `±1` coefficients

### 1.1 What I computed [computed; `checks/R31_rel.py`, logs `R31_logs/rel_*.log`, exact over ℚ]

Independent of 31's code: products = the chunks written by R26b's `R26b_full.py --products` (its own product loop through
`alg.py`; arrows = the first stored component of each type pair, "rep arrows"); own loader (`R31_lib.py`), own exact
linear algebra (Fractions). 31's part files were used **only** to read the elements `arrow_json` that define the
normalisation 31 calls "canonical arrows" (every rep arrow is `c_TU · monomial · canonical arrow`; checked over the Laurent
ring for every arrow pair: 0 exceptions in all seven cases).

| | sl_4 ω_2 | sl_5 ω_2 | D_4 ω_1 | D_5 ω_1 | sl_6 ω_2 | sl_6 ω_3 | D_5 ω_5 |
|---|---|---|---|---|---|---|---|
| `dim R` / `Σ dim B_2` | 425 / 555 | 4364 / 4832 | 3565 / 3961 | 22 376 / 23 152 | 30 749 / 31 409 | 91 150 / 89 202 | 161 005 / 145 623 |
| pairs outside {Z, P, C, F} | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| shapes (Z,k)(P,k)(C,k)(F,k) | = 31 | = 31 | = 31 | = 31 | = 31 | = 31 | = 31 |
| off-diag. `|ratios|`, canonical arrows | all 1 (420) | all 1 (4254) | all 1 (3488) | all 1 (21 496) | all 1 (29 328) | all 1 (87 600) | all 1 (148 092) |
| same, rep arrows (stored components) | all 1 | all 1 | 1; 2 (78), ½ (51) | 1; ½, 2, ¼ (744) | 1; 2, ½ (88) | 1; 2, ½ (1454) | 1; 2, ½, 3, ⅓, 5/2 (5512) |
| binomial `σ = +1 / −1` (canonical) | 210/34 | 2238/518 | 1868/452 | 12 734/2722 | 17 054/3506 | 41 836/15 944 | 69 496/28 730 |
| Laurent factorisation fails at | 0 pairs | 0 | 0 | 0 | 0 | 0 | 0 |

"Laurent factorisation": at every pair `(T,V)` (diagonal included) every coefficient of every 2-path product on a basis
key is a single monomial, with exponent `m(path) + n(key)`; hence the matrix at any parameter point is `D_1 M(1) D_2`
(diagonal monomial matrices), and rank, kernel and shape at every non-zero parameter point are those at parameters 1,
rescaled by monomials. Zero paths at 1 are zero over the Laurent ring (0 exceptions). Negative control (a product doubled at
50 random circuit pairs): a coefficient ratio `≠ ±1` is reported at 50/50.

**Verdict on the shape rule:** in all seven cases, `b ∈ {0, 1, k−1, k}` with the four shapes and exactly 31's counts —
confirmed independently. Together with R26b's A2 (`rank = [q^2]C′` with R26b's own series) and my `R31_cartan.py`
(`[q^1]`, `[q^2]` against my data, five cases, §6), "the shape is determined by `C′` up to `q^2`" holds in the seven cases.

### 1.2 How much of "`±1`" is a convention

* With the **stored components** as arrows (equally legitimate arrows: each spans `B_1(T,U)`) the off-diagonal ratios are
  `2, ½, 3, ⅓, 5/2, ¼` at 744 / 5512 places (D_5 ω_1 / D_5 ω_5). So "all coefficients `±1`" is **not** invariant under
  rescaling the arrows; 31 states it only "with the canonical arrows" and does not give an invariant form.
* **Invariant form** [computed, `R31_rescale.py`]: the system "every off-diagonal coefficient ratio has absolute value 1",
  in the unknowns `log|λ_α|`, has rank `#arrows − #types` (sl_4 ω_2 146 = 180 − 34; sl_5 ω_2 983 = 1126 − 143; D_4 ω_1
  824 = 948 − 124; D_5 ω_1 3963 = 4412 − 449; sl_6 ω_2 5205 = 5766 − 561; ranks modulo two large primes, equal to the upper
  bound), against 420 / 4254 / 3488 / 21 496 / 29 328 equations. Its kernel is therefore exactly the obvious one: vertex
  rescalings `α_TU ↦ μ_Tα_TUμ_U^{-1}` (dimension `#types − 1` on a connected quiver) and one common scalar for all arrows.
  Hence: **there is a rescaling of the arrows making every off-diagonal coefficient `±1`; it is unique up to vertex
  rescaling, a common scalar and signs; the canonical arrows are one such choice.** This is a genuine invariant statement
  (thousands of independent multiplicative conditions are satisfied), and it is what 31 should state.
* A consequence 31 missed: vertex rescalings do not change any 2-cycle `α_TUα_UT` and a common scalar multiplies all of them
  by the same factor, so **once the off-diagonal coefficients are `±1`, the 2-cycles are fixed up to signs and one common
  factor, and the ratios in the diagonal relations are invariants**. In particular
  31's open question ("whether an arrow rescaling removes [a diagonal coefficient 2] was not tested", §1.3) has the answer
  **no** [computed]: in D_4 ω_1, D_5 ω_1, sl_6 ω_2 the diagonal fundamental-circuit ratios `2, ½` are inconsistent with the
  off-diagonal `±1` (46 / 300 / 1 inconsistent rows modulo two primes; `R31_logs/rescale_*.log`).
* "Canonical arrows" (26 §4: the first klrw basis braid of degree `1 + o_T − o_U` with non-zero sandwich, multiplied by the
  idempotents; coefficient 1 on that braid) is a well-defined normalisation; I did not re-derive the arrow elements from
  this definition (only used 31's elements).

### 1.3 Was D_5 ω_5 a blind test?

* The earliest record of P31.1 is commit `0d52cd3` (10:23:38); the D_5 ω_5 relation log `31_logs/rel_D5_w5.log` was
  written at 09:24:27 (batch start 09:22:43). No file or commit predates the outcome; "written 09:24–09:25, before its log
  was opened" is the author's word only, and the author's first time stamps (09:31, per 31's own correction) would have
  placed the prediction after the log. The window claimed (≈ 1 minute after a batch that analysed all seven cases) is short
  for a five-part prediction.
* Content: everything in P31.1(a)–(e) was visible in the sl_6 ω_3 log (`rel_A5_w3.log`, finished 09:23:42, before the
  prediction): shapes (P) `k = 4, 5`, (C) `k = 6`, (Z) `k = 2`, (F) `k = 2`, the coefficient sets. The only new shape in
  D_5 ω_5 is (F) with `k = 3` (4 pairs), which (a) allows trivially. 31 §3.1's sentence "including the shapes P with `k = 4,
  5`, C with `k = 6`, F with `k = 3` that do not occur in the finding cases" is literally true (the "finding cases" are
  sl_4, sl_5, D_4) but misleading: three of the four had been seen before the prediction.
* So: D_5 ω_5 is a **new case consistent with the rule**, not a certified blind test. The rule's evidence is the seven
  cases, confirmed here independently.

---------------------------------------------------------------------------------------------------------------------------

## 2. Check 2 — what the resolution uses; faithfulness

[computed; `R31_rel.py` part (4), own code: the stored complexes `26_data/kosz26*_CASE.json[.gz]` read by `R31_lib.Complex`;
components as `c × monomial × rep arrow` (0 exceptions); for every source summand `x` and target `z` two levels lower the
vector `(Σ_y c_xy c_yz)_U` (parameters 1, rep basis of the 2-paths)].

| | sl_4 ω_2 | sl_5 ω_2 | D_4 ω_1 | D_5 ω_1 | sl_6 ω_2 | sl_6 ω_3 | D_5 ω_5 |
|---|---|---|---|---|---|---|---|
| types / arrows occurring | 34/34, 180/180 | 143, 1126 | 124, 948 | 449, 4412 | 561, 5766 | 1120, 13 772 | 1630, 21 354 |
| pairs with `R ≠ 0`, all of `R` spanned by the `d²`-vectors | 340/340 | 3531/3531 | 2976/2976 | 19 281/19 281 | 25 672/25 672 | 72 050/72 050 | 128 512/128 512 |
| `d²`-vectors outside `R(T,V)` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

The arrows occurring in `d` equal 31's arrow list (= the pairs with `[q^1]C′ = 1`; checked against my own `[q^1]C′` in five
cases, §6). Negative control: doubling the components `T → U` at every source of one type puts `d²`-vectors outside `R`
(7 / 13 / 38 / 66 / 41 / 21 / 82 vectors). **Faithfulness confirmed independently in all seven cases.**

**Is "`d` and `R` carry the same information" a proof?** No. `R → d` is Theorem 26.12 (a theorem modulo its literature);
`d → R` is the computed faithfulness, in seven cases, with no argument why it should hold in general (31 does not claim
one, but §§0, 1.4, 4.1 state "determine each other" without the qualifier "in the seven cases"). The further sentences
"no restriction to a sub-quiver or to a subset of the relations can compute `d`" (§1.4) and "There is no smaller part of the
quiver or of the relations that computes `d`" (§4.2) **do not follow**: faithfulness says every relation is *visible* in
`d`, not that it is *needed as input*. 31's own results contradict them up to isomorphism: by Conjecture 31.3 and Rule G,
`C′` mod `q^4` together with the diagonal relations (a subset of `R`, 3–10 % of it) determines `R` up to isomorphism, hence
`d` up to isomorphism.

---------------------------------------------------------------------------------------------------------------------------

## 3. Check 3 — Rule G

### 3.1 Own implementation [`checks/R31_ruleg.py`]

* Bits, admissible sets and the target as in 31 (bits: one per `σ_i`, `i ≥ 1`, of a (P) block and per `c_i`, `i ≥ 1`, of a
  (C) block; target `dim A_3(T,W)` of the true relations, which equals `[q^3]C′` — §6).
* **Gauge group** (what 31 means, made precise and recomputed): arrow sign changes `ε` such that at every type `T`,
  `ε_TU + ε_UT` is constant on each connected component of the matroid of the 2-cycle vectors at `T`; these are exactly the
  sign changes preserving every diagonal relation space `D(T)` (a diagonal sign change preserves a subspace iff the subspace
  splits along it, iff the flipped set is a union of components; the components are read off the supports of the RREF rows,
  which are fundamental circuits). Dimensions: 96 / 481 / 564 / 2215 (sl_4 / D_4 / sl_5 / D_5 ω_1), images on the bits
  62 / 357 / 421 / 1766 — identical to 31's. In every case the kernel of the action on the bits has dimension `#types`:
  the vertex flips (`#types − 1` independent ones on a connected quiver) and the flip of all arrows, as it must be.
* **Exactness of the gauge quotient.** The system with bits `x + G(ε)` is the image of the system with bits `x` under the
  automorphism `α ↦ (−1)^{ε_α}α` of the tensor algebra (the diagonal spaces are preserved by the definition of the gauge).
  So every local admissible set is invariant under translation by the projected gauge `G_p`, and
  `A_TW = G_p + (A_TW ∩ C)` for any complement `C` of `G_p`: **enumerating a complement is exact**. 31 §3.3″ / RESUME NOTES
  says its gauge-quotient mode "uses linearity (a), which is then only checked on the complement" — that caveat is
  unnecessary (in 31's favour).
* **Robust conclusion.** Every equation collected is satisfied by every globally admissible `x`, so
  `G ⊆ X_true ⊆ X(any subset of pairs)`; `dim X = dim G` for the collected equations proves `X_true = G` even if some
  pairs are never enumerated.
* **Ranks.** True rank `r_0` exact over ℚ. Enumeration: batched elimination mod `p = 2^31 − 1`; `rank_p > r_0` ⇒
  inadmissible (certain, `rank_ℚ ≥ rank_p`); `rank_p < r_0` ⇒ second prime, then exact ℚ if needed; `rank_p = r_0` ⇒
  counted admissible (if that were wrong, `X` would only get bigger, which cannot produce a false "`X = G`"). Option
  `--exact-all` re-checks every admissible verdict over ℚ.
* Controls (sl_4 ω_2): corrupting one sign of the true data (targets unchanged) is flagged at 7 pairs ("gauge generator not
  admissible") and leaves excess 1 (`ruleg_A3_w2_control.log`); with the pair-flip gauge only, excess 5 = 62 − 57 is
  reported, reproducing 31's spurious excess of its first version (`ruleg_A3_w2_pairflip.log`).

### 3.2 Results [computed]

| case | bits | dim of the gauge image `G` | dim `X` | excess | pairs; enumeration | log |
|---|---|---|---|---|---|---|
| sl_4 ω_2 | 420 | 62 | **62** | 0 | 504 with bits, full `GF(2)^bits`, every verdict exact over ℚ | `ruleg_A3_w2_exactall.log` |
| D_4 ω_1 | 3488 | 357 | **357** | 0 | 5542, full `GF(2)^bits` (complements ≤ 2^16); no rank fell below `r_0` | `ruleg_D4_w1.log` |
| sl_5 ω_2 | 4254 | 421 | **421** | 0 | 6340 full, 546 on projections of `X` (an incremental rerun, used as a test of the new rounds, gave the same result after 459 of them; its output was not logged) | `ruleg_A4_w2.log` |
| **D_5 ω_1 (P31.6)** | 21 496 | 1766 | **1766** | 0 | 44 532 full, 2121 on projections, 1007 not needed | `ruleg_D5_w1.log` |

**P31.4 confirmed independently in the three cases.** Linearity: at every pair enumerated (sl_4, D_4: every pair, on the
full space of its bits) the admissible set is a linear subspace — so the constraints are GF(2)-linear where tested; this
remains an observation (no reason is given or known why a rank condition should cut out a subspace).

**Floating point in 31.** 31's enumeration used `numpy.linalg.matrix_rank` (SVD). My exact / one-sided-modular reruns give
the same `dim X` in the three cases, so no floating-point error affected 31's results there.

### 3.3 What Rule G says, precisely

The statement holds as "given (i) the shapes, (ii) the canonical normalisation (`|coefficients| = 1`), (iii) the diagonal
relation spaces in that normalisation, and (iv) `[q^3]C′`, the off-diagonal signs are unique up to the diagonal-preserving
arrow-sign gauge". (iii) presupposes the canonical arrows as elements of `A` (2-cycles are KLRW products); 31 says so in
§4.2. "Hence `R` up to isomorphism ... is determined by `C′` up to `q^3` and the 2-cycle relations" (§3.3″, §4.1) is
conditional on Conjecture 31.3 and Rule G and must be labelled so everywhere (it is in §4.1's table, not in §0).

### 3.4 P31.6 — Rule G on D_5 ω_1

**Outcome: P31.6 HOLDS — in D_5 ω_1 the degree-3 numbers determine the off-diagonal signs up to the diagonal-preserving
gauge** [computed; `R31_ruleg.py D5_w1 --e1 10 --cap 16 --rounds 8` under the watchdog, log `R31_logs/ruleg_D5_w1.log`,
529 s, peak 0.80 GB (on a machine with load ≈ 29); data `R31_data/ruleg_D5_w1.json`, `dimA3_D5_w1.json.gz`].

* 21 496 sign bits; 51 084 pairs joined by 3-paths, 47 660 with bits; gauge: 2215-dimensional group of diagonal-preserving
  arrow flips, image `G` of dimension **1766** (= 31's number).
* Pass 1: 44 532 pairs enumerated on the **full** space of their bits (complement of the projected gauge ≤ 2^10): every
  admissible set is a linear subspace; `dim X = 2376`.
* Round 0: the remaining 3128 pairs ordered by the size of the enumeration, each projected onto the *current* `X`
  (incrementally reduced): after 2121 of them (all linear on the projection) `dim X = 1766 = dim G`; the last 1007 pairs
  were not needed.
* 70 473 equations of rank 19 730; every gauge basis vector satisfies every equation; **`dim X = dim G = 1766`, excess 0**.
  By the robust argument of §3.1 this proves `X_true = G` for the data. No rank fell below `r_0` modulo `p`, so every
  "inadmissible" verdict was certain (`rank_ℚ ≥ rank_p > r_0`); "admissible" verdicts can only err towards a larger `X`.
* So P31.6(b) holds exactly; P31.6(a) (linearity) holds at every pair enumerated (44 532 on the full space, 2121 on
  projections), not tested at the 1007 pairs that were not needed.
* Why 31's run failed: memory (a dense Sage matrix built from a dict of ≈ 10^5 equations), and — more importantly for the
  time — a fixed `X` during each round. With an incrementally reduced `X` and an early stop the round takes 30 s.
  My first run (14:35–15:02) used a fixed `X` per round like 31's and was stopped by me in round 0
  (`ruleg_D5_w1_v1_stopped_nonincremental.log`); its pass 1 is identical.

Rule G is therefore confirmed independently in four cases: sl_4 ω_2, D_4 ω_1, sl_5 ω_2, D_5 ω_1 (all multiplicity-two
cases with every colour at most twice); it remains untested globally in a triple-colour case.

---------------------------------------------------------------------------------------------------------------------------

## 4. Check 4 — sign normalisations (§3.2, P31.3)

[computed; `checks/R31_signs.py`, `R31_sqloc.py`; logs `R31_logs/signs_*.log`, `sqloc_*.log`; witnesses in
`R31_data/signs_*.json`]

* **Invariance.** Rescaling an arrow by any non-zero scalar changes the sign of a coefficient exactly as flipping the
  arrow's sign by the sign of the scalar (the absolute values are fixed, §1.2), so "solvable by arrow signs" = "achievable by
  some rescaling of the arrows". 31's normalisation statements are therefore invariant statements. ✔
* **Table of §3.2 reproduced** in all seven cases: SQ−, SQ+, CIR+, KOS solvable / not solvable exactly as 31 says, with the
  same GF(2) ranks (e.g. sl_6 ω_3: 12 122 / 12 122 / 12 290 / 12 652; D_5 ω_5: 18 958 / 18 958 / 19 234 / 19 724).
* **Witnesses** (a set of faces covering every arrow an even number of times with an odd number of "wrong" signs; each
  verified directly): 
  - **CIR+ fails in D_5 ω_5**: 12 circuit faces, all corners whole types (sources 60, 61, 86, 155, 160; e.g. the circuit at
    `(155, 159)` has coefficients `{86: 2, 160: −2, 178: 2, 238: −2}`), 5 wrong signs; listed with states in
    `R31_logs/sqloc_D5_w5.log`. **CIR+ fails in sl_6 ω_3**: 12 faces, 7 wrong signs (`sqloc_A5_w3.log`; this one uses the
    complement types 1010, 1041).
  - **SQ− fails**: smallest witnesses found 547 squares (sl_6 ω_3) and 169 squares (D_5 ω_5) — no cube is a witness
    (10 304 / 16 164 cubes with six square faces, all of even parity), so the obstruction is a larger closed surface of
    squares. Stored in `R31_data/signs_A5_w3.json`, `signs_D5_w5.json` (a longer search over 400 seed balls in D_5 ω_5,
    `signs_D5_w5_SQm_400seeds.log`, found nothing smaller than 169).
  - KOS fails in all seven cases with witnesses of 9–11 faces; SQ+ (where it fails) with 21–454 faces (D_4 ω_1: 31,
    D_5 ω_1: 21, sl_6 ω_2: 23).
* **31's sub-claims**: SQ− restricted to squares with four whole corners is inconsistent and on squares touching a complement
  consistent — confirmed (19 660 / 7080 squares in sl_6 ω_3; 37 666 / 7016 in D_5 ω_5). New: SQ− is already inconsistent on
  whole-corner squares none of whose corners has a run of length 3 (16 396 / 28 014 squares), so the failure does not come
  from the `NH_3` types either.
* **Numbers that are not invariants**: "2189 inconsistent", "4927", "599", "3530", "4812", "10 382" are the numbers of rows
  that reduced to `0 = 1` in one elimination order (mine: 1819, 6209, 263, 3072, 7326, 12 908 in another order). Only
  "solvable / not solvable" and the rank are meaningful; 31 should drop the counts or call them order-dependent.
* "In `B`, squares can be made to anticommute **only when** every colour occurs at most twice" (§3.2) extrapolates from two
  triple-colour cases; it should read "in the seven cases, exactly in the five multiplicity-two ones".

---------------------------------------------------------------------------------------------------------------------------

## 5. Check 5 — diagonal relations

### 5.1 Lemma 31.2, line by line [proved]

* `F(z)` central: `z_c` = sum of the dots of colour `c` is central (dots slide through crossings of different colours and
  through red–black crossings; for equal colours `(x_1 + x_2)ψ = ψ(x_1 + x_2)` follows from the two relations of the brief,
  the `r_c` terms cancel). ✔
* `F(z)α_TU = α_TUα_UTα_TU = α_TUF′(z)` uses `g_Tα_TU = α_TU = α_TUg_U` and centrality. ✔
* Torsion-freeness: the argument is right but longer than needed. `g_TAg_U ⊆ e_sAe_t`, and `e_sAe_t` is free over the dot
  polynomials of `s` (F1), hence over `Λ` (polynomials are free over the colour-symmetric ones); a submodule of a free module
  over a domain is torsion-free. (The "direct summand ⇒ projective ⇒ free" step is correct, since the idempotents commute
  with `Λ`, but unnecessary.) One point to add: `F ↦ F(z)` is injective on `Λ_2`, because every colour occurs in the
  content `ω + ω*` (so the `z_c` are linearly independent). ✔
* The lemma holds verbatim for any central `F, F′ ∈ Λ` (not only degree 2).

### 5.2 Coefficients

* Echelon coefficients of the diagonal relations depend on the order of the 2-cycles. With the middle vertices sorted
  (canonical normalisation): sl_4 ω_2, sl_5 ω_2: 1; D_4 ω_1: 1, 2, ½; D_5 ω_1: 1, 2, ½; sl_6 ω_2: 1, one 2; **sl_6 ω_3: 1, 2,
  ½ and 4; D_5 ω_5: 1, 2, ½, 3, 5/2**. So P31.1(e) "coefficients in `{±1, ±2, ±½}`" holds only in 31's order, and the
  statement "held on D_5 ω_5" is an artefact of that order. Small circuits (size ≤ 4) with ratio 2 exist in sl_6 ω_3
  (`(1,1,2)`: 16, `(1,½,½)`: 8, size 4: 16). Invariance of these coefficients: §1.2.

### 5.3 Local rigidity — confirmed and upgraded to all perturbations [computed; `R31_diag.py`, logs `R31_logs/diag_*.log`]

For a type `T` and an affected pair (`(T,W)`, `W` an out-neighbour, or `(X,T)`), let `Z_W` be the 2-cycle combinations whose
degree-3 rows are consequences of all *other* rows at that pair (31's `Z_W`). For a replacement `D′` of `D(T)` of the same
dimension, the rank at that pair is `rank(other rows) + dim D′ − dim(D′ ∩ Z_W)`. Hence `D′` is undetected iff
`dim(D′ ∩ Z_W) = dim(D(T) ∩ Z_W)` for every affected pair. **Certificate:** if `D(T)` is the sum of those `Z_W` that lie in
`D(T)` (or the intersection of those `Z_W` that contain `D(T)`), every `D′ ≠ D(T)` of the same dimension is detected.

| | sl_4 ω_2 | D_4 ω_1 | sl_5 ω_2 | D_5 ω_1 | sl_6 ω_3 | D_5 ω_5 |
|---|---|---|---|---|---|---|
| types with `D(T) ≠ 0` | 28 | 116 | 133 | 439 | 1100 | 1614 |
| certificate holds | 28 | 116 | 133 | 439 | 1098 + 2 (second form) | 1609 + 5 |
| unperturbed input reported undetected (control) | 28/28 | all | all | all | all | all |
| 31's perturbations (one 2-cycle sign; random space) | 118 + 55 detected | 725 + 230 | 828 + 264 | 3608 + 878 | 10 251 + 2200 | 17 594 + 3228 |
| one 2-cycle times 2 | 118 detected | 725 | 828 | 3608 | 10 251 | 17 594 |
| `D(T) ⊄ Z(T)` ("not linearly forced") | 19 | 66 | 92 | 244 | 905 | 1279 |

So **every** same-dimensional replacement of a single `D(T)` changes some `dim A_3` — in six cases, a statement about all
perturbations, not a sample (31's P31.7/P31.8 tested samples; their counts are reproduced exactly for the sign flips).
(A different dimension is detected already in degree 2.) Simultaneous perturbations at several types remain untested, as
31 says (Question 31.4).

**"Not linearly forced" (§3.4)**: confirmed, but (i) 31's `Z(T)` uses all *other* relations, including the diagonal
relations of the neighbouring types, so "not forced by the off-diagonal ones" understates what was computed; (ii) the
conclusion "Determining `D(T)` from the numbers would therefore be a non-linear (rank) problem" is wrong for a single type:
`dim(D(T) ∩ Z_W)` is read off from `[q^3]C′` and the other relations, and by the certificate `D(T) = Σ{Z_W : dim(D(T) ∩ Z_W) =
dim Z_W}` (or the corresponding intersection) — a **linear** recovery of `D(T)` from everything else. The global problem
(all `D(T)` unknown at once) is still open.

### 5.4 Not checked

`B_2(T,T) = Λ_2g_T` counts (§1.3), the run-symmetric dot elements in the span of the 2-cycles (P31.1(d)), and the weight
vectors `w_TU = w_UT` (follows from Lemma 31.2): not recomputed (they need the dot elements in klrw's key format).

---------------------------------------------------------------------------------------------------------------------------

## 6. Check 6 — Koszulity checks (§2)

* **`dim A_3 = [q^3]C′` at every pair** [computed; `R31_cubic.py` (own `dim A_3`, exact over ℚ, own relations) +
  `R31_cartan.py` (`C′` to `q^3` from R26b's series code `R26b_comb.py`, all pairs of types)]: sl_4 ω_2 (1156 pairs), D_4 ω_1
  (15 376), sl_5 ω_2 (20 449), D_5 ω_1 (201 601), sl_6 ω_2 (314 721): `[q^0] = δ`, no negative powers, `{[q^1] = 1}` = the
  arrow pairs, `[q^2]` = rank of the 2-paths, `[q^3]` = `dim A_3`, and `[q^3] = 0` wherever there is no 3-path — **0
  failures**; sums `Σ[q^3]` 1188 / 11 636 / 14 350 / 85 364 / 118 338 = 31's. **sl_6 ω_3** (1 254 400 pairs, complements
  included): 0 failures, `Σ[q^3]` = 381 282 = 31's. **D_5 ω_5** (2 656 900 pairs; 491 348 joined by 3-paths, 4 408 108
  3-paths): 0 failures, `Σ[q^3]` = 661 612 = 31's (`cartan_D5_w5.log`, 33 min, 0.59 GB). Control (`cartan_A3_w2_control.log`):
  one `dim A_3` and one rank perturbed by 1 → both reported.
* §2.3, first bullet: "its relation space in degree 3 has the size of `RV + VR`" is established only where `B_3 = B_1^3` is
  known (five cases); in sl_6 ω_3 and D_5 ω_5 what is established is `dim A_3 = dim B_3` (generated and no cubic relation,
  or neither — as §2.2 itself says correctly).
* 31's own script `31_cubic.py` computes `C′` in float64 (`np.rint` of integer products, exact in range) and `dim A_3` with
  exact ranks — what it claims.
* **`B_3 = B_1^3`** (`31_gen3.py`): the script multiplies `α_TU` by the stored product `α_UVα_VW` (at parameters 1) and
  compares ranks with `[q^3]C′`; the logic "rank at 1 ≤ generic rank ≤ `[q^3]C′`" is right, and the reasoning of §2.2 (either
  generated and no cubic relation, or both fail by the same amount) is right. Not recomputed (no independent 3-path
  products) — **confirmed with the author's data only** (logs `gen3_*.log` show `rank = [q^3]C′` at all pairs in the five
  cases).
* **Numerical Koszulity, D_5 ω_5** (`26_numkoszul.py`, log `numkoszul_D5_w5.log`): the log says 0 negative coefficients up
  to `t^22`, top degree 20, total 25 436 072 — as 31 states. The script works in float64 with integer data; the final
  entries are ≤ 2.6·10^7 (all non-negative, sum 25 436 072) and the partial sums of the matrix products are bounded by
  `1630 · max|[q^j]C′| · 2.6·10^7`, which is below `2^53` (exact arithmetic) as long as the Cartan coefficients stay below
  ≈ 2·10^5 — very likely, not checked. Not recomputed with an independent `C′`.
* §2.3's statements (necessary, not sufficient; Koszulity open) are correctly labelled.

---------------------------------------------------------------------------------------------------------------------------

## 7. Check 7 — literature [lit; read in the TeX sources `SCRATCH/lit/w1010_clean.tex` (BLPW, arXiv:1010.2001) and
`SCRATCH/lit/w1611_clean.tex` (Webster, arXiv:1611.06541); no web request was made]

* **BLPW 1010.2001**, §"Quiver description of weight modules": `Q_n` = tensor product of `n` copies of the two-vertex
  quiver algebra = path algebra of the `n`-cube quiver modulo "the two paths `α → β → γ` and `α → β′ → γ` are equal"; the
  centre is polynomial in `θ_i = Σ_α θ_{α,i}` (2-cycles); `A(QPA) = (e Q̂ e)/⟨e_ξ e⟩ + ⟨θ(x)e⟩` (Thm `alg=comb`); in the
  proof before Lemma `Akoszul`: "making length one paths self-dual up to a sign that makes the commutation relations around
  each square in the cube quiver dual on the two sides". **31's quotations are accurate.**
  - Inaccurate paraphrase (31 §3.5): "only shapes (Z), (P) with `k = 2` and (F) occur off the diagonal". In a quotient of
    the cube algebra two length-2 paths between the same vertices are equal, so `b ≤ 1` and **(F) cannot occur**; and (P)
    with `k = 1` does occur (a path whose partner passes through a vertex removed by the idempotent `e`). This is 31's
    reading, not BLPW's statement.
  - "(here: `sl_{n+1}` ω_1)" is the project's identification of the hypertoric case, not in BLPW; label it so.
* **Webster 1611.06541**: `th:Steinberg` (equivalences `A_{I′} ≅ St_{I′}` sending `μ` to Euler classes, walls and `ψ` to
  fundamental classes) and `thm:Koszul-duality` read. Two imprecisions in 31 §3.5: (i) in Webster's own organisation
  (end of the introduction) the **Steinberg category is the Higgs-side** presentation and the extended BFN category the
  Coulomb-side one (`main-iso` matches them); 31 puts both on the Coulomb side. (ii) `thm:Koszul-duality` has two halves:
  under (†′) the graded category is *equivalent to the principal block* of `Õ_g^!`; under (†) its *Koszul dual is equivalent
  to* `Õ_g^!`; 31 merges them ("identifies ... with the principal block ... under (†)"). Neither affects 31's conclusion
  that no quiver-and-relations presentation of `B` or `B^!` is given there; that negative statement is consistent with what
  I read (I did not search the whole paper for one).

---------------------------------------------------------------------------------------------------------------------------

## 8. Check 8 — wording: where 31 says more than was computed

| place | says | should say |
|---|---|---|
| §0 bullet 1, §3.1, §5 | "survived a blind test" (D_5 ω_5) | "holds in a seventh case analysed in the same batch; the prediction's time is reconstructed and not documented before the outcome" |
| §3.1 | "including the shapes P with `k = 4, 5`, C with `k = 6`, F with `k = 3` that do not occur in the finding cases" | add "(all but F with `k = 3` had been seen in sl_6 ω_3 before the prediction)" |
| §0, §1.2, §3.1, §5 | "every coefficient is `±1` with the canonical arrows" | add the invariant form (§1.2 of this report): "there is a normalisation of the arrows, unique up to vertex rescaling, one common scalar and signs, in which every off-diagonal coefficient is `±1`; the canonical arrows are one" |
| §1.2 | "the off-diagonal part of `R` is determined by `C′` (up to `q^2`) together with one sign per binomial…" | "… together with the normalisation above and one sign per …" |
| §1.3, P31.1(e) | "echelon … coefficients `±1, ±2, ±1/2`" | "in the order used; in sorted order also 4 (sl_6 ω_3), 3 and 5/2 (D_5 ω_5); these are invariants once the off-diagonal coefficients are `±1` (no rescaling removes them)" |
| §1.3 | "whether an arrow rescaling removes it was not tested" | "it does not (R31 §1.2)" |
| §1.3 Parameters | "follows from the same homogeneity argument" (argument uses a check in sl_4 ω_2 only) | "checked directly at every pair in all seven cases (R31 §1.1)" |
| §1.2 duality sentence | "(Z) ↔ `k = 1` (P), (P) ↔ (C), (F) ↔ (Z)" | "(Z) `k = 1` ↔ (P) `k = 1`; (Z) `k ≥ 2` ↔ (F); (P) `k = 2` ↔ (P) `k = 2`; (P) `k ≥ 3` ↔ (C)" |
| §0, §1.4, §4.1 | "`d` and `R` determine each other" | "… in the seven cases (`R → d`: Theorem 26.12; `d → R`: computed)" |
| §1.4, §4.2 | "no restriction to a sub-quiver or to a subset of the relations can compute `d`" / "There is no smaller part … that computes `d`" | delete; replace by "every relation is visible in `d`" (by Conj. 31.3 + Rule G a subset of `R` and `C′` determine `d` up to isomorphism) |
| §3.2 | "2189 inconsistent", "599 inconsistent equations", etc. | drop the counts (order-dependent) or say "e.g. 2189 rows reduce to `0 = 1` in one elimination order" |
| §3.2 | "squares can be made to anticommute only when every colour occurs at most twice" | "in the seven cases, exactly in the five where every colour occurs at most twice" |
| §3.3 | "every such set found is a linear subspace (so the constraints are GF(2)-linear …)" | "… (an observation at every pair enumerated; no reason known)" |
| RESUME NOTES, §3.3″ | gauge-quotient mode "uses linearity (a)" | "is exact by gauge invariance" (in 31's favour) |
| §3.3″ Rule G statement, §0 bullet 2 | "the off-diagonal signs … are the unique solution, up to gauge, …" (stated as Rule G) | keep, but state the inputs (shapes, normalisation, diagonal spaces in that normalisation, `[q^3]C′`) and label every "hence `R` / `d` is determined by `C′` mod `q^4` and the 2-cycle relations" as conditional on Conj. 31.3 + Rule G |
| §0, §3.4 | "every single perturbation of them is detected" (P31.7/8 sampled) | now true for all same-dimension replacements of one `D(T)` in six cases (R31 §5.3) — cite the certificate, not the samples |
| §3.4 | "not linearly forced by the off-diagonal ones … Determining `D(T)` from the numbers would therefore be a non-linear (rank) problem" | "not forced by all other relations in degree 3; but, given all other relations, `D(T)` is recovered linearly from `[q^3]C′` (R31 §5.3); the simultaneous problem is open" |
| §3.5 | Steinberg category on the Coulomb side; (†)/(†′) merged; "(F) occurs" in the hypertoric case | see §7 |
| §2.3 | "in all seven cases … its relation space in degree 3 has the size of `RV + VR`" | "… `dim A_3 = dim B_3` at every pair; the relation space equals `RV + VR` where `B_3 = B_1^3` is known (five cases)" |
---------------------------------------------------------------------------------------------------------------------------

## Errors, ranked

1. **(Overclaim, conclusions)** "`d` and `R` determine each other; no subset of the relations / no smaller part computes
   `d`" (§§0, 1.4, 4.1, 4.2): the second half does not follow from faithfulness and is contradicted (up to isomorphism) by
   31's own Conjecture 31.3 + Rule G; the first half is computed, not proved.
2. **(Status of evidence)** The "blind test" on D_5 ω_5 is undocumented (no record before the outcome; time stamps
   reconstructed) and weak in content (sl_6 ω_3 already showed the new shapes). The shape rule itself is confirmed.
3. **(Missing invariant form)** "`±1` with the canonical arrows" is normalisation-dependent; the invariant statement (unique
   normalisation up to vertex rescaling, a common scalar and signs) is true and should replace it. With it, 31's open question on the
   diagonal 2's is answered (they are intrinsic).
4. **(Wrong statement of a prediction's outcome)** P31.1(e) "echelon coefficients in `{±1, ±2, ±½}`" is order-dependent and
   fails for sorted order in sl_6 ω_3 (4) and D_5 ω_5 (3, 5/2); "held on D_5 ω_5" is an artefact.
5. **(Wrong conclusion)** §3.4 "a non-linear (rank) problem": for a single type the recovery is linear (§5.3).
6. **(Imprecise)** order-dependent counts of inconsistent equations (§3.2); the duality dictionary of shapes (§1.2); the
   BLPW paraphrase "(F) occurs" and the two Webster imprecisions (§3.5); extrapolations "only when every colour occurs at
   most twice".
7. **(In 31's favour)** the gauge-quotient enumeration does not use linearity; local rigidity holds for all perturbations
   of a single `D(T)`, not only for the sampled ones; the Laurent statement holds at every pair, not only for binomials.

No computed number of 31 that I rechecked was wrong.

## Repair list for 31

* R1. §§0, 1.4, 4.1, 4.2: replace "determine each other … no subset/sub-quiver can compute `d`" by "`R → d` (Thm 26.12),
  `d → R` (computed in the seven cases: every relation is visible in `d`)"; delete "There is no smaller part … that computes
  `d`".
* R2. RESUME NOTES, §§0, 3.1, 5: "blind test" → "seventh case, analysed in the same batch; prediction time reconstructed
  after the fact; sl_6 ω_3 (seen) already had P `k = 4, 5`, C `k = 6`, Z/F `k = 2`". Correct §3.1's "do not occur in the
  finding cases" sentence accordingly.
* R3. §§0, 1.2, 3.1, Conj. 31.3: add the invariant form of `±1` (R31 §1.2) and cite `R31_rescale.py`; §1.3: replace "whether
  an arrow rescaling removes it was not tested" by the answer (no; the 2's are invariants of the `±1` normalisation).
* R4. P31.1(e) and §1.3: state that the echelon coefficient set depends on the order; record 4 (sl_6 ω_3) and 3, 5/2
  (D_5 ω_5) in sorted order; mark the outcome of P31.1(e) "held in the order used; not an invariant".
* R5. §1.3 Parameters: replace the homogeneity argument by the direct check (factorisation at every pair, R31 §1.1).
* R6. §1.2: correct the duality dictionary of the shapes.
* R7. §3.2: drop or qualify the counts of inconsistent equations; add the witnesses (R31 §4: CIR+ 12 faces in sl_6 ω_3 and
  D_5 ω_5; SQ− 547 / 169 squares, files `R31_data/signs_*.json`) and that SQ− fails already without complements and without
  `NH_3` types; replace "only when every colour occurs at most twice" by the case statement.
* R8. §3.3: label linearity as an observation; RESUME NOTES / §3.3″: the gauge-quotient mode is exact (gauge invariance),
  drop "uses linearity".
* R9. §3.3″ / §4.1: state Rule G's inputs precisely (R31 §3.3) and label every consequence for `R` / `d` as conditional on
  Conjecture 31.3 and Rule G.
* R10. §3.4: replace "every single perturbation is detected" (sampled) by the certificate statement (all same-dimension
  replacements of one `D(T)`, six cases, R31 §5.3); replace "not linearly forced by the off-diagonal ones … non-linear
  problem" by R31 §5.3's formulation.
* R11. §3.5: Steinberg category = Higgs side (Webster's organisation); separate (†′) (equivalence with the principal block)
  and (†) (Koszul dual); BLPW: (F) does not occur, (P) with `k = 1` can; "(here: sl_{n+1} ω_1)" is the project's
  identification.
* R12. P31.6: replace "not decided" by "held (R31 §3.4: `dim X = dim G = 1766`, excess 0; linearity at every pair enumerated)" in RESUME NOTES, §0, §3.3″, §4.1, §5; Rule G then rests on four cases, all with every colour at most twice. The remark on the cost of Rule G (§§3.3″, 4.2: "slower than the products it replaces") is implementation-dependent: with the gauge quotient from the start and incremental rounds, sl_5 ω_2 takes 28 s (its products 42 s, 26 §4) and D_5 ω_1 529 s on a loaded machine (products 210 s).
* R13. Lemma 31.2: optional shortening (submodule of a free module over a domain), add "the `z_c` are linearly independent
  because every colour occurs".

## What I verified independently, what I could not check; scripts and logs

**Independent** (own code; R26b's independently computed products; klrw's products themselves are trusted, as for every
referee): shapes, coefficients, Laurent structure, faithfulness, types/arrows used (seven cases); Rule G (four cases:
sl_4 ω_2, D_4 ω_1, sl_5 ω_2 and — new, P31.6 — D_5 ω_1); sign normalisations with witnesses (seven); diagonal rigidity and
"not forced" (six); uniqueness of the `±1` normalisation (five) and invariance of the diagonal 2's (three);
`dim A_3 = [q^3]C′` with own `C′` at every pair of types (seven); Lemma 31.2 (by hand); literature quotes
(TeX sources).

**With the author's data only:** `B_3 = B_1^3` (five cases); numerical Koszulity of D_5 ω_5; the arrow elements defining the
canonical normalisation (taken from 31's part files, not re-derived from 26 §4's definition).

**Not checked:** `B_2(T,T) = Λ_2g_T` counts; P31.1(d) (run-symmetric dots in the span of the 2-cycles); behaviour under `⋆`
and diagram automorphisms (31 did not do it either); Question 31.4; any threshold case.

**Scripts** (`proofs/checks/`): `R31_lib.py` (loaders, exact linear algebra, GF(2)), `R31_rel.py` (checks 1, 2),
`R31_ruleg.py` (check 3), `R31_signs.py`, `R31_sqloc.py` (check 4), `R31_diag.py` (check 5), `R31_rescale.py` (§1.2),
`R31_cubic.py`, `R31_cartan.py` (check 6). **Logs** `R31_logs/`: `rel_*`, `ruleg_*` (incl. `_exactall`, `_control`,
`_pairflip`; stopped by me: `ruleg_D4_w1_exactall_v1_stopped_slow.log` (exact-all D_4 run, too slow),
`ruleg_D5_w1_v1_stopped_nonincremental.log` (first P31.6 run, fixed `X` per round)), `signs_*`, `sqloc_*`, `diag_*`,
`rescale_*` (`rescale_A5_w3_stopped_slow.log`: stopped by me, no result), `cubic_D5_w5.log`, `cartan_*` (incl.
`cartan_A3_w2_control.log`: planted errors detected). **Data** `R31_data/`: `rel_*.json.gz` (relations in the canonical normalisation),
`dimA3_*.json.gz`, `ruleg_*.json`, `signs_*.json` (witnesses), `diag_*.json`.

**Rules:** no file outside `R31_*` was edited; nothing under `klrw/`; no git command that changes state; no process of
another agent was touched (I stopped only my own jobs, named above); at most one job of mine above 1 GB at a time (the
P31.6 runs, ≤ 1.1 GB, under the watchdog); my other jobs that overlapped with them stayed below 0.5 GB. One job of mine ran
without the watchdog and came close to the threshold: the stopped exact-all D_4 Rule-G run (14:22–14:29, 0.91 GB). Several
small jobs of mine ran in parallel on a machine with load ≈ 29 (14 cores); none was above 0.5 GB.
