# 32 — The diagonal quadratic relations of the basic algebra (relations among the 2-cycles at a type)

## RESUME NOTES (keep at the top; saved after every finished stage)

*Started 2026-12-01 (resumed after a network cut during the reading phase; nothing was on disk before this file).*
* **Done:** reading (README_FOR_PROVERS; 31 whole file; 26 §§0, 1.1–1.2, 4, 7.1, 12′; STATUS rows 26, 30, 31; scripts
  `31_rel.py`, `26_koszul4.py`, `23_laur.py`, `alg.py`, `26_koszul.nh_idempotent`).
* **Data (read-only, not mine):** product pickles of all 2-paths over the Laurent ring in
  `SCRATCH/31_parts/{A3_w2,A4_w2,A5_w2,D5_w1}_part_*` and `SCRATCH/koszul4_parts/{D4_w1_part_*_of_2,A5_w3,D5_w5}`,
  SCRATCH = `/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad`.
  Loader: `31_rel.load_parts`. Element keys: `((braid word, right state implicit), dot exponent tuple at the LEFT state)`,
  dot variables `x_c_i` = the i-th strand of colour `c` from the left (klrw `index_among_same_color`).
* **Stage 1 (first part) done, 14:09 (file times):** `checks/32_cycles.py CASE` run on A3_w2, D4_w1, A4_w2 (seconds each; output
  `checks/32_data/cycles_CASE.json`). Findings (whole types): rank of the 2-cycles = `#runs + #{double cosets with δ = 2}` at
  every type; the braid terms of the 2-cycles lie exactly in the `δ = 2` double cosets, each of which contributes a single klrw
  basis braid; those cosets are exchanges of two singleton strands of one colour, or simultaneous exchanges of two colours.
  Arrows lie in one double coset each; split / neutral moves give pure-dot 2-cycles, merges give braid parts
  (`checks/32_moves.py`, logs `32_logs/moves_{A3_w2,D4_w1,A4_w2}.log`).
* **Tool:** `checks/32_loc.py` = localized polynomial representation (01 Def. A.2, right action), operators
  `{substitution: rational function}`; validated: operator(product) = composite of the arrow operators for 300 random 2-paths
  of sl_4 ω_2 (parameters kept) and 300 of D_4 ω_1 (parameters 1), 0 mismatches, control (2× product) detected 46/46, 44/44
  (`checks/32_check_loc.py`, log `32_logs/check_loc_A3_w2.log`; the D_4 ω_1 run was with the same code from the scratchpad).
* **Localization rule found (14:10–14:23, file times of `32_data/locrule_*`)** on sl_4 ω_2 (all parameters kept), D_4 ω_1, sl_5 ω_2 (parameters 1):
  `checks/32_locrule.py CASE`, data `32_data/locrule_CASE.json`; exact with `κ = 1` for every arrow without a same-colour
  inversion (176 + 4 zero / 180; 909 + 15 / 948; 1106 + 4 / 1126); the 24 / 16 failures in D_4 ω_1 / sl_5 ω_2 are exactly the
  arrows with a same-colour inversion; at their run-free end another state of the class of `U` removes the inversion and the
  rule holds with `κ = −1` (`SCRATCH/32_parts/t_alt.py`); identity components have the rank of the 2-cycles at every type.
* **Predictions P32.1–P32.3 recorded at 14:29**, P32.4 at about 14:35, P32.3′ at 14:46 (section PREDICTIONS below).
* **Written (§§1–4):** Lemma 32.0, 32.1, 32.2, 32.A–C, **Prop. 32.4 (localization rule, proved for inversion-free moves)**,
  Cor. 32.5–32.6, Findings 32.3 (canonical arrow = push–pull `Φ_{TU}`), 32.7, Rule 32.8, the coefficient-2 example.
* **Outcomes (all in §5):** P32.1 and P32.2 held on D_5 ω_1, sl_6 ω_2 (all) and on 150-type samples of sl_6 ω_3, D_5 ω_5;
  P32.3 failed (two-inversion arrows) → P32.3′, which held on sl_6 ω_2 and the sl_6 ω_3 sample but failed on D_5 ω_5 (18 of
  513); P32.4(a) held on D_5 ω_1, sl_6 ω_2 (all) and both samples. Side question (i) (`32_rescale.py`): no normalization makes
  all relations ±1 in D_4 ω_1 (agrees with R31 §1.2). Coordinator's message on R31 (about 15:31) handled in §6(iv) and §0.
* **State at hand-back (about 15:45):** write-up complete (§§0–7). Still running then: `sh checks/32_batch_phi_triple.sh`, at
  its first part `32_phirule.py A5_w3 --nocycle` (all 11 526 arrows between whole types of sl_6 ω_3; log
  `32_logs/phirule_A5_w3.log`; small memory; pid 87430 under watchdog 87428). Its second part (full D5_w5, hours) will not
  run: I stopped the batch shell itself at 15:41 (the running A5_w3 job was not touched); the D_5 ω_5 sample result stands. The A5_w3 run finished at about 15:57 (after the
  hand-back): P32.4(a) holds for all 11 526 arrows between whole types of sl_6 ω_3 (648 with inversions); entered in §5.
  **Nothing of mine is running now.**
* **To resume / extend:** every test is rerunnable from `checks/32_*.py` (usage lines in the docstrings); the product pickles
  are read-only inputs (regenerable, see 31's RESUME NOTES). Natural next steps: a selection rule for the coset of the
  arrows to complement types (§4, exploratory), a proof of P32.2 (injectivity of the identity component).
* My own temporary files: `SCRATCH/32_parts/` (exploration scripts only; everything cited is either stored under `checks/32_*`
  or named as a scratch script).

## PREDICTIONS (P32.1–P32.3 recorded 2026-12-01 between 14:28:38 and 14:29:09 — `date` calls just before and just after — i.e. before the first test run started at 14:29:12, and before any script of this front was run on D_5 ω_1, sl_6 ω_2, sl_6 ω_3, D_5 ω_5;
found on sl_4 ω_2, D_4 ω_1, sl_5 ω_2 only; at that time `32_data/` held only `cycles_*` and `locrule_*` of those three cases)

Notation. `T, U` whole types joined by an arrow, `s_T, s_U` the stored states. The **move** is the unique double coset `D`
of colour-preserving bijections `s_T → s_U` with `δ(D) = 1`; `d` its run-minimal representative; `K` the pieces (strands of a
`T`-run going to one `U`-run). `E_{TU} = Π_{p<q, d(p)>d(q), different colours} Q_{s_p s_q}(y_p, y_q)`;
`e^T_K = Π (y_p − y_q)` over `p < q` in one `T`-run and different pieces; `e^U_K = Π (y_p − y_q)` over pairs in one `U`-run,
different pieces, `d(p) < d(q)`; `π^T_*(h) = Σ_{w ∈ S_T/S_K} w(h / e^T_K)`. **Localization rule (LR):** the identity component of
the operator of `α_{TU}α_{UT}` on run-symmetric polynomials of `s_T` (01 Def. A.2, right action) is
`κ_{TU} · Π r · π^T_*(E_{TU} / e^U_K)` (one `r_c` per pair counted in `e^T_K` and in `e^U_K`).

* **P32.1** (a) For every arrow pair of whole types there is exactly one double coset with `δ = 1` and none with `δ ≤ 0`.
  (b) For every arrow pair of whole types whose `d` has no same-colour inversion, LR holds with `κ_{TU} = 1` at parameters 1.
* **P32.2** At every whole type `T` all of whose neighbours are whole, the identity components of the 2-cycles at `T` have the
  same rank as the 2-cycles; hence `D(T)` = the kernel of `U ↦` (identity component of `α_{TU}α_{UT}`).
* **P32.3** For every arrow pair of whole types whose `d` has a same-colour inversion and for which the class of `U` contains a
  whole state `s′` with an inversion-free move from `s_T`, LR with `s′` in place of `s_U` holds with `κ_{TU} = −1`.
* No prediction is made for complement types, or for arrows to or from them.
* **P32.4 (recorded 2026-12-01 at about 14:35 (`date` printed 14:35:51 right after writing it), before `32_phirule.py` was run on any test case; found on sl_4 ω_2 and D_4 ω_1, where it
  holds for all 180 / 948 arrows).** Let `Φ_{TU} = g_T ψ_d ψ_{w^U} g_U`, with `d` as above (reduced word by bubble sort) and `w^U`
  the bijection that reverses, inside every run of `s_U`, the order of the blocks of strands coming from the different runs of
  `s_T` (bubble-sort word). For every arrow pair of whole types in sl_5 ω_2, D_5 ω_1, sl_6 ω_2, sl_6 ω_3, D_5 ω_5:
  (a) the stored canonical arrow `α_{TU}` equals `Φ_{TU}` (as an element of `A`, tested as operators on run-symmetric
  polynomials, which is faithful); (b) hence every 2-cycle between whole types equals `Φ_{TU}Φ_{UT}`, inversion arrows included.
* **P32.3′ (recorded 14:46, after the D_5 ω_1 outcome of P32.3 and before any inversion-arrow analysis of sl_6 ω_2, sl_6 ω_3,
  D_5 ω_5; found on D_4 ω_1, sl_5 ω_2, D_5 ω_1 — in D_5 ω_1 it was read off the failures of P32.3, so D_5 ω_1 is not a test of
  it):** in P32.3 the constant is `κ_{TU} = (−1)^{ncc}`, `ncc` = the number of same-colour inversions of `d` for the stored
  states (so P32.3 is the case `ncc = 1`).

## 0. Summary

* **Answer: yes — for whole types whose neighbours are whole, the diagonal relations have a rule, and it survived blind tests.**
  The 2-cycles are explicit elements built from the states alone:
  1. *Arrows.* For whole `T, U` joined by an arrow there is exactly one double coset of bijections `s_T → s_U` with `δ = 1`
     (Lemma 32.1, proved); with `d` its run-minimal representative and `w^U` the reversal of the blocks inside the runs of
     `s_U`, the canonical arrow **is** the push–pull element `Φ_{TU} = g_Tψ_dψ_{w^U}g_U` (up to a non-zero scalar this is
     proved — Lemma 32.2 + `dim Hom¹ = 1` + non-vanishing — for moves without same-colour inversions; the scalar is 1 for
     all arrows of sl_4 ω_2, D_4 ω_1, sl_5 ω_2, and blind for all arrows of D_5 ω_1, sl_6 ω_2 and for the sampled arrows of
     sl_6 ω_3, D_5 ω_5, P32.4).
  2. *Localization rule (Prop. 32.4, proved for inversion-free moves).* On run-symmetric polynomials of `s_T` the 2-cycle
     acts by an explicit push–pull operator; its identity component is
     **`Id(α_{TU}α_{UT}) = r^{f_T+f_U} · π^T_*( E_{TU} / e^U_K )`** — the Gysin push-forward to the runs of `s_T` of the
     product `E_{TU}` of the bigons crossed by the move, divided by the Euler class of the merge into the runs of `s_U`.
     Special cases: split and neutral moves give pure dots (`π^T_*(E)`; one strand leaving a run of length `k`:
     `(Πt_i)e_1(R) + Σ_i t′_iz_iΠ_{l≠i}t_l`, Cor. 32.5); merges give poles `1/(y_a − y_b)`, i.e. braid parts in the exchange
     cosets (Cor. 32.6).
  3. *Diagonal relations (Rule 32.8).* `D(T)` = the linear relations among these operators; in all computed types the
     identity components already suffice (P32.2), so `D(T)` is the kernel of a list of rational functions written down from
     the states. This explains 31's observations: the run-symmetric dots in the span, braid parts only from merges with
     `δ = 2` exchange cosets, zero 2-cycles, and — in the example worked out, §4 — a circuit coefficient 2 (an exchange's
     antisymmetric dot `y_a − y_b` in a basis containing `y_a` and `y_a + y_b`). (31's echelon-coefficient set is
     order-dependent, R31 §5.2; circuit ratios are invariants once the off-diagonal coefficients are `±1`, R31 §1.2.)
* **Relation to the referee's report on 31 (§6(iv)).** R31 shows that a single `D(T)` is recovered *linearly* from all other
  relations and `[q³]C′`; Rule 32.8 instead computes `D(T)` from the states alone (covered types). They are complementary, but
  combining them does not close the gap: every type not covered by the rule has an uncovered neighbour (sl_6 ω_3, D_5 ω_5).
  R31's rescaling result confirms side question (i).
* **Tests (§5).** Found on sl_4 ω_2 (all parameters kept), D_4 ω_1, sl_5 ω_2. Blind, all arrows and types: **D_5 ω_1** (4412
  arrows, 449 types) and **sl_6 ω_2** (5766, 561) — LR exact with scalar 1 on every inversion-free arrow, identity components of
  full rank at every type, canonical arrow = `Φ_{TU}` for every arrow. Triple-colour cases, blind on random samples of 150
  whole types each (1678 resp. 1947 arrows to whole neighbours; NH_3 runs and two new kinds of exchange coset included):
  **sl_6 ω_3** — LR exact with scalar 1 on all 1580 inversion-free arrows, identity components of full rank at all 150 types;
  **D_5 ω_5** — the same on all 1801 inversion-free arrows and 150 types; canonical arrow = `Φ_{TU}` on all 1678 resp. 1947
  sampled arrows.
* **What failed.** P32.3 (sign `−1` for inversion arrows via another state of `U`) failed for the arrows with two inversions;
  the corrected P32.3′ (`(−1)^{ncc}`) held blind on sl_6 ω_2 and on the sl_6 ω_3 sample but **failed on D_5 ω_5** (2 of 69 in the
  sample; 18 of 513 among all its inversion arrows with an alternative state) — so there is no sign rule of that form; the constant exists (it is `±1` in every case seen) but is not
  predicted. Prop. 32.4's formula is false for moves with same-colour
  inversions (24/948, 16/1126, 138/4412, 116/5766 arrows in D_4 ω_1, sl_5 ω_2, D_5 ω_1, sl_6 ω_2: 1.4–3.1 %; 146/1947 =
  7.5 % in the D_5 ω_5 sample); there the algorithmic form `c_{TU} = Φ_{TU}Φ_{UT}` is available (equal to the stored 2-cycle in
  every tested case, P32.4), and where `U` has an inversion-free state the closed formula holds up to a sign `±1` that is
  computed, not predicted.
* **Not covered.** Complement types and whole types adjacent to them (in sl_6 ω_3 the rule gives `D(T)` at 463 of 1120 types,
  in D_5 ω_5 at 930 of 1630); no closed formula for the inversion arrows without an inversion-free alternative state; the
  injectivity of the identity component (P32.2) is computed, not proved.
* **Side questions.** (i) D_4 ω_1: the diagonal coefficients `2, ½` can be removed by rescaling the arrows, but not while
  keeping the off-diagonal relations `±1` — no normalization makes all quadratic relations `±1` (§6; independently R31 §1.2,
  also for D_5 ω_1 and sl_6 ω_2). (ii) `⋆`: not computed.
  (iii) Q31.4: the diagonal relations are determined by the states, not examined via `C′`.
* **What this means for the resolution.** With 31's Conjecture 31.3 (shapes from `C′`) and Rule G (signs from `C′` mod `q³`
  given the diagonal relations), the diagonal relations were the missing piece; at whole types with whole neighbours they are
  now computable without any KLRW product (polynomial arithmetic in the localized polynomial representation), and the arrows
  between whole types need no search. The complement types — the threshold bottleneck — are untouched.

Notation and conventions as in 31 (`B = End_A(⊕_T P′_T)^{op}`, arrows `α_{TU} = g_Tψ_wg_U` = "canonical arrows" of 26 §4 /
`26_koszul4.py`, 2-cycle `c_{TU} := α_{TU}α_{UT} ∈ B_2(T,T)`, `D(T) ⊂ ℚ^{N(T)}` the relations among the `c_{TU}`, `U ∈ N(T)`).
`A` is the KLRW algebra at non-zero parameters over a field `κ ⊇ ℚ`; computations are exact over `ℚ` at parameters 1 unless
"parameters kept" is said (then over `ℚ(r, t, u)`). Products `ab` = first `a`, then `b` (README). **Whole types only**,
unless said otherwise: `s_T` is the stored whole state of `T` (`26_data/terms_CASE.json`), `g_T` its divided-power
idempotent (26 §4). `κ` alone is the field; the constant `κ_{TU}` of the PREDICTIONS section is `λ_{TU}λ_{UT}` of §3 (the
product of the scalars relating the canonical arrows to the push–pull elements).

## 1. The diagonal block `B_2(T,T)` of a whole type

**Lemma 32.0 [proved].** For a whole type `T` with state `s`, `dim B_2(T,T) = #runs(s) + #{double cosets D ≠ S_s : δ(D) = 2}`
(double cosets `S_s \ {colour-preserving self-bijections of s} / S_s`, `δ` as in 26 Lemma 26.2).
*Proof.* 26 Lemma 26.2: `G_ss = Σ_D q^{δ(D)} H_D` with `H_D ∈ 1 + q²ℕ[[q²]]`, and for whole `s` every `D ≠ S_s` has `δ(D) > 0`
(Prop. 26.2), all `δ(D)` even (Lemma 26.4, parity of the identity). So `[q²]G_ss = [q²]H_{S_s} + #{D : δ(D) = 2}`, and
`H_{S_s} = 1/((1−q²)^n R_s(q²))`, `[u]R_s(u) = Σ_runs (k−1)`, so `[q²]H_{S_s} = n − Σ_runs(k−1) = #runs`. ∎

The `#runs` part is spanned by the run-symmetric dots `e_1(R)g_T` (one per run `R`, singletons included). **[computed;
`checks/32_cycles.py`, data `32_data/cycles_CASE.json`; sl_4 ω_2, D_4 ω_1, sl_5 ω_2, all whole types]** (i) the rank of the
2-cycles at `T` equals `#runs + #{δ = 2}` at every type (agrees with Lemma 32.0 and degree-2 generation, 31 §2.2);
(ii) writing each 2-cycle in klrw's basis, the permutations of its braid terms lie in the identity coset or in a coset with
`δ = 2`, every `δ = 2` coset occurs, and each contributes a single basis braid without dots; (iii) the `δ = 2` cosets that
occur are: the exchange of two singleton strands of one colour (`c^{(1)} u c^{(1)}` with `wt_c(u) = 2`, the boundary case of
26 Thm 26.5's local condition), and simultaneous exchanges of two such pairs of two adjacent colours (D_4 ω_1: 16, sl_5 ω_2:
26 cosets); none involves a run of length ≥ 2 in these three cases.
**[computed, all seven cases, states only; `checks/32_delta2.py`, logs `32_logs/delta2_CASE.log`]** Lemma 32.0's count agrees
with `[q²]G_ss` (26's series, brute force) at every whole type (0 mismatches in all seven cases — a check of the enumeration).
The `δ = 2` cosets are always single-strand exchanges between two runs of one colour, alone or simultaneously in several
colours: in D_5 ω_1 and sl_6 ω_2 exchanges of singletons in 1, 2 or 3 colours; in sl_6 ω_3 and D_5 ω_5 also the exchange of
one strand between a singleton and a run of length 2 (`c u c^{(2)}`, `wt_c(u) = 3`: 300 resp. 469 cosets), and simultaneous
exchanges in up to 3 resp. 4 colours; up to 11 resp. 15 such cosets at one type. For a one-colour exchange of the facing end
strands of consecutive runs `c^{(a)} u c^{(b)}` one computes `δ = 2(wt_c(u) − a − b + 1)` [proved: the two strands cross `u`
and each other, `N_s − N_d = (a−1) + (b−1)`], so `δ = 2` exactly at the boundary `wt_c(u) = a + b` of 26 Thm 26.5's local
condition; that every observed one-colour coset is of this consecutive kind, and what the several-colour cosets are in these
terms, was not checked.

## 2. The arrows between whole types are push–pull elements

**Lemma 32.1 (the move) [proved, given positivity].** For whole types `T ≠ U` joined by an arrow there is exactly one double
coset `D_{TU}` of colour-preserving bijections `s_T → s_U` with `δ(D) = 1`, and none with `δ(D) ≤ 0`.
*Proof.* Lemma 26.2 for `s ≠ t`: `G_{st} = Σ_D q^{δ(D)}H_D` with non-negative coefficients and `H_D ∈ 1 + q²ℕ[[q²]]`, so no
cancellation occurs. By positivity (`C′ ∈ δ + qℕ[[q]]`: (F1) of 26 §7.1 for the computed families, 30 Thm 30.1(d′) in
general) `[q^{≤0}]G_{s_Ts_U} = 0`, hence `δ(D) ≥ 1` for all `D`; then `[q^1]G = #{D : δ(D) = 1} = [q^1]C′_{TU} = 1`. ∎
(Checked by enumeration for every arrow pair of whole types in the three finding cases: `32_locrule.moves`.)

Let `d` be the run-minimal representative of `D_{TU}` (order-preserving inside every run of `s_T` and of `s_U`), and call
the **pieces** `K` the sets of strands of one run of `s_T` that `d` sends into one run of `s_U`. In each run of `s_U` the pieces
arrive as consecutive **blocks**, ordered as their source runs. Let `w^U` be the bijection of `s_U` that reverses, inside every
run, the order of the blocks (keeping the order inside each block), and `w^T` the same for `d^{-1}`. Put
`f_T = #{pairs in one run of s_T, different pieces}`, `f_U` likewise for `s_U`, `ess(d)` = the sum of the crossing degrees of the
pairs of different colours inverted by `d`, `ncc(d)` = the number of same-colour pairs inverted by `d` ("inversions").

**Definition.** `Φ_{TU} := g_T ψ_d ψ_{w^U} g_U` (`ψ_d`, `ψ_{w^U}`: bubble-sort reduced words; `checks/32_phirule.py`).

**Lemma 32.2 [proved].** `deg Φ_{TU} = 1 + o_T − o_U`.
*Proof.* `δ(D) = deg ψ_d − N_s − N_t + 2N_d`, `deg ψ_d = ess − 2 ncc`, `N_d = N_K` (the pieces), `N_s = N_K + f_T`,
`N_t = N_K + f_U`; so `1 = ess − 2ncc − f_T − f_U`. `deg ψ_{w^U} = −2ℓ(w^U) = −2f_U`. Hence
`deg Φ = ess − 2ncc − 2f_U = 1 + f_T − f_U = 1 + N_s − N_t = 1 + o_T − o_U`. ∎

**Finding 32.3 [computed; P32.4 for the test cases, §5]. The canonical arrows are the push–pull elements: `α_{TU} = Φ_{TU}`**
for every arrow pair of whole types of sl_4 ω_2 (180 of 180), D_4 ω_1 (948 of 948, including the 24 arrows with an inversion)
and sl_5 ω_2 (1126 of 1126, including 16 with an inversion) — equality as operators on run-symmetric polynomials (faithful,
Lemma 32.A below), exact, parameters 1 (`checks/32_phirule.py`, logs `32_logs/phirule_{A3_w2,D4_w1,A4_w2}.log`). Since
`Hom¹(P′_T, P′_U)` is one-dimensional, the content of this is only the scalar (`α_{TU} = λ_{TU}Φ_{TU}` with `λ = 1`): klrw's
"first basis braid with a non-zero sandwich" is `ψ_dψ_{w^U}` up to terms killed by the idempotents. Consequently **the arrows
need no search**: they are given by the states alone.

## 3. The localization rule

Tools. `V = ⊕_s V_s` is the polynomial representation of 01 Def. A.2 (right action, `f·(ab) = (f·a)·b`; faithful,
01 Thm. A.5(v)); `checks/32_loc.py` implements it over `Frac(V_s)`: an operator is `f ↦ Σ_σ c_σ(y)·(f∘σ)` (`σ` a substitution
of the position variables, `c_σ` rational). **[computed]** It reproduces klrw: for 300 random 2-paths of sl_4 ω_2 (all
parameters kept) and 300 of D_4 ω_1, operator(stored product) = composite of the operators of the two stored arrows, 0
mismatches; control (twice the composite) detected 46/46 and 44/44 (`checks/32_check_loc.py`, log
`32_logs/check_loc_A3_w2.log`; the D_4 run in `SCRATCH/32_parts/t_loc.py`, same code). Write `M_s := V_s^{S_s}` (polynomials
symmetric in the variables of each run of `s`).

**Lemma 32.A [proved].** For whole `s`: `V_s·g_s = M_s` and `f·g_s = f` for `f ∈ M_s`; `g_sAg_t` acts faithfully by maps
`M_s → M_t`. *Proof.* Each run factor of `g_s` is `r_c^{−ℓ(w_0)}x^aψ_{w_0}` on its run (26 §4, `26_koszul.nh_idempotent`), acting by
`f ↦ ∂_{w_0}(y^af)` (01 Def. A.2; Demazure operators satisfy the braid relations), which is symmetric in the run; on symmetric
`f` it is `f·∂_{w_0}(y^a) = c f`, `c ∈ κ` (degree 0); `c = 1` because the factor is a non-zero idempotent and the polynomial
representation is faithful. Faithfulness of the restriction: `f·a = (f·g_s)·a` for `a ∈ g_sAg_t`. ∎

For an operator `O` on `M_s ⊗ Frac` the decomposition `O = Σ c_σ·(f ↦ f∘σ)` is unique if `σ` is taken modulo `S_s` on the right
(Dedekind's independence of the distinct embeddings `Frac(V_s)^{S_s} → Frac`; two substitutions give the same embedding iff
they differ by `S_s`). The **identity component** `Id(O)` is the coefficient of the trivial coset.

**Lemma 32.B [proved].** If `d: s → t` has no same-colour inversion, then for any reduced word `f·ψ_d = A_d · (f∘τ_d)`, with
`τ_d` the transport of variables (`y_p ↦ y_{d(p)}`) and `A_d` the product, over the pairs inverted by `d`, of `1` or the bigon
polynomial `Q` (01 Def. A.2: `1` if the crossing goes up in the colour order `1 < 2 < … < W`, `Q` of the target pair
otherwise). Moreover `A_{d^{−1}} · (A_d∘τ_{d^{−1}}) = E_{TU} := Π_{p<q, d(p)>d(q)} Q_{s_ps_q}(y_p, y_q)` (all bigons of the move,
`Q_{ab}(u,v) = t_{ab}u + t_{ba}v` for adjacent black `a, b`, `u_k·(black variable)` for black `k` against red `W_k`, `1` otherwise).
*Proof.* Every letter of a reduced word of `d` crosses a pair inverted by `d`, of different colours, so it acts by `s_i` or
`Q·s_i` (no Demazure term). A pair crosses once in `d` and once in `d^{−1}`, once upwards and once downwards in the colour
order, and `Q_{ab}(u,v) = Q_{ba}(v,u)`. ∎

**Lemma 32.C (Gysin formula) [proved by the standard argument below; machine-checked for `n ≤ 5`].** For a run split into consecutive blocks `B_1, …, B_m` and `w` the block
reversal, `h·ψ_w = r_c^{ℓ(w)} Σ_{v ∈ S_n/S_K} v(h / e_K)` for every `h` symmetric in each block, `e_K = Π_{p<q, different blocks}(y_p − y_q)`.
*Proof (standard).* With `Δ = Π_{p<q}(y_p − y_q) = e_K Δ_K` (`Δ_K` the product inside the blocks; `e_K` is `S_K`-invariant) and
the classical identity `∂_{w_0}f = Σ_{v ∈ S_n} v(f/Δ)` (`∂_i = (1 − s_i)/(y_i − y_{i+1})`): for `S_K`-invariant `h`,
`∂_{w_0}(h·y^{δ_K}) = Σ_{v ∈ S_n/S_K} v( (h/e_K) · Σ_{u ∈ S_K} u(y^{δ_K}/Δ_K) ) = Σ_{v∈S_n/S_K} v(h/e_K)`, because
`Σ_{u∈S_K} u(y^{δ_K}/Δ_K) = ∂_{w_0^K}(y^{δ_K}) = 1` (`y^{δ_K}` the staircase monomial of each block). On the other hand
`w_0 = w_0^K·w` with lengths adding, so `∂_{w_0} = ∂_w ∘ ∂_{w_0^K}` and `∂_{w_0}(h y^{δ_K}) = ∂_w(h·∂_{w_0^K}(y^{δ_K})) = ∂_w(h)`
(`∂_{w_0^K}` is linear over `S_K`-invariants). Each same-colour letter contributes `r_c` (01 Def. A.2). The order of composition
in this argument is the delicate point for the right action; it is what the machine check below confirms. ∎
[lit, recalled and not re-read for this front: this is the localization formula for the Gysin map of a partial flag bundle,
e.g. Fulton–Pragacz, *Schubert varieties and degeneracy loci*; the classical identity for `∂_{w_0}` is in Macdonald, *Notes on
Schubert polynomials*, ch. II.]
[computed: `checks/32_gysin_check.py`, log `32_logs/gysin_check.log`: all 26 compositions with `n ≤ 5`, 0 failures; control
(the inverse bijection, non-palindromic compositions) detected 18 of 18.] Write `π^t_*` for the operator on the right.

**Proposition 32.4 (localization rule) [proved].** Let `T, U` be whole types joined by an arrow, `s = s_T`, `t = s_U`, and suppose
`d` has no same-colour inversion. Then
(a) `Φ_{TU} ≠ 0` and it acts on `M_s` by `f ↦ r^{f_U} · π^t_*(A_d · f∘τ_d)` (`r^{f_U}` = the product of `r_c` over the pairs counted in `f_U`);
(b) `α_{TU} = λ_{TU} Φ_{TU}` with `λ_{TU} ∈ κ^×`, and the 2-cycle acts on `M_s` by
    `c_{TU}(f) = λ_{TU}λ_{UT} r^{f_T+f_U} · π^s_*( A_{d^{−1}} · (π^t_*(A_d · f∘τ_d))∘τ_{d^{−1}} )`;
(c) its identity component is `Id(c_{TU}) = λ_{TU}λ_{UT} · r^{f_T+f_U} · π^s_*( E_{TU} / e^U_K )`, where `e^U_K = Π (y_p − y_q)` over
    the pairs of strands that `d` sends into one run of `s_U` from different pieces, `d(p) < d(q)` (in the variables of `s`).
*Proof.* (a) For `f ∈ M_s`: `f·g_T = f` (Lemma 32.A); `f·ψ_d = A_d·(f∘τ_d)` (Lemma 32.B). This is symmetric in each block:
the strands of one piece are consecutive in `s` and in `t`, are not inverted among themselves, and are inverted with exactly
the same other strands, with the same bigon factors. Lemma 32.C, run by run, gives `·ψ_{w^U} = r^{f_U}π^t_*`, whose values are
`S_t`-symmetric, so `·g_U` acts as the identity (Lemma 32.A). Non-zero: `π^t_*(A_d·f∘τ_d) = Σ_{v ∈ S_t/S_K} v(A_d/e_K)·v(f∘τ_d)`;
for `v ≢ v′` modulo `S_K` the embeddings `f ↦ v(f∘τ_d)` of `Frac(M_s)` differ (they agree iff `τ_d^{−1}v^{−1}v′τ_d ∈ S_s`, i.e.
`v^{−1}v′ ∈ τ_dS_sτ_d^{−1} ∩ S_t = S_K`), and `A_d/e_K ≠ 0` (the bigons are non-zero at non-zero parameters); by Dedekind's
lemma the operator is non-zero. (b) `Φ_{TU} ∈ g_TAg_U` has degree `1 + o_T − o_U` (Lemma 32.2), and that space
`= Hom¹(P′_T, P′_U)` has dimension `[q^1]C′_{TU} = 1` and contains `α_{TU} ≠ 0`. The formula is the composite of (a) for `T → U`
and for `U → T` (`d^{−1}` is the run-minimal representative of `D_{UT} = D_{TU}^{−1}`, again without inversions).
(c) In (b) the substitution applied to `f` is `τ_{d^{−1}} ∘ v ∘ τ_d` followed by an element of `S_s`; it lies in `S_s` iff
`v ∈ S_K`, i.e. only for the term `v = 1` of `π^t_*`. Since `π^s_*` is `M_s`-linear, the `S_s`-part is
`f ↦ r^{…}π^s_*(A_{d^{−1}}·(A_d/e_K)∘τ_{d^{−1}})·f`, and `A_{d^{−1}}·(A_d∘τ_{d^{−1}}) = E_{TU}` (Lemma 32.B),
`e_K∘τ_{d^{−1}} = e^U_K`. ∎

**Corollary 32.5 (split and neutral moves) [proved].** If no run of `s_U` receives strands from two runs of `s_T` (`f_U = 0`),
then `c_{TU} = λ_{TU}λ_{UT} r^{f_T} · π^s_*(E_{TU}) · g_T`: a run-symmetric polynomial of degree 2 (in the run sums `e_1(R)`),
no braid part. *Proof.* (b) with `π^t_*` trivial is multiplication by `F = π^s_*(E_{TU})` (`π^s_*` is `M_s`-linear), and `F g_T`
acts in the same way; faithfulness (Lemma 32.A). ∎
In particular (**one strand leaves a run `R` of length `k` and becomes a singleton, and it is the only strand with essential
crossings**, crossing letters with bigons `t_i x + t′_i z_i`; by Lemma 32.2, `ess = 1 + f_T = k`, so `i = 1..k`): with `P(x) = Π_i (t_i x + t′_i z_i)`, `π^s_*(E) = ±` the divided difference of `P` at
the `k` variables of `R`, i.e.
    **`c_{TU} = ± λλ′ r_c^{k−1} · ( (Π_i t_i) · e_1(R) + Σ_i t′_i z_i Π_{l≠i} t_l )`**,
sign `+` if the strand leaves at the left end of the run, `(−1)^{k−1}` at the right end (orientation of `e^T_K`); for a red letter
`W_c` the factor is `u_c x` (`t_i = u_c`, `t′_i = 0`). This is the formula the brief anticipated ("`t·e_1(run) + t′·x`"); e.g.
sl_4 ω_2, `T = W2 W2 1 2 2 3 → U = W2 2 W2 1 2 3`: `c = r_2u_2(t_{21}e_1(22) + t_{12}x_1)` (data: `32_cycles`, type 0);
signs: `W2 W2 2 2 1 3 → 2 W2 W2 2 1 3` (left end) gives `+r_2u_2²e_1(22)`, `1 2 2 W2 W2 3 → 1 2 W2 W2 2 3` (right end, `k = 2`)
gives `−r_2u_2²e_1(22)` (types 3 → 23 and 18 → 15 of `32_data/cycles_A3_w2.json`).

**Corollary 32.6 (merge of two singletons) [proved].** If `s_T` has singleton strands `a < b` of colour `c` that the move merges
into one run of length 2 of `s_U`, and nothing else is split or merged, then `Id(c_{TU}) = λλ′ r_c E_{TU}/(y_a − y_b)`, and the
2-cycle has a non-zero component on the transposition `(a b)` (a braid part in the exchange coset of `a, b`).
E.g. sl_4 ω_2, `T = W2 W2 a 1 3 b`: the four merges give `r_2Q(a,1)Q(b,3)/(y_a − y_b)` and the three others with `a`/`b`
crossing `1`/`3` in the other ways, while their `(a b)`-components coincide — so their differences are polynomials
(console output of the exploration script `SCRATCH/32_parts/t_arrows.py A3_w2 2 1`; not a stored log).

**Finding 32.7 [computed].** With the canonical arrows, `λ_{TU}λ_{UT} = 1` and Prop. 32.4(c) holds **exactly** (with all
parameters kept in sl_4 ω_2): `checks/32_locrule.py`, data `32_data/locrule_{A3_w2,A3_w2_params,D4_w1,A4_w2}.json` (runs of
14:20–14:23 by the file times, console output not logged; the data files hold the counts) (sl_4 ω_2 with parameters: 176 arrows exact, 4 zero on both sides; D_4 ω_1: 909 exact + 15 zero; sl_5 ω_2:
1106 exact + 4 zero). The remaining arrows (24 in D_4 ω_1, 16 in sl_5 ω_2) are exactly those with a same-colour inversion,
where Prop. 32.4 does not apply (and its formula is indeed wrong). For them `32_phirule.py` shows `c_{TU} = Φ_{TU}Φ_{UT}` exactly
as well (D_4 ω_1: 20 + 4 zero of 24; sl_5 ω_2: 16 of 16; logs `32_logs/phirule_{D4_w1,A4_w2}.log`), so the rule in the form "`c_{TU} = Φ_{TU}Φ_{UT}`" covers them; a closed
formula for their identity component was not derived (at their run-free end, another whole state of the class of `U` removes
the inversion and Prop. 32.4 applies there with `λλ′ = −1` relative to that state: 12 / 8 arrows, `SCRATCH/32_parts/t_alt.py`).
**With all parameters kept in D_4 ω_1** (`32_locrule.py D4_w1 --params`, log `32_logs/locrule_D4_w1_params.log`): Prop. 32.4(c)
again exact with `λλ′ = 1` for all 924 inversion-free arrows (909 + 15 zero); for the 12 inversion arrows evaluated through
another state of `U` the constant is `−t_{21}t_{12}r_1r_2` (a sign times a Laurent monomial, as 31 §1.3's homogeneity argument
predicts; `SCRATCH/32_parts/t_inv_params.py`, a parameter-keeping copy of `32_inversions.py`). So the signs `(−1)^{ncc}` of
P32.3′ are statements at parameters 1.

## 4. The rule for the diagonal relations

**Rule 32.8 (diagonal relations from the states).** Let `T` be a whole type all of whose neighbours are whole. Then
    `D(T) = { μ ∈ κ^{N(T)} : Σ_U μ_U · λ_{TU}λ_{UT} · O_{TU} = 0 }`,   `O_{TU}` := the operator of `Φ_{TU}Φ_{UT}` on `M_{s_T}`,
where `Φ_{TU} = g_Tψ_dψ_{w^U}g_U` is built from `s_T, s_U` alone (§2). For an arrow without same-colour inversion `O_{TU}` is
the closed formula of Prop. 32.4(b); for a split or neutral move it is multiplication by the polynomial `r^{f_T}π^s_*(E_{TU})`
(Cor. 32.5).
* *Status of the parts.* "`D(T)` = the relations among the `λλ′O_{TU}`" is **[proved]** (Prop. 32.4(b) for inversion-free
  arrows; for inversion arrows the same argument gives `c_{TU} = λλ′Φ_{TU}Φ_{UT}` once `Φ_{TU} ≠ 0`, which is **[computed]**
  for every arrow of the cases run, `32_phirule.py`, since Prop. 32.4(a)'s non-vanishing argument uses the absence of
  inversions); `λ_{TU} = 1` for the canonical arrows is **[computed]** (Finding 32.3, P32.4). Without it the rule determines
  `D(T)` up to the rescaling `μ_U ↦ μ_U/(λ_{TU}λ_{UT})` — which is exactly the freedom of rescaling the arrows, so `B` up to
  isomorphism is unaffected.
* *Identity components suffice* **[computed; P32.2 for the test cases]**: at every whole type of sl_4 ω_2 (34 of 34; rerun
  with evaluation points in `[−10⁶, 10⁶]`, log `32_logs/locrule_A3_w2.log` — the first run had 5 pole hits with points in
  `[−50, 50]`), D_4 ω_1 (124 of 124), sl_5 ω_2 (143 of 143), the identity
  components of the 2-cycles have the rank of the 2-cycles (`32_locrule.py`, random evaluation at `3|N(T)| + 6` integer
  points). So `D(T) = ker(U ↦ Id(c_{TU}))`, and for inversion-free arrows `Id(c_{TU}) = r^{f_T+f_U}π^s_*(E_{TU}/e^U_K)` — **a rational
  function written down from the two states.** I have no proof that the identity component is injective on `B_2(T,T)` in
  general (a sketch: an element with a braid part in the exchange coset of `a, b` has a component on `(a b)` with a pole along
  `y_a = y_b`, which polynomiality forces the identity component to cancel; this is not written out for runs of length ≥ 2 or
  for the two-colour exchange cosets).
* *What the rule says about complement types:* nothing. For a complement `U` (idempotent `g_s − Σε`), `Ag_{s_U}` has several
  summands, Lemma 32.1's uniqueness of the move fails in general, and `M_U` is not a ring of run-symmetric polynomials. Whole
  types with a complement neighbour are not covered either (their `D(T)` involves the 2-cycle through the complement).
  *Exploratory observation [computed on a random sample only; scratch script `SCRATCH/32_parts/t_compl.py A5_w3 60`, log in the
  same directory]:* for 60 random arrows between a whole type and a complement type of sl_6 ω_3, all have `min δ = 1` relative to
  the complement's source state `s_U`, with 1 to 8 cosets of `δ = 1`, and for **every** one of the 60 some `δ = 1` coset `d` gives
  `g_Tψ_dψ_{w^U}g_U` (with the complement idempotent `g_U`) **equal** to the stored arrow; the other cosets give non-proportional
  elements (or, twice, the same element up to sign). So the push–pull description extends to complements once one knows which
  coset to take and the idempotent `g_U` — neither of which is given by the states alone. Not pursued.

**Algorithm 32.9 (the diagonal relations at a whole type, without KLRW products).** Input: the state `s_T` and the states
`s_U` of the neighbours `U` (all whole; arrows from `[q^1]C′`). For each `U`: enumerate the double cosets `s_T → s_U` and take
the one with `δ = 1` (Lemma 32.1); its run-minimal `d`, the pieces, `ncc(d)`. If `ncc = 0`: `Id_U := r^{f_T+f_U}π^T_*(E_{TU}/e^U_K)`
(Prop. 32.4(c)). If `ncc > 0`: compute `Φ_{TU}Φ_{UT}` in the polynomial representation (`32_phirule.py`) and take its
identity component. (Taking an inversion-free whole state `s′` of the class of `U` and `±r^{…}π^T_*(E_{T s′}/e^{s′}_K)` gives
the same up to a sign; the sign `(−1)^{ncc}` of P32.3′ is right in most cases but fails for 18 of 513 arrows of D_5 ω_5, §5, so it
cannot be used blindly.) Then `D(T)` = the kernel of `U ↦ Id_U`, computed exactly by
evaluating the rational functions at `≥ |N(T)|` random integer points (P32.2). All of this is `checks/32_locrule.py`'s
`prediction()` plus linear algebra. For inversion-free arrows the formula holds over `ℚ(params)` (proved; checked with all
parameters in sl_4 ω_2 and D_4 ω_1); for inversion arrows the `Φ_{TU}Φ_{UT}` route is exact at any parameters (operator
computation), the alternative-state route has a constant that is `±1` at parameters 1 and `±` a Laurent monomial in general
(§3).

**What the rule explains.** (1) *Pure-dot 2-cycles* (31 §1.3: "at every whole type the run-symmetric dots lie in the span of
the 2-cycles"): split and neutral moves give polynomials (Cor. 32.5); that they span the dot part is the computed fact of 31.
(2) *Braid parts* come only from merges (`f_U > 0`; Cor. 32.5, proved); in the three finding cases every merge gives one
except the 24 + 24 "merge-and-split" moves of D_4 ω_1 / sl_5 ω_2 whose merged pair has no `δ = 2` exchange coset at `T`
(`32_moves.py`, logs `32_logs/moves_*.log`). In 31's example `T = W1 W1 1 1 2 3 4 2` of D_4 ω_1 the braid
`ψ_3ψ_5ψ_6ψ_7ψ_6ψ_5` is, apart from the run crossing `ψ_3`, the exchange `ψ_5ψ_6ψ_7ψ_6ψ_5` of the two 2's (positions 5 and 8). (3) *Zero 2-cycles* (4 / 19 / 4 in the three finding cases):
`π^s_*(E_{TU}/e^U_K) = 0`, e.g. when the move's bigon product is symmetric in the split run. (4) *The coefficients `±2, ±1/2`* — a verified example [computed from the rule, parameters 1,
`SCRATCH/32_parts/t_two.py D4_w1`; the kernel agrees with the data because every 2-cycle at these types equals its prediction,
Finding 32.7]: D_4 ω_1, `T = W1 W1 1 1 2 3 4 2` (variables `y_2, y_3` the run `11`, `y_4, y_7` the two 2's). The four merges of
the two 2's give `Id = N_U/(y_4 − y_7)` with numerators `N_0, N_2, N_3, N_4` whose alternating sum is `(y_4 − y_7)²`, so
`c_0 − c_2 + c_3 − c_4` is the pure dot `y_4 − y_7` (the *antisymmetric* combination of the two exchanged strands); the pure-dot
2-cycles at `T` are `c_6 = −(e_1(11) + y_4 + y_7)`, `c_{56} = e_1(11)` and `c_{21} = y_4` (a split of the run `11`, Cor. 32.5:
`∂(u y_a·(t y_b + t′y_4)) = u t′y_4`). Since only `y_4` and `y_4 + y_7` are available, `y_4 − y_7 = 2y_4 − (y_4 + y_7)` forces the
relation `c_0 − c_2 + c_3 − c_4 − c_6 − 2c_{21} − c_{56} = 0`. So a coefficient 2 is the exchange's antisymmetric dot
`y_a − y_b` written in a basis that contains `y_a` and `y_a + y_b`. (Type `W1 W1 2 3 4 2 1 1` is the mirror image.)
(5) *Parameters:* the formula carries them explicitly — `t_{cc′}, u_k` in `E_{TU}`, one `r_c` per pair in `e^T_K, e^U_K`.

## 5. Blind tests (predictions in the section PREDICTIONS; outcomes as they came)

All runs exact over `ℚ` at parameters 1, under the watchdog (`22_watch.py`), whole types only.

**D_5 ω_1** (`sh checks/32_batch_lr.sh D5_w1`, 14:29–14:43, log `32_logs/locrule_D5_w1.log`, data `32_data/locrule_D5_w1.json`;
4412 arrows, 449 types, all whole):
* P32.1(a) **held**: every arrow pair has exactly one `δ = 1` coset and none with `δ ≤ 0` (4412 of 4412).
* P32.1(b) **held**: all 4274 inversion-free arrows satisfy LR with `κ = 1` (4219 exact, 55 zero on both sides).
* P32.2 **held**: at all 449 types the identity components have the rank of the 2-cycles.
* P32.3 **failed in part**: of the 138 arrows with same-colour inversions, 69 have an inversion-free whole state in the class of
  `U`; LR with it holds with a constant `κ`, but `κ = −1` for 57 and `κ = +1` for 12 (the other 69 have no such state; not
  covered by P32.3). The 12 are exactly the arrows with two inversions (`ncc = 2`), the 57 those with one
  (`checks/32_inversions.py D5_w1`; output read from the scratch copy of the script before P32.3′ was written, rerun with the
  stored script afterwards with the same counts, log `32_logs/inversions_D5_w1.log`: `κ = −1` for 33 + 24 arrows with `ncc = 1`,
  `κ = +1` for 12 with `ncc = 2`) — whence P32.3′ (`κ = (−1)^{ncc}`), which is therefore *not* tested by D_5 ω_1.
* P32.4(a) **held** (`sh checks/32_batch_phi.sh D5_w1`, log `32_logs/phirule_D5_w1.log`): `Φ_{TU} ≠ 0`, of degree
  `1 + o_T − o_U`, and the stored arrow equals `Φ_{TU}` for all 4412 arrows (138 with inversions).

**sl_6 ω_2** (`32_batch_lr.sh`, 14:43–14:50, log `32_logs/locrule_A5_w2.log`; 5766 arrows, 561 types, all whole):
* P32.1(a) **held** (5766 of 5766). P32.1(b) **held**: all 5650 inversion-free arrows, `κ = 1` (5646 exact, 4 zero on both
  sides). P32.2 **held** at 561 of 561 types.
* P32.3 **failed in part** again: of 116 inversion arrows, 58 have an inversion-free alternative state of `U`; `κ = −1` for 50,
  `κ = +1` for 8. **P32.3′ held** (`checks/32_inversions.py A5_w2`, log `32_logs/inversions_A5_w2.log`): the 50 are exactly the
  arrows with `ncc = 1` (26 from a run-free `s_T`, 24 from `s_T` with one 2-run), the 8 exactly those with `ncc = 2`.
* P32.4(a) **held** (`32_phirule.py A5_w2 --nocycle`, 14:54–15:13, log `32_logs/phirule_A5_w2.log`): `Φ_{TU} ≠ 0`, right degree,
  and stored arrow `= Φ_{TU}` for all 5766 arrows (116 with inversions). (b) follows, since the stored 2-cycles are the
  composites of the stored arrows (`32_check_loc.py`).

**sl_6 ω_3 — random sample of 150 of the 1003 whole types** (`sh checks/32_batch_triple.sh`, first part, 14:50–14:55, log
`32_logs/locrule_A5_w3_sample.log`, data `32_data/locrule_A5_w3_sample.json`; sample fixed by `random.seed(32)`; the 1678 arrows
from them to whole neighbours; their 171 arrows to complement neighbours skipped):
* P32.1(a) **held** (1678 of 1678). P32.1(b) **held**: all 1580 inversion-free arrows, `κ = 1` (1569 exact, 11 zero on both
  sides).
* P32.2 **held** at all 150 sampled types (64 with only whole neighbours; at the 86 with complement neighbours the test covers
  the 2-cycles through whole neighbours only).
* **P32.3′ held**: of the 98 inversion arrows, 32 have an inversion-free alternative state of `U`, and `κ = −1` for all 28 with
  `ncc = 1`, `κ = +1` for all 4 with `ncc = 2`; 66 have none (no claim).
* P32.4(a) **held** on the same sample (`32_phirule.py A5_w3 --nocycle --sample 150`, 15:26–15:37, log
  `32_logs/phirule_A5_w3_sample.log`): `Φ_{TU} ≠ 0`, right degree, stored arrow `= Φ_{TU}` for all 1678 arrows (98 with
  inversions) — NH_3 runs included where the sample has them. **And for all of sl_6 ω_3** (`32_phirule.py A5_w3 --nocycle`,
  14:49–15:57, log `32_logs/phirule_A5_w3.log`, finished after the hand-back): stored arrow `= Φ_{TU}` for all 11 526 arrows
  between whole types (648 with inversions), `Φ_{TU} ≠ 0`, right degree — P32.4(a) **held** on the whole of sl_6 ω_3.
* Only a sample: the other 853 whole types were not tested.

**D_5 ω_5 — random sample of 150 of the 1554 whole types** (same seed):
* P32.4(a) **held** (`32_phirule.py D5_w5 --nocycle --sample 150`, 14:57–15:26, log `32_logs/phirule_D5_w5_sample.log`):
  `Φ_{TU} ≠ 0`, right degree, and stored arrow `= Φ_{TU}` for all 1947 arrows from the sampled types to whole neighbours (146
  with inversions).
* (`sh checks/32_batch_triple.sh`, second part, 14:55–15:28, log `32_logs/locrule_D5_w5_sample.log`, peak 2.53 GB, the only
  heavy job of mine at the time; 87 arrows to complement neighbours skipped.) P32.1(a) **held** (1947 of 1947). P32.1(b)
  **held**: all 1801 inversion-free arrows, `κ = 1` (1800 exact, 1 zero on both sides). P32.2 **held** at all 150 sampled
  types (95 with only whole neighbours, 55 with complement neighbours — there only on the whole-neighbour 2-cycles).
* **P32.3′ FAILED for 2 arrows**: of the 146 inversion arrows, 69 have an inversion-free alternative state of `U`; `κ = +1` for
  all 8 with `ncc = 2`, but for the 61 with `ncc = 1`, `κ = −1` for 59 and `κ = +1` for 2. (77 have no alternative state.)
  **All inversion arrows of D_5 ω_5** (run after the failure, to locate it; `checks/32_inversions.py D5_w5`, 15:29–15:40, log
  `32_logs/inversions_D5_w5.log`, peak 0.60 GB): of the arrows between whole types with an inversion-free alternative state of
  `U`, `κ = +1` for all 105 with `ncc = 2`; for `ncc = 1`, `κ = −1` for 390 and `κ = +1` for 18 — the 18 all go from a state with
  two runs of length 2 to a state with two or three such runs (e.g. `1 3 2 2 4 3 5 5 W5 3 4 W4 → 1 2 3 3 2 4 4 3 5 5 W5 W4`,
  types 131 → 44; 8 examples in the log). So the sign is not a function of `ncc`; it presumably depends on the isomorphism
  `P′_U ≅ P′_{s′}` (not examined).

## 6. Side questions

**(i) Can the arrows be rescaled so that every circuit of `D(T)` has coefficients `±1`?** [computed; `checks/32_rescale.py`,
logs `32_logs/rescale_{A3_w2,D4_w1}.log`, data `32_data/rescale_*.json`.] `D(T)` was recomputed from the full operators of the
stored 2-cycles (no injectivity assumption) at every type: `Σ dim D(T)` = 41 (sl_4 ω_2) and 193 (D_4 ω_1), equal to 31's counts.
All circuits were enumerated (52 and 274). sl_4 ω_2: all circuit coefficients are already `±1`. D_4 ω_1: ratios `2` and `½` occur
(47 of 1232 coefficients). A rescaling `α_{TU} ↦ l_{TU}α_{TU}` changes `c_{TU}` and `c_{UT}` by the same `l_{TU}l_{UT}`; the
condition is linear in the 2-adic valuations. **Answer for D_4 ω_1: yes for the diagonal relations alone, but no jointly** — no
rescaling makes all diagonal circuits `±1` *and* keeps every off-diagonal relation of 31 (all `±1` for the canonical arrows)
`±1` (the joint valuation system is inconsistent at `p = 2`; primes 3, 5, 7 do not occur). So in D_4 ω_1 the quadratic
relations of `B` cannot all be given coefficients `±1` by any normalization of the arrows. Not run on the larger cases here;
the referee of 31 (R31 §1.2, own code) reaches the same conclusion and also for D_5 ω_1 and sl_6 ω_2, and proves the
off-diagonal `±1` normalization unique up to vertex rescalings, a common scalar and signs.

**(ii) `⋆` and norms.** Not computed. What the results here give: `Hom¹(P′_U, P′_T)` is one-dimensional and every type is
`⋆`-fixed (26 Prop. 26.13), so `α_{TU}^⋆ ∈ κ^× α_{UT}` automatically; the scalar was not determined. The push–pull form
suggests the symmetric statement directly: `Φ_{UT}` is the push–pull along `d^{−1}`, and the identity component of
`c_{TU} = Φ_{TU}Φ_{UT}` is the localization of the Euler class `E_{TU}/e^U_K` pushed to `T` — a "norm" in the geometric sense
(composition of a correspondence with its transpose). No positivity statement was extracted.

**(iii) Question 31.4** (is `B` determined by `C′` mod `q⁴`?). The results here bear on it only indirectly: at every whole type
with whole neighbours the diagonal relations are determined by the **states** (Rule 32.8; the arrows by Finding 32.3), i.e. by
the combinatorics of the block, without the canonical-basis Gram matrix. Whether `C′` mod `q⁴` alone determines them was not
examined.

**(iv) Relation to the referee's report on 31 (`R31_referee.md`, received while this front was running; read: §1.2, §5,
"Errors, ranked"; its scripts not rerun here).**
* *Linear recovery of one `D(T)` (R31 §5.3).* The referee shows, in six cases, that `D(T)` is the sum of the spaces `Z_W` lying
  in it (or the intersection of those containing it), where `Z_W` is defined from **all other** quadratic relations —
  off-diagonal ones and the diagonal relations of the neighbouring types — and the degree-3 numbers `[q³]C′`. That is a
  certificate that a single `D(T)` is determined, linearly, by everything else. Rule 32.8 is of a different kind: it computes
  `D(T)` directly from the states `s_T, s_U`, without any other relation and without `C′`, but only at whole types whose
  neighbours are whole. The two are complementary, and they agree where both apply (the rule reproduces the stored `D(T)`
  exactly, Finding 32.7 / P32.4, and the referee's certificate is a property of those same `D(T)`).
* *Does the combination close the gap?* Not directly. One would like to take `D(T)` from Rule 32.8 at the covered types and
  recover the rest by the certificate. But the certificate at an uncovered `T` uses the diagonal relations of `T`'s
  neighbours, and **no uncovered type has all its neighbours covered**: in sl_6 ω_3 the 657 uncovered types (117 complements
  and 540 whole types adjacent to a complement) and in D_5 ω_5 the 700 uncovered types each have an uncovered neighbour
  (`SCRATCH/32_parts/cover2.py`, counts from the stored arrow lists). So the uncovered region would have to be solved
  simultaneously — the global problem that R31 leaves open. Not attempted.
* *Rescaling (R31 §1.2).* The referee proves computationally that a rescaling making every off-diagonal coefficient `±1` is
  unique up to vertex rescalings, one common scalar and signs; hence the diagonal ratios are invariants, and the diagonal 2's
  cannot be removed. My side question (i) reached the same conclusion for D_4 ω_1 with independent code (the joint valuation
  system is inconsistent) — consistent with R31 (which also covers D_5 ω_1 and sl_6 ω_2).
* *Coefficients (R31 §5.2).* 31's set `{±1, ±2, ±½}` of echelon coefficients depends on the order of the 2-cycles (sorted order
  gives also 4 in sl_6 ω_3 and 3, 5/2 in D_5 ω_5). Nothing here uses that set as an invariant: the example of §4(4) is a
  **circuit** (a minimal relation, unique up to a common factor, so its coefficient ratios do not depend on any ordering),
  and by R31 §1.2 its ratio 2 is invariant under every rescaling that keeps the off-diagonal coefficients `±1`.
* *Rule G* (31 §3.3; R31 now also confirms it on D_5 ω_1): the off-diagonal signs follow from `[q³]C′` once *all* diagonal
  relations are known. In the cases with only whole types (sl_4 ω_2 … sl_6 ω_2, D_4 ω_1, D_5 ω_1) Rule 32.8 supplies all of
  them, so there Conjecture 31.3 + Rule G + Rule 32.8 together describe `B` up to isomorphism from the states and `C′` mod `q³`
  alone — conjecturally, since 31.3 and Rule G are computed rules, not theorems. With complement types this chain is broken
  at the uncovered types.

## 7. Status

**Proved** (standing facts: 01 Def. A.2 and Thm. A.5 (polynomial representation, faithful), 26 Lemmas 26.1–26.4, positivity of
`C′` (26 (F1) for the computed families; 30 Thm. 30.1(d′) in general)):
* Lemma 32.0 (`dim B_2(T,T) = #runs + #{δ = 2 cosets}` for whole `T`); Lemma 32.1 (unique `δ = 1` coset per arrow between whole
  types); Lemma 32.2 (degree of `Φ_{TU}`); Lemmas 32.A, 32.B; Lemma 32.C (standard argument; the composition order also
  machine-checked for `n ≤ 5`).
* **Prop. 32.4 (localization rule)** for arrows between whole types whose move has no same-colour inversion: `α_{TU} ∈ κ^×Φ_{TU}`,
  the operator of the 2-cycle, and its identity component `λ_{TU}λ_{UT} r^{f_T+f_U}π^T_*(E_{TU}/e^U_K)`; Cor. 32.5 (split / neutral
  moves: pure dots, the divided-difference formula), Cor. 32.6 (merge of two singletons).
* Rule 32.8 in the form "`D(T)` = the relations among the operators `λλ′Φ_{TU}Φ_{UT}`", for whole `T` with whole neighbours and
  inversion-free arrows; for inversion arrows it needs `Φ_{TU} ≠ 0`, which is only computed.

**Computed** (exact, parameters 1 unless said; scripts and logs at each statement):
* the canonical arrows equal `Φ_{TU}` (scalar 1) for every arrow between whole types of sl_4 ω_2, D_4 ω_1, sl_5 ω_2 (finding),
  D_5 ω_1 and sl_6 ω_2 (blind), and on the arrows out of 150 sampled whole types of sl_6 ω_3 and of D_5 ω_5 (blind); hence
  `λ_{TU}λ_{UT} = 1` and Prop. 32.4(c) holds exactly there (with all parameters kept in sl_4 ω_2 and D_4 ω_1);
* identity components have the rank of the 2-cycles at every whole type of the five cases with only whole types, and at the
  150 sampled types of sl_6 ω_3 and of D_5 ω_5 (P32.2);
* for inversion arrows: `c_{TU} = Φ_{TU}Φ_{UT}` exactly (D_4 ω_1, sl_5 ω_2 directly; elsewhere through P32.4(a)); with an
  inversion-free state of `U` the closed formula holds up to a constant `±1` (parameters 1; `±` a Laurent monomial with
  parameters, D_4 ω_1), which is `(−1)^{ncc}` in all cases of D_4 ω_1, sl_5 ω_2, D_5 ω_1, sl_6 ω_2 and the sl_6 ω_3 sample but
  not in 18 of the 513 cases of D_5 ω_5;
* the classification of the `δ = 2` cosets in all seven cases (`checks/32_delta2.py`, logs `32_logs/delta2_*.log`): single-strand
  exchanges between two runs of lengths (1,1) or (1,2), alone or simultaneously in up to four colours;
* side question (i) for sl_4 ω_2 and D_4 ω_1.

**Predictions and outcomes** (recorded before the runs, times in the PREDICTIONS section): P32.1(a),(b) — **held** on D_5 ω_1
and sl_6 ω_2 (all arrows) and on the 150-type samples of sl_6 ω_3 and D_5 ω_5; P32.2 — **held** in the same four; **P32.3 —
failed** on D_5 ω_1 (12 of 69) and sl_6 ω_2 (8 of 58), exactly at the arrows with two inversions; **P32.3′ — held** on sl_6 ω_2
(58 of 58) and the sl_6 ω_3 sample (32 of 32), **failed** on the D_5 ω_5 sample (2 of 69; 18 of 513 over all of D_5 ω_5); P32.4(a) — **held** on sl_5 ω_2,
D_5 ω_1, sl_6 ω_2 (all arrows) and the samples of sl_6 ω_3 and D_5 ω_5.

**Conjectural.** That `Φ_{TU} ≠ 0` and `α_{TU} = Φ_{TU}` for every arrow between whole types of every minuscule pair (the
second is a statement about klrw's choice of basis braid as much as about the algebra); that the identity component is
injective on `B_2(T,T)`. (The sign `(−1)^{ncc}` is *not* conjectured: it failed, §5.)

**Not done / not checked.** Complement types (only an exploratory sample, §4); a closed formula for inversion arrows without
an inversion-free alternative state; `⋆`; side question (i) beyond D_4 ω_1; the localization rule with parameters kept beyond
sl_4 ω_2 (the parameters enter only through `E_{TU}` and the `r`-powers, and 31 §1.3's homogeneity argument applies, but this
was not checked separately); a proof of P32.2; a second check of the scripts of this front by anyone else (not refereed).

**Rules.** No file outside `proofs/` and the scratchpad written; nothing under `klrw/` touched; no git command; the job
`29_thresh.py` not touched. Jobs above 1 GB: only one at a time (the `32_rescale.py D4_w1` run peaked at 1.01 GB while two
small jobs of mine (< 0.5 GB) ran; `32_locrule.py D5_w5 --sample 150` peaked at 2.53 GB as my only heavy job; all jobs under
the watchdog). Processes stopped: only my own (the 2-cycle part of `phirule D5_w1` at 14:54 — redundant; the batch shell of
`32_batch_phi_triple.sh` at 15:41, so that its multi-hour D_5 ω_5 part never started).

**Files.** Write-up `proofs/32_diagonal_relations.md`. Scripts `checks/32_cycles.py` (2-cycles as elements, cosets),
`32_moves.py` (move kinds), `32_loc.py` (localized polynomial representation), `32_check_loc.py` (validation against klrw),
`32_gysin_check.py` (Lemma 32.C), `32_locrule.py` (P32.1–P32.3), `32_phirule.py` (P32.4), `32_inversions.py` (P32.3′),
`32_delta2.py` (`δ = 2` cosets), `32_rescale.py` (side question (i)); batches `32_batch_lr.sh`, `32_batch_phi.sh`,
`32_batch_phi_triple.sh`, `32_batch_triple.sh`. Data `checks/32_data/{cycles,locrule,phirule,rescale}_*.json`; logs
`checks/32_logs/`. Exploration scripts (not relied on except where named) in `SCRATCH/32_parts/`.
