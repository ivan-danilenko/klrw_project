# R21b — Referee report on `21_koszul_route.md`, §7 ("Round 2"), second round

## RESUME NOTES (kept at the top; saved after every step)

* 2026-11-29. Refereed: §7 of `21_koszul_route.md` (unchanged since commit 4949c49; the other agent only added a Round-4
  resume note), and the parts of §§0–4 it uses. §8 and later not refereed. Background: README_FOR_PROVERS, R21_referee.md,
  20 §1.1, §5. Author's scripts read: 21_minres, 21_top, 21_exact, 21_types, 21_env. Author's logs read: 21_logs/{minres,
  exact, env_A2_r2_1221122, env_A3_r2_2132213, env_A5_r3_321432543, dual_D5_w1, types}.log.
* My scripts (all run under `22_watch.py --mem-gb 4`, each under a minute, peak 0.7 GB; no process left running):
  * `checks/R21b_minres.py`. Log: `R21b_logs/minres.log`; negative control `minres_neg.log`. It checks the stored complex
    over the Laurent ring with alg.py/klrw only: idempotents, d², homogeneity, which ring, minimality.
  * `checks/R21b_exact.py`. Logs: `R21b_logs/exact.log`; negative control `exact_neg.log`. Singular computes the
    homology of the stored complex at all 180 states, in all degrees, at parameters 1. The `.sing` input files (10 MB)
    were deleted; the script regenerates them in 35 s.
  * `checks/R21b_onestep.py`. Log: `R21b_logs/onestep.log`. Compares the stored complex with the brane restricted to the
    surviving summands (support test of the one-step formula).
  * `checks/R21b_types.py` (plain python3). Log: `R21b_logs/types.log`. Bookkeeping for §7.4.
* **Report complete.**

## Summary verdict

| claim | verdict |
|---|---|
| 1. §7.3: explicit minimal resolution of sl_4 ω_2 | **Correct, with restrictions the text should state.** I verified independently that the stored complex is a minimal projective resolution of the cup `L`: over ℚ at parameters 1, at every state, in every degree. Its Laurent lift is a complex over `ℚ[params^{±1}]`; I checked this directly. It is **not** defined over `ℚ[r,t,u]`. The homotopy equivalence with the brane is proved. The one-step formula passes a support test. |
| 2. §7.4: terms = alternating sums of decomposition numbers | **A consequence of linearity, not equivalent to it, and not a closed form.** The rule "every off-diagonal summand cancels against a diagonal one" is **wrong** for D_4 ω_1 and sl_5 ω_2. Two smaller statements are wrong or unsupported ("6 types only as divided powers"; "forced"). |
| 3. §7.1–7.2: linearity beyond multiplicity two | **Correctly reported as undecided; no overclaim about linearity.** One reporting error: the D_5 ω_1 "primitive idempotents per state" come from a run in which 4 corners were neither split nor local. |
| 4. Literature | **Correct as cited.** Two precisions are missing: BLPW covers only type-A ω_1 (`sl_{n+1}`), not `D_n ω_1`; Koszulity needs a field with non-zero parameters, not "the Laurent ring". Webster Thm 5.5 and Aganagic are correctly marked as not applicable or as an expectation. |
| R1–R6 of round 1 | **Repaired.** The repairs are mostly annotations beside the old text. A few cosmetic leftovers are listed in §F. |

**No fatal error. The most serious problem is a wrong statement in §7.4:** "every off-diagonal summand cancels, against
a diagonal summand … one degree away".
* In D_4 ω_1 and sl_5 ω_2 there are 12 resp. 16 summands at normalised offset ±2. Cancelling partners are always one
  homological degree apart, so these summands can only cancel against offset-±1 summands, which are themselves off
  the diagonal.
* D_4 ω_1 even has blocks `(T, a)` with no diagonal summand at all.
* §2.2 had the correct wording.

## A. Errors, ranked by severity

**Moderate**

1. **§7.4, bullet "Which vertices survive"**: "The rule 'every off-diagonal summand cancels, against a diagonal summand of
   the same type and position one degree away' is the complete description of the cancellation in all three cases".
   * **False for D_4 ω_1 and sl_5 ω_2** (`R21b_types.py`).
   * Normalised offsets of the summands:
     * D_4 ω_1: `{−2: 6, −1: 116, 0: 774, 1: 116, 2: 6}`;
     * sl_5 ω_2: `{−2: 8, −1: 148, 0: 972, 1: 148, 2: 8}`.
   * A summand at offset +2 sits in degree `h_d − 2`, where `h_d` is the diagonal degree of its block. It can cancel only
     against degree `h_d − 1` or `h_d − 3`, i.e. against offset 1 or 3. No offset-3 summands exist, so the ±2 summands
     cancel against ±1 summands.
   * The counts confirm this. If every off-diagonal summand cancelled against a diagonal one, the cancelled totals would
     be 2·244 = 488 and 2·312 = 624. The actual totals are 464 and 592.
   * D_4 ω_1 has blocks of shape `{+1: 1, +2: 1}` and `{−2: 1, −1: 1}`, with no diagonal summand at all.
   * Correct statement, as in §2.2: each off-diagonal summand cancels against a summand one degree away whose offset is
     one closer to 0. For sl_4 ω_2, where all offsets are 0 or ±1, the §7.4 wording is correct.
2. **§7.4, first bullet**: the alternating formula "is the Euler characteristic of the block `(T, position)` and is
   equivalent to linearity". Not equivalent.
   * Fix a block `(T, a)` and set `h = a − s_T`. The Euler characteristic of a block is invariant under homotopy
     equivalence, so the formula `M(T,a,h) = Σ_{h'} (−1)^{h−h'} N(T,a,h')` holds iff
     `Σ_{h'≠h} (−1)^{h'} M(T,a,h') = 0`.
   * Linearity implies this, but not conversely. For example, `M(T,a,h+1) = M(T,a,h+2) = 1` satisfies it.
   * `21_types.py` compares the formula only on rows with non-zero minimal multiplicity, so it does not even test the
     off-diagonal blocks. `R21b_types.py` checks all 88 / 459 / 512 blocks: the minimal multiplicity is concentrated on the
     diagonal and equals the alternating sum. That is linearity, as already computed.
   * Status of the formula: a computed consistency check that follows from linearity. It is not a theorem with independent
     content. It is not a closed form either: it needs the graded decomposition numbers `[P_v : P_T⟨a⟩]` and the offsets
     `s_T`, which come from the minimal model itself or from the positivity normalisation.
   * Where it is used later:
     * §8.2 item 2 ("the rest is given by the alternating formula of §7.4"; not refereed). There the use is legitimate
       only after the off-diagonal blocks have been shown to cancel and `s_T` has been fixed independently.
     * The Status line "Round 2: computed … the alternating decomposition-number formula".
3. **§7.2, D_5 ω_1**: "Primitive idempotents per state: `{1: 240, 2: 384, 3: 258, 4: 330, 5: 32, 6: 138, 8: 26}`".
   * The log `21_logs/dual_D5_w1.log` has **4 warnings: "corner of dim 253 … not split and not visibly local"**. The minimal
     polynomials have 4–8 distinct factors, so these corners are not local and the idempotents returned are not
     primitive.
   * So the distribution is wrong for (at least) 4 states. It gives lower bounds for the number of summands there.
   * Cause, in `21_top.primitive_idempotents`: a random element is used to split only if *all* factors of its minimal
     polynomial are linear. CRT splitting would work along any coprime factorisation. Over ℚ (or `GF(p)`), elements of a
     matrix block `M_n`, `n ≥ 2`, almost never have a split minimal polynomial.
   * The same warnings occur in the sl_6 ω_3 run (§8.1; not refereed, 7 warnings in `env_A5_r3_321432543.log`).
   * The text must say that the decomposition is incomplete at these states.

**Minor**

4. **§7.3, "82 correction products are non-zero. These are where dots and `r^{±1}`-type coefficients enter the minimal
   complex."**
   * The stored minimal complex has **no dots at all** (0 of 524 basis terms; `R21b_minres` E).
   * Negative Laurent exponents are not caused by the corrections:
     * 143 of the 390 uncorrected components carry them (`R21b_onestep`). They come from the Serre idempotents, which
       contain `(r_2u_2)^{−1}`, `(r_2t_{21})^{−1}`, `(r_2t_{23})^{−1}`.
     * 42 of the 50 corrected components carry them.
   * Net effect of the corrections: 65 component changes (2 changed, 48 created, 15 removed). 82 is a count of
     non-zero products, not of components.
5. **§7.3, "`G` and `F` are chain maps, and `F∘G = id_min`, so the two complexes are homotopy equivalent (the elimination
   lemma)."**
   * A retraction alone gives no homotopy equivalence. The elimination lemma supplies the missing `G∘F ≃ id_brane`,
     which was not computed. The lemma's hypotheses were checked by the author's code: `d²_brane = 0` in summand form,
     and every pivot invertible. For the latter, `d·u = g_Y` was checked; with `End_0 = κ` this forces `u·d = g_X`.
   * So the statement is proved, but the text should name the lemma's homotopy as the reason.
   * An independent second proof is now available: see Claim 1 (comparison theorem).
6. **§7.3 never says where the acyclicity of the minimal complex comes from.**
   * "exact" in §7.3 means exact arithmetic. The commit message ("100 summands, exact, …") and the RESUME NOTES ("explicit
     exact minimal resolution") read as "acyclic".
   * Acyclicity is inherited from the brane: 20 §5 (Singular, all degrees, parameters 1, reproduced by R20), via the
     homotopy equivalence.
   * I have now established it directly (Claim 1).
7. **§7.4, "In sl_4 ω_2 it is forced (the 16 pivots of §7.3 are independent)".**
   * Independence of the pivots (no cross components) is not uniqueness of the choice.
   * In 12 of the 14 cancelling blocks there are 2–4 diagonal Serre summands for 1–2 twin summands (`R21b_types`), so
     the counts do not force which Serre summand cancels.
   * That each twin summand has an isomorphism component to exactly one of them was not shown.
   * True and checked: the cancelled diagonal summands are exactly one Serre summand at each of 16 Serre vertices, and
     both summands at each of the 8 twin vertices; nothing else is cancelled.
8. **§7.4, "6 occur only as divided powers".** Wrong as stated.
   * All 6 of these types occur at twin vertices (divided powers) **and** as Serre summands.
   * Since every twin summand cancels, they survive in the minimal resolution only through their Serre realisations.
   * Realisations of the 34 types: `{whole: 22, Serre + twin: 6, Serre only: 6}` (`R21b_types`).

**Cosmetic**

9. §7.1(b), "the recursion is exact on the whole cube": this means "no non-divisible component", not "acyclic". Reword.
10. §7.1(b): the two cyclic words tested (`1221122`, `2132213`) are not minuscule. So they test (c) (non-minuscule) as
    much as (b) (cyclic); neither Webster's theorem nor the cup setting suggests linearity there.
11. Memory figures: "killed at 12.5 GB" for `1221122`; the log shows a maximum RSS of 12 787 187 712 bytes (12.8 GB).
12. §7.3, "(A direct Laurent computation was attempted: klrw's invertible-parameter algebra over ℚ fails to construct …)".
    * Confirmed: `KLRWAlgebra(…, invertible_parameters=True)` raises `AttributeError: … no attribute '_R'`, over ℚ and
      over ℤ.
    * But `21_exact.py`, whose docstring says "over the Laurent ring … klrw arithmetic with invertible parameters", works
      at parameters 1. It failed in its own exact solve (`exact_A3_w2.log`: `ValueError: matrix equation has no
      solutions` in `coords`).
    * Fix the docstring, or delete the script.
13. §7.3, "By front 20 Lemma 1.1 this is equivalent to generic parameters".
    * As an isomorphism of complexes this needs (H1), i.e. κ algebraically closed (20 §1.1, post-referee).
    * Over ℚ only the numerical statements transfer.
    * The Laurent statement needs (H2). I verified (H2) for the stored complex: every component homogeneous, consistent
      vertex potential, and the 10 parameter degrees independent (rank 10).

## B. Claim 1 (§7.3) — the explicit minimal resolution of sl_4 ω_2

**What the stored object is.** `21_data/minres_A3_w2.json` holds:
* 100 summands `A·g_a` with `h = 0…8` counts `1, 6, 10, 24, 18, 24, 10, 6, 1`;
* 440 components with 524 basis terms. Each term is a braid word, a rational coefficient (at parameters 1) and the
  Laurent monomial forced by the multidegree. There are no dots.
* The idempotents are 60 × `e_s`, 20 × `(r_2·x)^{−1}ψψψ` (one term) and 20 × `e_s − (r_2·x)^{−1}ψψψ`, with
  `x ∈ {u_2, t_21, t_23}`.

**Independent checks** (`R21b_minres.py`). They use alg.py's algebra and klrw's product only; none of 21_top / 21_minres
is imported. Elements are Laurent objects, so the identities are checked over `ℚ[params^{±1}]` itself.
* (A) every `g_a` lives on one state and `g_a² = g_a`, over the Laurent ring;
* (B) every component lowers `h` by 1, lies in `e_{s_a}Ae_{s_b}`, and satisfies `g_a x = x = x g_b`;
* (C) **`d² = 0` over the Laurent ring** (0 of 1899 length-2 paths non-zero) and at parameters 1. Negative control (one
  component doubled): `d² ≠ 0` at 5 places, `minres_neg.log`;
* (D) every component is homogeneous for the full multigrading, and the degrees come from a consistent potential. Every
  component has `q`-degree 1, `Δ_q = h`, idempotents have degree 0, and the parameter degrees are independent.

This confirms what §7.3 says was "not re-verified separately": the Laurent lift is a complex. The text can now say so.

**Which ring** (`R21b_minres` E). Exponents in the components range over `r_2^{−3…2}`, `t_{21}^{±1}`, `t_{23}^{±1}`,
`u_2^{−1…2}`; 187 component terms and 40 idempotent terms have a negative exponent.
* A diagonal rescaling of the summands by Laurent monomials could make all *components* polynomial (Bellman–Ford on
  the difference constraints).
* The Serre idempotents cannot be made polynomial this way: they are invariant under the rescaling and need
  `(r_2u_2)^{−1}` etc.
* So the complex lives over the Laurent ring, or any ring in which `r_2, u_2, t_21, t_23` are invertible, and **not over
  `ℚ[r,t,u]`**. The text claims nothing over `ℚ[r,t,u]`, which is correct; it should say this explicitly.

**Exactness** (`R21b_exact.py`; independent of the brane and of the elimination maps).
* Setup: at a state `s`, `e_sAe_t` is free over `S_s = ℚ[x_{1,1}, x_{2,1}, x_{2,2}, x_{3,1}]` on the two klrw basis
  braids. klrw stores dots at the left end; I checked this on `W2 2 2 1 3 W2`. Then `e_sAg_a = coker(R_{1−g_a})`, so
  `e_sP_•` is a complex of finitely presented `S_s`-modules, and Singular computes its homology in all degrees.
* At **all 180 states** of the block, parameters 1:
  * `d² = 0` on the presented complexes;
  * `H_h = 0` for every `h = 1…8`;
  * `H_0` is non-zero only at `W2 2 1 3 2 W2` and `W2 2 3 1 2 W2`, one-dimensional at each.
* Negative controls detected:
  * dropping `Φ_8` makes `H_7 ≠ 0` at 180/180 states;
  * doubling one component breaks `d² = 0` at 180/180 states.
* Why `H_0` is the simple `L`:
  * `H_0` is a quotient of `P_0 = Ae_{W2 2 3 1 2 W2}`, whose `End_0` is one-dimensional (local), so `P_0` has a unique
    simple top.
  * `H_0` is simple, because the crossing between the two states (`1` past `3`, `ψ² = 1`) is invertible.
  * So `H_0 = top(P_0) = L`, the module of 20 §5.
* Hence the stored complex is a projective resolution of `L`:
  * at parameters 1 over ℚ;
  * over any field ⊇ ℚ with non-zero parameters (ranks; for an isomorphism of complexes, (H1));
  * and, gradewise, over the Laurent ring (20 Lemma 1.1(b), with (H2) verified above). There it resolves `L_R`, free of
    rank one over `R` at the two states, which is not a simple module.

**Minimality** (`R21b_minres` F).
* `dim (g_aAg_a)_0 = 1` for all 100 summands, so each `Ag_a` is indecomposable with `End_0 = κ`.
* For every component `a → b`, every braid `s_b → s_a` has `q`-degree ≥ 1, so `(e_{s_b}Ae_{s_a})_{−1} = 0`. Hence no
  component is invertible.
* "Minimal" therefore holds for a trivial degree reason, stronger than the positivity argument of §1.
* Together with exactness, the stored complex **is** the minimal resolution of `L`. Linearity and the terms of §2.2 then
  follow by uniqueness from R21's independent top-complex computation.

**Homotopy equivalence with the brane.** It is proved, not only supported by a rank count:
* (i) the author's computation, `F`, `G` chain maps with `F∘G = id_min`, plus the elimination lemma for `G∘F ≃ id`
  (error 5);
* (ii) independently, the comparison theorem: both complexes are bounded projective resolutions of `L` (mine above;
  the brane's by 20 §5 and R20, with the same `H_0` class).

Both routes work at parameters 1. Since all the data are homogeneous, the result transfers gradewise to the Laurent ring.

**The one-step formula** (`R21b_onestep.py`; the brane is loaded with the project loader `15_load`). For surviving
summands, I compared `d_min(a → b)` with `g_a d_brane g_b`:
* **390 of the 440 stored components coincide exactly over the Laurent ring**. So there the stored Laurent monomials are
  the brane's own parameter monomials.
* 65 pairs are corrected (2 changed, 48 created, 15 removed).
* **Every correction is supported on a path `v(a) → v_X ← v_Y → v(b)`** through a pair of vertices that both have
  cancelled summands.

This is consistent with `d_min = d_SS − d_{S,X}·U·d_{Y,S}`. I did not recompute the values of the corrections. They rest
on the author's run, whose checks ("cross components 0", chain maps) are in `21_logs/minres_A3_w2.log`. I also did not
check "12 envelope-internal δ₀ moves, 4 order-1 gluing components" (the log only records same/different envelope).

## C. Claim 2 (§7.4) — the alternating formula and the combinatorics

* **The formula**: see error 2. In short:
  * it is a consequence of linearity together with Euler-characteristic invariance;
  * it is not equivalent to linearity, not a theorem, and not a closed form;
  * it is computed correctly on all blocks of the three cases (`R21b_types`).
* **The survival table** (vertices by the offsets of their summands) is reproduced exactly for sl_4 ω_2, D_4 ω_1 and
  sl_5 ω_2.
* **The cancellation rule**: wrong for ±2 (error 1). "Forced" is unsupported (error 7). "Always a Serre summand adjacent to
  an adjacent-twin vertex" is correct for sl_4: 16 Serre vertices lose one summand, the 8 twin vertices lose both.
* **Types as words**: 22 / 6 / 6 correct as numbers; the description of the middle 6 is wrong (error 8).
* **Guess 1** (canonical-basis count) is correctly reported as untested beyond the counts. I did not recompute the Kostant
  numbers 45 and 169.
* **Guess 2**:
  * correctly marked refuted;
  * "every Ext polynomial is palindromic in `s`" holds for all lists in `types.log`;
  * `z_T + 2deg_s ≤ top` is a harmless observation.

## D. Claim 3 (§7.1–7.2) — what is established beyond multiplicity two

* The text says "undecided" throughout §7.1–7.2 and the Round-2 Status, and does not claim linearity anywhere. That is
  correct.
* The vertex-level data agree with the logs:
  * `1221122`: `Δ_q − h` takes the 12 values −10…1;
  * `2132213`: `{0: 64, −2: 64}`;
  * D_5 ω_1: `Δ_q = h` at all 2560 vertices, 1408 states, 1172 with non-trivial `End_{≤0}`;
  * `d² = 0` for both cyclic envelopes.
* What is actually established: `d² = 0` and the vertex-level degrees, nothing about the minimal models.
* D_5 ω_1's decomposition is incomplete (error 3). sl_6 ω_2 was not attempted, as stated.
* Two cautions for a fixer:
  * "vertex-linear" (`Δ_q = h`) is far from "linear": in all computed cases about half the summands sit off-diagonal
    before cancellation;
  * the cyclic words tested are non-minuscule (error 10).

## E. Claim 4 — literature inputs and their hypotheses

* **BLPW arXiv:1010.2001, Lemma 8.25.** It applies to the ω_1 block through the identification Prop. 2.1(3) (checked by
  R21) with the A1-deleted algebra of `n+1` generic affine hyperplanes. Hypotheses, matched:
  * a real (rational) arrangement: take parameters 1;
  * transport to other non-zero parameters by 20 Lemma 1.1, which needs (H1);
  * Koszulity is invariant under field extension.
  * So it gives: the ω_1 block is Koszul over any field of characteristic 0 with non-zero parameters.
  * It gives nothing over `ℚ[r,t,u]`. Over the Laurent ring "Koszul" has no meaning, because `B_0` is not semisimple.
  * Two precisions are missing in §0, §5 and the Status:
    * "ω_1" there means **`sl_{n+1}` ω_1** (the 02 setting). The `D_n` ω_1 branes, also called "ω_1" in §2.2 and §7.2,
      are not covered;
    * the claim should be stated over a field.
  * R21 noted that a later arXiv version corrects the proof of Lemma 8.25; cite that version.
* **Webster arXiv:1409.4461, Thm 5.5.**
  * It is a statement about the cyclotomic `T^λ` with geometric parameters.
  * Its hypotheses fit: `λ = (ω_k, ω_k^*)`, both minuscule, and non-zero parameters are equivalent to the geometric ones
    by Remark 1.2 / Lemma 1.1.
  * But the cup is resolved over the non-cyclotomic `T̃^λ`: the brane has states with black strands left of `W_L`. Thm 5.5
    therefore does not apply.
  * The text says this correctly (§0(4), §5).
* **Aganagic arXiv:2105.06039, §5.4.** It is presented as the physics expectation, which is correct; the text flags
  that it was read only through a summary. Nothing in §7 depends on it.
* **"One red strand pair".** Every computed case has exactly the two red strands `W_L, W_R`, and Prop. 2.1 is set up for
  that. No literature input is used beyond this case.

## F. Were R1–R6 repaired?

| point | status |
|---|---|
| R1 (Koszul-space match ≠ evidence; Lemma R1) | **Repaired.** Lemma 4.4 has a correct proof (I re-checked (b): `K_h = (V⊗K_{h−1}) ∩ (R⊗V^{⊗h−2})`). Consequences restated in §0 and §4.4. *Leftovers:* the Prop. 2.3 header still says "[computed, n ≤ 4; shape n ≤ 7]" although (1) and (2′) are now proved for all n. §4.2′ "Consequence" keeps the old BGS paraphrase and the tag "[computed + literature, from memory]" behind the annotation; replace them instead of annotating. |
| R2 (BLPW Lemma 8.25) | **Repaired** in §0, §5 and the Status. *Leftover:* §5 "The gap for this project" is not annotated for ω_1. Also "type A" is missing (§E). |
| R3 (Ext-polynomial shape false) | **Repaired** (§0, §2.2, §6 item 2, §7.4, Status). |
| R4 (exchange terms) | **Repaired** by annotation in §0, §3.2 and §6. |
| R5 (positivity range) | **Repaired** (§2.2). |
| R6 (verdict tone) | **Repaired** (§0, §6(i)). |
| C1, C2, C6–C9 | applied. |
| C3 ("the only grading") | applied in §0; *not* in §3.1 ("the only grading in which the parameters have degree 0 is the `q`-grading"). |
| C4 (a field is needed) | *not applied* in the statements of Prop. 2.1 and 2.2 ("Over `R` or generic `κ`": indecomposable / minimal / `dim Ext`) and in §0 ("equivalently over the Laurent ring"). |
| C5 | applied in the revision notes and §4.4. In §4.2′ the old text remains (see R1). |

## G. What I verified independently, and how

| test | script / log | code used | outcome |
|---|---|---|---|
| idempotents, components in `g_aAg_b`, `d² = 0` over `ℚ[params^{±1}]` and at 1; negative control | `R21b_minres.py` / `minres.log`, `minres_neg.log` | alg.py + klrw products; own Laurent bookkeeping | all pass; control detected |
| full multigrading homogeneity, potential, `Δ_q = h`, parameter-degree rank | same | klrw degrees | pass; rank 10 |
| which ring: Laurent exponents, dots, polynomial rescaling | same | — | Laurent only; no dots |
| minimality: `dim(g_aAg_a)_0`, no invertible component | same | klrw basis braids (`braids_by_states`) | `{1: 100}`; no degree −1 maps back |
| exactness and `H_0`, all 180 states, all degrees, parameters 1; two negative controls | `R21b_exact.py` / `exact.log`, `exact_neg.log` | klrw + Singular (`modulo`, `std`, `reduce`, `vdim`) | exact; `H_0 = L`; controls detected |
| support of the one-step corrections; Laurent monomials vs the brane's | `R21b_onestep.py` / `onestep.log` | klrw + project loader `15_load` (brane) | 390 identical, 65 corrections all supported |
| §7.4 bookkeeping: offsets, block shapes, survival table, realisations, "forced" | `R21b_types.py` / `types.log` | pure Python on `top_*.json` (numbers reproduced exactly by R21) | errors 1, 2, 7, 8 |
| D_5 ω_1 decomposition | read `21_logs/dual_D5_w1.log` | — | 4 unsplit, non-local corners (error 3) |
| klrw invertible-parameter algebra | scratch test | klrw | fails to construct (`_R`), as the text says |

None of my checks reuses the author's multiplication or linear-algebra layer (`21_top.Lin`). The one-step test uses the
front-15 loader, as fronts 20 and R20 do. Not checked: the values of the corrections, the 132/658 summand form of the
brane, the Kostant counts.

## H. Repairs for a fixer

1. §7.4: replace the cancellation rule by the §2.2 version ("against a summand one degree away whose normalised offset is
   one closer to 0"). Mention the ±2 summands of D_4 ω_1 (12) and sl_5 ω_2 (16), and the blocks without a diagonal
   summand.
2. §7.4, first bullet: "implied by linearity (and Euler-characteristic invariance); not equivalent; a consistency check,
   not a closed form". Fix `21_types.py` to test all blocks, not only the non-zero rows. In §8.2 item 2, say that the
   formula is used only after the off-diagonal cancellation.
3. §7.2: report the 4 unsplit, non-local corners of D_5 ω_1 (dim 253). Call the counts "idempotents found (incomplete at 4
   states)". Fix the splitter: CRT along any coprime factorisation, not only fully linear ones. Note that §8.1 is affected
   too.
4. §7.3:
   * state that the minimal complex is **acyclic with `H_0 = L`**. This is now checked directly (`R21b_exact.py`: all 180
     states, all degrees, parameters 1), and it also follows from 20 §5 via the homotopy equivalence;
   * replace "the Laurent lift was not re-verified" by the direct check (`R21b_minres.py`);
   * say that the complex is defined over the Laurent ring (idempotents with `(r_2u_2)^{−1}`, `(r_2t_{21})^{−1}`,
     `(r_2t_{23})^{−1}`) and not over `ℚ[r,t,u]`;
   * correct "where dots and `r^{±1}` enter": there are no dots; negative exponents come mostly from the idempotents;
     the corrections change 65 components;
   * for the homotopy equivalence, cite the elimination lemma's homotopy, or the comparison theorem.
5. §7.4: "6 types occur only as divided powers" → "6 types never occur as a whole vertex projective; they occur both as
   divided powers and as Serre summands". Replace "forced" by "found; the counts do not force it in 12 of 14 blocks".
6. §0, §5, Status: "ω_1" → "`sl_{n+1}` ω_1" in every BLPW statement. State Koszulity "over a field (char 0) with
   non-zero parameters". Cite the corrected arXiv version of BLPW Lemma 8.25.
7. Cosmetic: errors 9–13 of §A; C3 in §3.1; C4 in Prop. 2.1 and 2.2; the Prop. 2.3 header; §4.2′ (replace instead of
   annotating); the docstring of `21_exact.py`.
