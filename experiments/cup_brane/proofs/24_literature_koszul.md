# 24 — What the literature proves about Koszulity of the cup's algebra and about the geometric model (Conjecture 23.2.1)

## REVISION NOTES (after R24b, the referee report `R24b_referee.md`; fixer = round 3, 2026-11-30; changed text marked "[after R24b]")

All items of R24b's repair list (§10 there, 1–9) are applied; I decline none. Two go further than asked (E1, E2). Sources
re-read for this round from fresh arXiv TeX (session scratchpad, never executed): Brundan 2305.05122 §11, Webster
1611.06541 v2026-08 (`lem:E-filtration` and the data before it, l. 2630), 1409.4461 (proof of `alg-bla`), KIHRT 1309.3796
(`fin-dim`, `tilde-iso`), Khovanov–Lauda 0803.4121 §3.
* **E1 (finiteness of the resolution) — now derived, not assumed** (new Lemma 24.23, §8.3). `pd_{T̃} L ≤ gl.dim T^+ +
  ℓ(0) < ∞`: Brundan's Lemma 11.1 (`step`) applied to Webster's graded triangular basis bounds `pd_{T̃} T^+` (in Brundan's
  terms `T^+` is a Δ-layer of the maximal weight), KIHRT `fin-dim` gives `gl.dim T^+ < ∞`, and a change-of-rings inequality
  does the rest. The referee's route (Thm. 11.6 = `birdie`) I checked against the TeX: it needs every Cartan algebra `A_β`
  of the triangular basis to have finite graded global dimension; for Webster's basis `A_β` is the steadied quotient of the
  Levi datum of the stratum `β` (spanned by `ι_β(A̲_0)`), and I could not verify this. So `birdie` is **not** used, and
  "`gl.dim T̃_ν < ∞`" stays [open]; it is not needed. Lemma 24.21: finiteness by Lemma 24.23; (SD) stated up to shift (the
  shift is forced, R24b §2.2.6); the referee's shorter proof (R24b §2.2.7: self-duality ⇒ the multiplicity table is
  symmetric under `h ↦ 2N − h`; positivity then gives linearity) added as the main proof. Conjecture 24.22 needs no
  finiteness hypothesis.
* **E2 (all chambers; mod p → characteristic 0).** "Verified in all chambers (20 000 random `ξ`)" is replaced by R24b's
  exact enumeration of all 62 / 3300 / 3300 regions (`checks/R24b_regions.py`): `|Irr T^ξ| = |W/W_P|` in every region,
  quotient constant on Weyl chambers, exactly `|W|` quotients, unions 33 / 113 / 131. New §6.5 writes the reduction-mod-p
  argument in full. Its general input — linear independence of the characteristic-0 characters of the simple `T̃`-modules —
  is a theorem for KLR algebras (Khovanov–Lauda, arXiv:0803.4121, Thm. 3.17) but I found it for `T̃` in none of the sources
  read: **[open]**. For sl_4 ω_2 and D_4 ω_1 it is bypassed. Lemma 24.24 and `checks/24_char0transfer.py` use 21's vertex
  data, which are certified in characteristic 0, and two finite checks. They show that the mod-p characters used by
  R24b are the characteristic-0 ones. So (†b)_ξ for every chamber, the `|W|` quotients and the unions 33 / 113 hold in
  characteristic 0 **[proved, given computations]**. sl_5 ω_2: mod p only (no characteristic-0 certificate exists in the
  project). Cor. 24.17.2, §0, §6.1 Remark, §6.3, Status relabelled.
* **E3** (Lemma 24.14(3), §6.3, Remark 24.8): 1611.06541 *asserts* (†) "for the ADE quiver case in [Webqui, Th. 5.1]"
  (l. 2630 of the v2026-08 TeX), for its arbitrary `ξ`; the cited proof gives (†a), and (†b) only for the tensor-product
  chamber (and its opposite by symmetry). My round-2 wording "in none of the sources read" is corrected to "claimed, not
  proved".
* **E4** (Lemma 24.14(1)): the proof of 1409.4461 `alg-bla` is, in the source's words, "only a sketch" (checked in the TeX).
* **E5, E8** (Lemma 24.12): it characterises the loadings that *split* unsteadily; `I^ξ` also contains idempotents isomorphic
  to them; a sentence on the `∞`-strand; the sign convention against 1409.4461 §5.1.
* **E6** (§6.3): the Levi datum splits into unframed factors (automatic) and one framed factor; only the framed factor needs
  the pO check.
* **E7** (§8.2 (b1)): "Strong form" relabelled [heuristic]; R24b's remark (`T̃` is not Gorenstein over its centre) added.
* **E9** (Lemma 24.18): the stabiliser parabolic is renamed `Q_J`.
* §8.2 (c): `S ↪ ∇_S` stated. Prop. 24.19: the shift `⟨2N⟩` is forced by Prop. 24.6 (R24b §2.1), recorded.
* §8.3, Conj. 24.22, Status: R24b's independent confirmation of (SD) for sl_4 ω_2 (all 180 states, fibre criterion, its
  own `⋆`, no Singular), (SD) at sampled states for D_4 ω_1 and sl_5 ω_2, and palindromic Ext polynomials in all three
  cases — each labelled "computed by R24b". The sentence "Not tested for D_4 ω_1" is withdrawn.
* **Brundan's numbering.** R24 was wrong and the round-2 text right: `previousl` is Lemma 7.2 and 7.3 is Corollary
  `previousc` (R24b §3, from the TeX counters; I re-checked: one theorem counter per section).
* **New data** (21 §13, the sl_6 ω_3 cup, computed by front 21 in round 8; Status, Prop. 24.6, §7). There are 1120 types.
  The 39 types of `Irr T^±` have exactly the Schubert Ext polynomials of `Gr(3,6)`, a confirmation of Prop. 24.6 on new
  data. Every Ext polynomial is symmetric about `h = 9`. **Chamber count, against §7's 883 (on record since round 2):**
  `checks/24_vertexchambers.py` uses the vertex-state supports of the 1120 types. Exactly **883** types are steady for
  some generic `ξ`, and **237** are unsteady for every `ξ`. Since vertex states form a subset of each support, 883 is
  an upper bound for the number of chamber types and the 237 are extra types **[computed; characteristic 0]**. 92 of
  the 720 Weyl chambers are settled by the vertex data, and they give a lower bound of 393. The same method gives 33 /
  113 / 473 for sl_4 ω_2 / D_4 ω_1 / sl_6 ω_2, which is `C(g, ω)` in each case and the exact answer where it is known.
  **Agreement.**
* One precision (not a disagreement) to R24b §2.2.7: (SD) *implies* the symmetry of the multiplicity table; the symmetry is
  its numerical shadow, and I do not claim the converse.
* *[After R25 (E3); added by 25's round-2 fixer, the only change to this file in that round:]* one paragraph after the
  proof of Lemma 24.23 ("Same route as 25 Prop. 25.5"). Lemma 24.23 and 25 Prop. 25.5 now cite the same route: Brundan
  Lemma 11.1 + change of rings, which is Brundan Lemma 11.2 at `λ = 0`, with `A_{≥0} = A_0 = T^+`. Step 3's "the
  Noetherian … hypotheses enter only from Lemma 11.2 on" is corrected there: the Noetherian hypothesis enters from
  Lemma 11.3 (`lugs`) on (checked in the 2305.05122 v2 TeX).

## REVISION NOTES (after R24, the referee report `R24_referee.md`; fixer = the round-2 agent, 2026-11-30; changed text marked "[after R24]")

All ten items of R24 §7 are applied; I agree with every point. Brundan arXiv:2305.05122 §7 I read myself this round (TeX
source, session scratchpad), so E2(c),(d) is now first-hand. Where the repair is:
* **E1** (§0 item 1, §1.1, §5 L1): `A ≅ T̃ ⊗ κ` now rests on the explicit rescaling of 21 Remark 1.2 (over `ℚ` and over the
  Laurent ring `R`); 20 Lemma 1.1 is cited only for algebraically closed `κ` (its (b) is gradewise only). Added: the
  project's `q`-grading is Webster's KLRW grading (R24's check of the F21c `cd` table).
* **E2** (Thm. 24.4): the chain is now `thm:wKLR` (framed group) → WebwKLR 3.5 / 1409.4461 §5.1 → `thm:steadied` (its
  unconditional first sentence) → `lem:stratification` at `β = 0`, with the Tor argument (Brundan `previousl`, not only
  Lemma 7.4 = `mercedes`; by the TeX counters `previousl` is Lemma 7.2, R24 says 7.3 — one small correction to R24) and the
  remark on the reversed orientation of the strata. (†′) is no longer used there.
* **E5** (Thm. 24.2, 24.4): base change from `ℂ` to `κ ⊇ ℚ`, and the remark that the project's data are mod p.
* **E6** (Lemma 24.3, Application): Verdier self-duality is no longer asserted. What is proved: the lemma, and the symmetry
  hypothesis *for the self-dual normalisation* given that every simple is `⊛`-self-dual up to shift; what is computed: every
  character is palindromic and the constant of the lemma is 0 (R24 §3.1).
* **E3** (Prop. 24.1, 24.6, Cor. 24.7, Status): the referee's data tests are recorded, labelled "computed by R24".
* **E4** (Thm. 24.10): "`(B^!)e_L = ⊕_T Ext^*(L, L_T)` iff the minimal resolution of `L` is linear"; in general only the
  diagonal part.
* **E7** (Remark 24.8): (†′) moved to the Koszulity input; the remark is now superseded by §6 (new).
* **E8** (Remark 24.9): "in Webster's grading". **E9** (§3.4 (K)): dimension vector vs framing separated; the two (†)'s.
  **E10** (§3.4): the `sta-res` reduction labelled [heuristic].
* Table under Prop. 24.6: `E_7 ω_7` = 15 302 509 types (R24 `R24_counts.py`).
* 23 §2's representative-state observation holds on the left only (R24 §3.1): noted at Cor. 24.7.

New in this round (Part B, §§6–8): the chamber quotients for every stability, what is a theorem about them and what is not
(§6); counts of the chamber types for every minuscule pair (§7); the extra types and an argument (Calabi–Yau property of
the cup + positivity) that would give linearity at *every* type (§8).

## RESUME NOTES (keep up to date; saved after every finished item)

* **Round 3 (after R24b), 2026-11-30, fixer.** Read README_FOR_PROVERS, R24b in full, 24 in full, 21 §13. Fresh TeX
  (session scratchpad, never executed): Brundan 2305.05122 (§11 "Homological dimensions": `step` = Lemma 11.1, `birdie` =
  Thm. 11.6; Def. 1.1 `raspberries`), Webster 1611.06541 v2026-08 (`lem:E-filtration` and the data before it),
  Khovanov–Lauda 0803.4121 (Thm. 3.17), KIHRT 1309.3796 (`fin-dim`). **Prediction for `checks/24_vertexchambers.py`,
  recorded 03:20 before its first run on sl_6 ω_3:** from the vertex-state supports of 21's 1120 types, every generic `ξ`
  keeps exactly 20 types, the kept set is constant on each of the 720 Weyl chambers (720 distinct sets), and the union is
  **883** — the number `C(sl_6, ω_3)` already on record in §7 (prediction of 2026-11-30, round 2).
* 03:40 computations DONE. `24_vertexchambers.py` (logs `24_logs/vertexchambers_{A3_w2,D4_w1,A5_w2,A5_w3}.log`): union
  33 / 113 / 473 / **883** = `C(g, ω)` in all four (exact LP); the per-chamber part of the prediction failed for a
  reason of method (vertex states see too little of a support; also in sl_4 ω_2, where the full answer is known) — 14 / 84 /
  100 / 92 Weyl chambers settled. `24_char0transfer.py` (logs `24_logs/char0transfer_{A3_w2,D4_w1}.log`): (α), (β), (γ)
  hold. Finiteness (E1): derived from Brundan Lemma 11.1 (`step`), not from `birdie`. Next: the text repairs.
* 04:10 **Round 3 DONE.** All R24b repairs applied (REVISION NOTES after R24b); new: Lemma 24.23 (finite pd), §6.5
  (mod p → char 0, Lemma 24.24, Cor. 24.25), §7 vertex-data comparison (883 agrees as the upper bound), §8.3 R24b evidence,
  Status "Round 3". If resumed: (1) the characteristic-0 certificate for the sl_5 ω_2 cup (21's round-8 pipeline + trace
  test on `22_data/brane_A4_w2_canon.json.gz`) would make Cor. 24.25 cover it; (2) characters of the sl_6 ω_3 simples
  at non-vertex states would close `393 ≤ |𝒞| ≤ 883`; (3) R24b's all-state (SD) runs for D_4 ω_1 / sl_5 ω_2 (≈10.5 h each);
  (4) (LI) for `T̃` from KIHRT `tilde-SS` + Khovanov–Lauda 3.17; (5) finite global dimension of Webster's Cartan algebras
  `A_β` (would give `gl.dim T̃_ν < ∞` via `birdie`).
* **Round 2 (after R24), 2026-11-30.** Part A (R24 repairs, all ten items + Lemma 24.11 note) DONE 01:45. Part B in
  progress: see the round-2 notes at the end of this list.

* 2026-11-29 23:40, start. Read: README_FOR_PROVERS; 21 (all REVISION NOTES, RESUME NOTES, §§0, 1 incl. Remarks 1.1, 1.2,
  §4 incl. Lemma 4.4 = R21 Lemma R1, §5, §6, §12, Status); 23 (REVISION/RESUME NOTES, §§0–2, §9, §10, §12, §§15–16.1).
  Method: arXiv TeX sources downloaded into the session scratchpad (one directory per paper, never executed), theorem
  environments read with grep/sed; statements quoted with their labels. Three sub-readers (Aganagic I/II + ADLSZ; GT-module
  literature; KTWWY, KWWY, BLPW I/II) read the remaining sources and reported; their reports are used **as reported**
  and marked so. The core sources (Webster 1611.06541, 1409.4461, 1309.3796, 1209.2463; KTWWY `co:tilde-main`,
  `co:main`; BLPW II §9.1) I read myself.
* Items done (all written below): §1 parameters and dictionary; §2 source by source; §3 question 1 (verdict (c), with a
  proved partial result Prop. 24.6); §4 question 2; §5 proof plan; Status. No computation was run (none needed).
* If resumed: (1) read Webster–Weekes–Yacobi's quantum Mirković–Vybornov paper to settle link L3 of §5 in type A;
  (2) check whether (†) of 1611.06541 is proved for every generic stability ξ (needed for Remark 24.8);
  (3) the identification (α) of Cor. 24.7 (cup ↦ trivial module under Brundan–Kleshchev) written out in full.
  *[after R24: item (2) is answered in §6.3 — the stability-free half of (†) is proved in 1409.4461, the half that depends
  on ξ is not, for ξ outside the two extreme chambers.]*
* Round-2 notes (Part B). Sources read this round, TeX in the session scratchpad, never executed: 1611.06541 v6 (§§KN,
  character sheaves, algebraic-O, Coulomb-O), 1409.4461 (§§2.5, 4.2–4.4, 5.1: `alg-bla`, its proof, Maffei's isomorphism and
  the equivalence of the categories O for different stabilities), 1209.2463 §2.6 (definition of the steadied quotient) and
  the Crawley-Boevey theorems, 1309.3796 (`tilde-iso`, `serre`, the Frobenius theorem on `𝔖L_co`), Brundan 2305.05122 §7,
  KWWY 2203.12429 `thm:O-steady`.
* Round-2 computations: `checks/24_chambercount.py` (log `24_logs/chambercount.log`; prediction 33 / 131 / 113 recorded in
  its docstring before the run: confirmed), `checks/24_extraA.py` (log `24_logs/extraA.log`; predictions 34/143/561/2122
  and 33/131/473 confirmed). **Prediction for `checks/24_selfdual.py`, recorded 2026-11-30 02:20 before its first run:** the
  `⋆`-dual of the sl_4 ω_2 minimal resolution (23 §16.1) is exact in every homological degree `≥ 1` at all 180 states,
  with `H_0` one-dimensional exactly at the states where the cup lives — i.e. `RHom_A(L, A) ≅ L^⊛[−8]`. *(The recorded
  text also said "the 6 states W2 w W2"; that number was a slip — the cup lives at 2 states.)* **Result (02:50): confirmed**
  (§8.3).
* Round 2 status (03:00): Part A done; §6 (chamber quotients), §7 (counts), §8 (extra types, Serre-duality criterion,
  self-duality test) written; Status updated. Remaining if resumed: (1) check that the simple `M'` of `lem:unstable-induce`
  lies in the Levi datum's pre-category O (closes (†b)_ξ for all chambers, §6.3); (2) test (SD) for D_4 ω_1 on a sample of
  states; (3) route (b1): flatness of the quantised Coulomb branch over its GT subalgebra and the comparison of Ext in the
  weight category with Ext in all modules.

**Notation.** `A` = the project's algebra at generic parameters (a field `κ` of characteristic 0, all `r_c, t_{cc'}, u_c`
non-zero), weight space `ν = ω + ω^*` of the two-red-strand algebra (`W_L` labelled `ω`, `W_R` labelled `ω^*`). `T̃ :=
T̃^{(ω,ω^*)}_ν` (Webster's non-cyclotomic tensor product algebra). `Γ_+ ⊂ T̃`: the two-sided ideal generated by the
idempotents of states with a black strand left of `W_L`; `Γ_-`: same with "right of `W_R`". `T^+ := T̃/Γ_+` (the cyclotomic
algebra `T^{(ω,ω^*)}` of Webster), `T^- := T̃/Γ_-`, `T^0 := T̃/(Γ_+ + Γ_-)`. `L` = the cup (simple, non-zero only at states
with every black strand between the two red strands; 20 §5, 21 §1). `X = G/P_ω`, `N = dim X`, `Λ ⊂ T^*X` the GT zero fibre
of 23 §2. `B` = basic algebra of `T̃`, regraded so that it is non-negatively graded (21 §12.0), `B^!` its quadratic dual.
Labels: **[lit]** theorem in the literature (citation), **[proved]** full argument here, **[expected]** (reason given),
**[open]**. "As reported" = read by a sub-reader, not by me.

## 0. Answers in brief

**Round 2 (after R24), in brief — details in §§6–8.**
* *Every stability chamber.* For every generic stability `ξ` the steadied quotient `T^ξ` (explicitly: a state is killed iff
  a prefix of its left black word has `ξ < 0` or a suffix of its right black word has `ξ > 0`, Lemma 24.12) is
  homologically embedded in `T̃` and contains the cup — unconditionally (Theorem 24.13). `T^ξ ≅ T^{w_0ξ}` by an explicit
  automorphism of `T̃`.
* *Koszulity of `T^ξ`* holds for every chamber, and with it linearity of the cup's resolution at all types of `T^ξ`,
  **given one hypothesis (†b)_ξ** (Theorem 24.16): the stability-dependent half of Webster's (†). The stability-free half
  (†a) and (✠) are proved in 1409.4461. (†b)_ξ is equivalent to `|Irr T^ξ| = |W/W_P|` (Lemma 24.15). *[After R24b
  (E2):]* R24b's exact enumeration of all 62 / 3300 / 3300 regions verifies this for every generic `ξ` of sl_4 ω_2 /
  D_4 ω_1 / sl_5 ω_2, with characters computed mod p. For sl_4 ω_2 and D_4 ω_1 these characters are the
  characteristic-0 ones (Lemma 24.24, §6.5), so (†b)_ξ holds there in characteristic 0 for every `ξ` **[proved, given
  computations]**. sl_5 ω_2: mod p only. In general (†b)_ξ is reduced to one check in Webster's framework (§6.3).
* *Counts* (§7): the chamber types number `C(g, ω) = Σ_{μ∈Wω} |W|/|W_{J(μ)}|` (33 of 34, 131 of 143, 113 of 124, …,
  44 929 of 97 301 for `Λ⁴ℂ⁸`, 732 949 of 15 302 509 for `E_7`): the chamber route covers a fraction that falls fast.
  *[After R24b:]* for sl_6 ω_3 the vertex-state supports of the 1120 types computed in 21 §13 give exactly 883 types
  that are steady for some `ξ` and 237 that are unsteady for every `ξ`, which agrees with the prediction 883
  (`checks/24_vertexchambers.py`; 883 is an upper bound, §7).
* *Extra types* (§8): intersections of translated Schubert varieties (sl_4 ω_2: `ℙ^1 × ℙ^1` = Schubert divisor ∩ opposite
  divisor; its state has a colour-2 strand outside each red strand, hence is unsteady for every `ξ`). Linearity at **every**
  type would follow from positivity and a Calabi–Yau/self-duality property of the cup (Prop. 24.19, Lemma 24.21); the
  self-duality `RHom_{T̃}(L, T̃) ≅ L^⋆⟨−8⟩[−8]` is **computed** (exact over ℚ) for sl_4 ω_2 (§8.3) and conjectured in general
  (Conjecture 24.22). *[After R24b:]* The finiteness of the resolution, which Lemma 24.21 needs, is now proved for
  every minuscule pair (Lemma 24.23). R24b confirmed (SD) for sl_4 ω_2 by an independent method at all 180 states. It
  also found (SD) at every sampled state of D_4 ω_1 and sl_5 ω_2 (2 + 96 and 5 + 32 states).

**Round 1:**

1. **Question 1 — verdict (c), open, with a theorem-level partial result.**
   * The project's parameters `r, t, u` are not geometric parameters: at non-zero values they are removed by the explicit
     rescaling of 21 Remark 1.2 *[after R24 (E1): not by 20 Lemma 1.1, which needs `κ` algebraically closed]*. The
     literature says the same: Aganagic II says `u` and `ħ` "may be set to 1 by
     rescaling" (as reported), and ADLSZ work over `ℂ[ħ, η]` with `ħ, η` formal (as reported). So `A ≅ T̃ ⊗ κ`, the
     **ordinary graded, non-cyclotomic, integral** KLRW algebra.
   * Geometrically it is the category of all **integral** weight (Gelfand–Tsetlin) modules over the quantized slice
     `Y^{ω+ω^*}_0(R)` at **generic integral** flavour `R` (KTWWY `co:tilde-main` + `ex:parity`). This is the most degenerate
     block structure. It is not a generic non-integral quantization: there the blocks split into KLRW algebras of covering
     diagrams, i.e. products (KTWWY `th:non-integral`, KWWY `lem:real-reduction`, as reported). Nothing in the project's
     algebra corresponds to that.
   * **Theorems:**
     * Positivity of `B` (Webster 1611.06541 `cor:pos-grading`). With Lemma 24.3, the offsets of 21 §12 are Webster's
       geometric ones up to a shift.
     * Formality and purity of the Ext-algebra presentation (1611.06541 Lemma in §cons-hodge-theory, `thm:formal`).
     * Koszulity of the cyclotomic quotients `T^±` (Webster 1409.4461 Thm. 5.5).
     * `T^±`-mod ⊂ `T̃`-mod is a homological embedding (1611.06541 `lem:stratification` + `thm:steadied` + 1409.4461
       Thm. 5.1).
   * **Proved here** (Prop. 24.6), for every simply-laced `g` and minuscule `ω`, including `Λ⁴ℂ⁸`, the half-spin
     representation of `D_6`, `E_6` and `E_7`: the minimal resolution of `L` is linear at the `2|W/W_P| − 1` types that are
     simples of `T^+` or of `T^-`. In type A, given the identification (α), their Ext polynomials are
     `t^{codim}IP(Schubert)` (Cor. 24.7).
   * **Open:** linearity at all other types (for sl_4 ω_2, 23 of 34), and Koszulity of `B`. The missing step, on the Higgs
     side, is that `D^b(pO) → D_{pO}` is a quasi-equivalence for the tensor-product pre-category O. By 1409.4461 Thm. 2.19
     this is *equivalent* to Koszulity, and nobody proves it.
   * `T̃` is not Koszul in every weight space (Remark 24.9), so any proof must use `ν = ω + ω^*`.
2. **Question 2.**
   * **Theorem** (1611.06541 `th:O-ff`, with 1409.4461 Cor. 5.4): `B^!-gmod ≅` the graded Higgs pre-category O. This is a
     category of strongly `G_v`-equivariant D-modules on the framed representation space; `B^!` is the endomorphism algebra
     of its projective generator.
   * GT modules are the `A` side, not the `B^!` side: integral GT modules over the quantized slice *are* nilpotent
     `T̃`-modules (theorem).
   * The project's candidate — `B^! ≅ Ext^*(⊕_T IC(K_T))` on `G/P` along `Λ` — is a Coulomb-side
     localization/symplectic-duality statement. It is not in the literature.
   * Against the numbers: #simples is a theorem on the KLRW side, and matched by `#components(Λ)` only by computation.
     `dim B^!` = 1668 / 47972 / 38450 and the arrows = KL μ-pairs (90 / 563 / 474) are matched only by the conjectural model
     (23 §5).
   * Schubert-constructible sheaves, parabolic O, and category O of the truncated shifted Yangian are all the cyclotomic
     part: they have `|W/W_P|` simples (6 for `Gr(2,4)`), so they are too small.
   * "Simple integral GT modules ↔ components of the GT nilfibre" is **not** a known statement. What is known is a
     Higgs-side bijection with orbits / IC sheaves (Webster 1904.05415, 2001.07584, as reported), plus counts.
3. **Question 3 — proof plan (§5).**
   * L1 [lit] and L2 [lit]: dictionary to integral GT modules.
   * L3 [expected; in type A a citation chain not checked]: localization on `G/P`.
   * L4a [proved here, Lemma 24.11]: SS ⊂ Λ.
   * L4b [open]: simples ↔ components.
   * L5 [open, the crux]: Ext over `A` = Ext in `D^b_c(X)`. It is known on the Schubert part, by Prop. 24.6 + BGS.
   * L6 [lit]: Ext = IH.
   * The plan goes through completely only for `sl_{n+1}` ω_1 (hypertoric; BLPW 1010.2001).

## 1. The algebra, its parameters, and the geometric dictionary

**1.1 Generic `r, t, u` is the ordinary KLRW algebra [project, refereed; confirmed by the literature].**
* *[Revised after R24 (E1).]* By 21 Remark 1.2, over any field `κ` with non-zero parameters, and over the Laurent ring
  `R = ℤ[r^{±1}, t^{±1}, u^{±1}]`, `A` is isomorphic to the standard KLRW algebra `T̃^{(ω,ω^*)}_ν` (base-changed). The
  isomorphism is an explicit generator-wise rescaling, homogeneous for the full multigrading, which needs no roots of the
  parameters: `ψ_{cc} ↦ ψ_{cc}/r_c`; dots rescaled along the Dynkin tree with `λ_c/λ_{c'} = −t_{c'c}/t_{cc'}`; one crossing
  direction per coloured pair and one red–black direction absorb the remaining scalars. It works because the project's
  algebra is literally the KLRW algebra with `Q_{cc'}(u, v) = t_{cc'}u + t_{c'c}v`, nilHecke constant `r` and red bigon `u x`;
  the braid defects `r t`, `r u` of README_FOR_PROVERS are the ones these force. 20 Lemma 1.1(a) gives the same only under
  its hypothesis (H1) (e.g. `κ` algebraically closed; over `ℚ` its character method fails, as its own post-referee remark
  says), and 20 Lemma 1.1(b) over `R` is a gradewise identification of vector spaces, not an algebra isomorphism; both are
  superseded by 21 Remark 1.2 here.
* *Grading [after R24 (E1); checked by R24].* After specialising the parameters the only surviving gradings are multiples
  of the `q`-grading (21 Remark 1.1). The `q`-degrees used by the project (`checks/F21c_positivity.py`, table `cd`) — dot 2,
  same-colour crossing −2, adjacent-colour crossing 1, non-adjacent 0, red–black 1 if the colours match and 0 otherwise — are
  exactly Webster's KLRW degrees for minuscule fundamental red labels. So Webster's positivity and Koszulity statements are
  statements in the project's grading. "Koszul" is meant over a field only (over `R` it is undefined).
* So the "deformed algebra over the field of fractions" is again `T̃ ⊗ ℚ(r, t, u)`. It has the same blocks, the same types
  and the same Ext; there is **no** smaller block structure.
* `r = 0` (Aganagic's `ħ = 0`) is the degenerate algebra.
* The literature agrees:
  * Aganagic II, l. 3921 (as reported): "Parameters u and ħ may be set to 1 by rescaling the algebra generators". His `ħ`
    is the nilHecke term and `u` the red–black bigon coefficient — the project's `r`, `u`. The `ħ = u = 0` algebra is "the
    algebra on the complement of the divisor".
  * ADLSZ 2406.04258, Fig. 1 (as reported): coefficients in `ℂ[ħ, η]`, red–black bigon `η x`, dot sliding `ħ`.
  * Neither has an additive shift (`x − z`).
* No paper read proves anything about Koszulity at `ħ = 0`.

**1.2 What the geometric parameters are [lit].**
* In Webster's and KTWWY's framework the quantization/flavour parameter is the set `R` of positions ("longitudes") of the
  red strands (and the integrality class of the GT weights). The scalars in the relations are not.
* *Generic integral* `R` means: integral, and the red strands far apart. KTWWY 1806.07519 `ex:parity`: "If `|r − r'| ≫ n + ℓ`
  for all `r, r' ∈ R`, then all idempotents with at most n black strands are parity. In particular … `P̃_μ = T̃_μ`." KWWY
  2203.12429 Lemma 8.15 (as reported) gives the precise bound `|φ_e − φ_{e'}| > Σ v_i`.
* In this regime the parity algebra is the whole of `T̃` — the project's algebra.
* Non-integral `R` (KTWWY `th:non-integral`, as reported): the weight-module categories are equivalent to modules over parity
  KLRW algebras "associated to the Dynkin diagram `I × X`", i.e. products, and `O^±_S` is trivial if `S` is not
  `R`-integral. KWWY `lem:real-reduction` and `prop:non-integral irrep` (as reported): every block is an integral block of
  a covering quiver.
* Webster's *canonical deformation* (1209.2463, §canon-deform and the Remark after `B-convolution`) — equivariance for the
  edge torus `G_m^{E(Γ)}` — is the genuine flavour deformation. The project's `r, t, u` are not it.
* **So every theorem below is about the integral, flavour-undeformed algebra.** This is exactly `A` at generic `r, t, u`.

**1.3 Dictionary [lit].**
1. *Geometric realisation.* Webster 1209.2463, intro Theorem: "the weighted KLR algebra associated to a quiver with
   integral weighting is the Ext algebra `Ext_{E_ν/G_ν}(Y, Y)`. If char `K = 0` then `Y` is semi-simple." For the
   Crawley-Boevey quiver of `λ_1 + ⋯ + λ_ℓ`, a weighting gives `T̃^λ ⊗ K[t]`, with steadied quotient `T^λ ⊗ K[t]` (intro
   Theorem). See also 1611.06541 `prop:ext-algebra`: `A_P ≅ Ext^•(L_P, L_P)^{op}`.
2. *Coulomb side* (KTWWY `co:tilde-main`, read): "There is an equivalence `Θ: T̃^R_μ-mod_nil → FY^λ_μ-wtmod`". The
   left side is the finitely generated modules on which the dots act nilpotently; the right side is all weight modules with
   integral weights over (a Morita-equivalent form of) the truncated shifted Yangian `Y^λ_μ(R)`, here `λ = ω + ω^*`,
   `μ = 0`.
   * KTWWY `co:main`: `Θ` restricts to `_±T_μ-mod ≅ O^±` and `_0T_μ-mod ≅` the finite-dimensional modules. KTWWY's `_+T`
     kills black strands left of all reds and `_-T` those right of all reds (KTWWY `parity.tex` conventions, as reported), so
     `_±T = T^±` and `_0T = T^0`.
   * KWWY 2203.12429 `co:wKLR` (as reported): the same for every quiver gauge theory and flavour.
3. *Counts.* KIHRT 1309.3796 `tilde-iso`: `K^0_q(T̃^λ) ≅ U_q^{−,ℤ} ⊗ V_λ^ℤ`. KTWWY `lem:tildeP-crystal` (as reported):
   `Irr(P̃^R) ≅ B(R) ⊗ B(∞)`. Hence #types = `dim(U(n^−) ⊗ V(ω) ⊗ V(ω^*))_0` (23 §10).

**Proposition 24.1 [proved, from KIHRT Lemma `lem:Lco-simple`].** `L` is the unique simple `T̃`-module annihilated by
`Γ_+ + Γ_-`. It is Webster's `L_co` (KIHRT §`sec:co-evaluation`), the simple categorifying the invariant vector. Via
KTWWY `co:main` it is the unique simple finite-dimensional weight module of the block. Moreover
`Irr(T^+) ∩ Irr(T^-) = {L}` and `|Irr(T^+) ∪ Irr(T^-)| = 2|W/W_P| − 1`.

*Proof.*
1. *`L` is killed by `Γ_±`.* `L` is non-zero only at states with all black strands between the red strands, so
   `e(s)L = 0` for every generator of `Γ_±`.
2. *What "killed by all `E_i`" means.* Let `S` be any simple killed by `Γ_+ + Γ_-`. Then `S` is a `T^+`-module of weight
   0. In KIHRT, `E_i` is the restriction to the idempotents with an `i`-strand at the right end: the proof of
   `lem:Lco-simple` identifies `Hom(P^κ_i, L_co) = 0` for `κ(2) < 2ρ^∨(λ)`, i.e. a black strand right of the second red
   strand, with `E_i L_co = 0`.
3. *`S ≅ L_co`.* Since `Γ_- S = 0`, `E_i S = 0` for all `i`. KIHRT `lem:Lco-simple`: "there is exactly one simple module
   over `T^{λ,λ^*}_0` killed by all `E_i`". So `S ≅ L_co`, and `S = L` gives `L ≅ L_co`.
4. *The intersection.* A simple lies in `Irr(T^+) ∩ Irr(T^-)` iff it is killed by `Γ_+ + Γ_-`, so the intersection is
   `{L}`.
5. *The counts.* `|Irr(T^+)| = dim(V(ω) ⊗ V(ω^*))_0 = dim V(ω) = |W/W_P|`. Here KIHRT `K_0(T^λ) ≅ V_λ` is used, and the
   weights of a minuscule `V(ω)` are the orbit `W ω`, each of multiplicity one. `T^-` is the left–right mirror of
   `T^{+,(ω^*,ω)}`, so `|Irr(T^-)| = |W/W_P|` too.
6. *Finite-dimensional modules.* By KTWWY `co:main`, `T^0`-mod is the finite-dimensional modules. ∎

*Data test [computed by R24, `checks/R24_types_test.py`, log `checks/R24_logs/types_test.log`; after R24 (E3)].* Membership
read off the supports of the characters of all simples (`23_data/chars_*.json`): `|Irr T^+| / |Irr T^-| / ∩ / ∪` =
6 / 6 / 1 / 11 (sl_4 ω_2), 10 / 10 / 1 / 19 (sl_5 ω_2), 8 / 8 / 1 / 15 (D_4 ω_1); the intersection is the cup in all three.

## 2. Source by source: what is proved, for which algebra

| source | algebra | what is proved (label / number) | for `A` at generic parameters |
|---|---|---|---|
| **Webster, *Koszul duality between Higgs and Coulomb categories O*, 1611.06541v6** (read) | Steinberg algebra `A_P` ≅ weighted KLR (`thm:wKLR`); for the quiver case its steadied quotient (`thm:steadied`) | `prop:ext-algebra`: `A_P ≅ Ext^•(L_P, L_P)^{op}`. **`cor:pos-grading`**: "graded Morita equivalent to an algebra which is semi-simple commutative in degree 0, and non-negatively graded". Lemma (§cons-hodge-theory): the Hodge structure on `A_P` "is Tate and pure of weight 0"; `thm:formal` (dgg formality). Dual canonical basis corollary. **`lem:stratification`**: `Ext^i_{A/I_{>β}}(M, N) ≅ Ext^i_A(M, N)` (via Brundan's Lem. 7.4, "a standard argument"). `thm:O-fully-faithful`, **`th:O-ff`**: under (†′), `A_ξ^!-gmod ≅ Õ_g` and `A^{+!}-gmod ≅ \widetilde{pO}`. `thm:Coulomb-O`: Coulomb `O_ρ ≅ (A/I_{−ξ})`-mod. **Thm. A**: fully faithful `Õ^!_Coulomb → Õ_Higgs`, an equivalence for ADE quiver theories with `M_{H,ξ}` smooth. Also a fully faithful `W̃^!_Coulomb → D(V/G)`-mod for **all integral weight modules**. | Positivity of `B` (theorem). `B^!` = endomorphisms of projectives of the Higgs pre-O (theorem). **No Koszulity statement for `W̃` / `A`**: §Koszul defines the Koszul dual as the quadratic dual, and the Koszul property is not proved. |
| **Webster, *On generalized category O for a quiver variety*, 1409.4461v3** (read) | `T^λ` (cyclotomic) and `T̃^λ` | Prop. (§2.4): under (✠), `R^!` and `Q^!` are the quadratic duals. **Thm. 2.19 `maltese-koszul`**: under (✠), `D^b(O_g) → D_{O_g}` is a quasi-equivalence iff `O_g` is Koszul; "similarly … `D^b(pO) → D_{pO}` … iff `pO` is Koszul". Cor.: isolated fixed points + (✠) ⇒ `O_g` Koszul. `dagger-implies-maltese`: (†) ⇒ (✠). **Thm. 5.1 `alg-bla`**: (†) holds for tensor product actions. **Cor. 5.4 `tensor-equivalence`**: `D_{O_g} ≃ T^λ-dgmod`, `D_{pO} ≃ T̃^λ-dgmod`. **Thm. 5.5**: "If all the weights λ are minuscule, then the algebra `T^λ` is Koszul" (isolated fixed points). | Koszulity of `T^+` (and of `T^-` by the mirror). For `T̃` only the criterion of Thm. 2.19. |
| **Webster, *Knot invariants and higher representation theory*, 1309.3796** (read) | `T^λ`, `T̃^λ` | `tilde-iso` (counts). `tilde-SS`: `T̃^λ` standardly stratified. Functor `r_N: T̃^λ → T^{(Nλ_0, λ)}` "full … faithful in degree d" for `N ≥ N(d, μ)` (proof of `tilde-iso`). `lem:Lco-simple` (the cup). **`sta-res`**: a resolution of `L_co` by standard modules (a BGG-type resolution, inside `T^λ`). **`pro-res`**: cube projective resolutions of the standards over `T^λ` (the cyclotomic shadow of the stable envelopes). `sln-Koszul`: `T^λ` Koszul for `sl_n` and fundamental weights. `equiv` + `trans-act`: `T^λ-mod ≅` parabolic `O^p_n(gl_N)`, intertwining `E_i, F_i` with translation functors. "If λ is not a list of fundamental weights … `T^λ` will never be Koszul" (expectation). | Cyclotomic only; nothing on Koszulity of `T̃`. |
| **Webster, *Weighted KLR algebras*, 1209.2463** (read: intro, `thm:R-ext`, `B-convolution`) | weighted KLR, `T̃^λ ⊗ K[t]` | Geometric realisation as Ext of a semisimple complex (char 0); steadied quotient = `T^λ ⊗ K[t]`; canonical deformations (edge-torus equivariance). | Semisimplicity of the generator ⇒ positivity. No Koszul statement (no occurrence of the word). |
| **KTWWY, *On category O for affine Grassmannian slices…*, 1806.07519** (read: `co:tilde-main`, `co:main`, `ex:parity`; rest as reported) | `T̃^R` (weight modules), `_±T^R` (O^±), `_0T^R` (fd) | Dictionary 1.3(2). Cor. 1.3 `th:intro1` (proof sketched): "for a generic integral choice of R, the quadratic dual of category O over `Y^λ_μ` is the category O for the quiver variety …; if λ is a sum of minuscule weights, both are Koszul and Koszul dual". `th:non-integral` (non-integral blocks). Cor. 6.4–6.7: GT modules for `gl_N` / W-algebras = nilpotent `T̃`-modules (as reported). | Category O only for Koszulity. |
| **KWWY, 2203.12429** (as reported; no occurrence of "Koszul") | flavoured KLRW (non-cyclotomic) | `co:wKLR`: GT modules = flavoured-KLRW weakly gradable modules, any quiver gauge theory. `thm:O-steady`. Conj. 1.7: characteristic cycles of `O_top` = top BM homology of the attracting locus (conjecture). | Dictionary only. |
| **BLPW, *Quantizations of conical symplectic resolutions II*, 1407.0964** (read: §9.1; rest as reported) | category O of a symplectic resolution with finitely many fixed points | **Prop. 5.17 `ghw`**: `O_g` highest weight and `D^b(O_g) → D_{O_g}` an equivalence. Conj. 5.14, 5.18 (Koszulity, conjectured). Def. 10.1 (symplectic duality). §9.1 for `T^*(G/P)`: item (3) "`A_λ` is isomorphic to a quotient of `U(g)` by a primitive ideal … to the ring of global D-modules on `G/P`, twisted by `λ+ρ`"; item (4) localization iff `⟨λ, α⟩` is never a non-positive integer; item (5) "If the period λ is regular, then the category `O_g` is equivalent by Soergel's functor to a regular infinitesimal block of parabolic BGG category O [BGS 3.5.1] … In particular, `O_g` is standard Koszul". | The Schubert (cyclotomic) part of `X`. Nothing on weight/GT modules. |
| **BLPW, *Hypertoric category O*, 1010.2001** (corrected 2022 TeX; as reported) | hypertoric, all weight modules and O | Thm. 3.6 (all weight modules = fd modules over a completed algebra). **Lemma 5.6**: `supp(gr L_α) = C_{0,α}` (components of the extended core). **Lemma 8.25** (inside the proof of Thm. 8.24): the graded algebra without the boundedness relation is Koszul, Koszul dual finite-dimensional. Thm. 4.9: non-integral ⇒ smaller arrangement. | `sl_{n+1}` ω_1 only (21 §5): there `A`'s block is Koszul and the supports are the components of Λ (23 Prop. 3.1). |
| **Aganagic, *Knot categorification from mirror symmetry I*, 2004.14518** (as reported) | `D^b Coh_T` of a slice | No KLRW algebra, no Koszul duality. Ext(cup, cup) = `H^*(G/P)`, cited from Cautis–Kamnitzer; the braiding conjecture is a conjecture. | Nothing about `A`. |
| **Aganagic, *… II: Lagrangians*, 2105.06039** (as reported) | cylindrical KLRW `𝒜`, downstairs `A = 𝒜/ℐ` | Thm.* t:three is "really an expectation". **§5.4**: `A^∨ = A^!` "identifies" via BGS — expected; "Koszul property … would have a number of consequences"; formality of `A^∨` "extremely difficult to prove directly". Only the `su_2`, `d = 1` examples (§5.6, §6.5) are computed, with linear resolutions there. | No theorem. |
| **ADLSZ, 2406.04258** (as reported) | cylindrical KLRW over `ℂ[ħ, η]` | **Thm. 1.7**: "Assume MCB(Γ, d) is smooth … There is an embedding KLRW ↪ Fuk(MCB(Γ, d), 𝒲)". Conj. 1.8 (generation) open. Nothing on Koszulity, simples or cups. | Parameters formal; nothing on Koszulity. |
| **GT literature** (1904.05415, 2011.06029, 2001.07584, EMV 1709.01553, FGR, Ovsienko, Colarusso–Evens; as reported) | `T̃` with red strands `ω_{n−1}` (gl_n) | Simple integral GT modules: counts (3, 20, 259, 6005, … for regular blocks of `gl_2, …`), dual canonical basis (1904 Thm. 4.11); mixedness (1904 Cor. 4.12; 2011.06029 Thm. 2.19). 2001.07584 Thm. A: `D^b(GT̃_χ) ≅ D^b(T^χ-gmod) ≅ D^{b,mix}_{G_χ}(V)` (Higgs side: mixed equivariant sheaves on `⊕Hom(ℂ^i, ℂ^{i+1})`); `all-ICs`: simples ↔ orbits with trivial local systems. Ovsienko: the strongly nilpotent variety is a complete intersection of dimension `n(n−1)/2` (Ovsienko not read; statement as reported by citing papers). | No Koszulity theorem for integral GT blocks. No theorem relating simples to components of the GT nilfibre (§4.3). |

## 3. Question 1: Koszulity and linearity

### 3.1 Positivity is a theorem

**Theorem 24.2 [lit].** Over `κ` of characteristic 0, `T̃` is graded Morita equivalent to a non-negatively graded basic
algebra `B^{geo}` with `B^{geo}_0 = ∏_T κ`. Concretely,
* `B^{geo} = Ext^•(⊕_ν IC_ν, ⊕_ν IC_ν)^{op}`, with `IC_ν` the simple summands of the generator, pure of weight 0 and
  unshifted;
* it is formal as a dgg-algebra.

Sources: 1611.06541 `prop:ext-algebra`, `cor:pos-grading`, Lemma (§cons-hodge-theory), `thm:formal`, with
1209.2463/1409.4461 for the identification of the weighted KLR algebra with `T̃^λ ⊗ K[t]`. The extra polynomial factor
`K[t]` is removed by Webster's "reduced" version (1409.4461 §5.1: `W̄^ϑ_ν ≅ T̃^λ_ν`). By 1.1 this applies to `A`.

*Base change [after R24 (E5)].* 1611.06541 §dual-canonical-bases assumes `K = ℂ`. The statement transfers to `κ ⊇ ℚ`
because (i) graded dimensions of `Hom` and `Ext` between finitely generated graded modules over the locally finite,
Noetherian-in-each-weight algebra `T̃_ℚ` are invariant under extension of scalars, and (ii) every graded simple
`T̃_ℚ`-module is absolutely irreducible, so the primitive idempotents and the simples of `T̃_ℂ` are defined over `ℚ`. For (ii)
I use the standard stratification of `T̃` (KIHRT `tilde-SS`): its simples are heads of standard modules induced from
simples of KLR algebras `R_β` (tensored with matrix algebras), and simple `R_β`-modules are absolutely irreducible
(Khovanov–Lauda; recalled, not re-read) — so (ii) is [lit, recalled]. The project's data are mod `p ≈ 2^31`, whereas
Theorem 24.2 and everything built on it are characteristic-0 statements: the data tests below are consistency checks.

**Lemma 24.3 [proved].** Let `B` be the basic algebra of a locally finite graded algebra, and `c, c'` two systems of offsets
for which the regraded algebras satisfy positivity (21 §12.0). Suppose that in the `c`-regrading `B'_1(T, U) ≠ 0 ⟺
B'_1(U, T) ≠ 0`. Then `c' − c` is constant on every connected component of the arrow quiver.

*Proof.*
1. Put `d = c' − c`, and let `T ≠ U` with `B'_1(T, U) ≠ 0` in the `c`-grading. Then
   `(g_TAg_U)_{c_T − c_U + 1} ≠ 0`.
2. In the `c'`-grading this element has degree `c_T − c_U + 1 − (c'_T − c'_U) = 1 − d_T + d_U`.
3. `c'`-positivity forbids degrees `≤ 0` between different types, so `1 − d_T + d_U ≥ 1`, i.e. `d_U ≥ d_T`.
4. The reverse arrow gives `d_T ≥ d_U`. So `d_T = d_U` along every arrow, hence on every connected component. ∎

*Application.* *[Revised after R24 (E6). The first version asserted Verdier self-duality of every `IC_ν` without proof.]*
* *Symmetry for the self-dual normalisation [proved, given (S)].* Let `⋆` be the diagram-flip anti-involution of `T̃`
  (reflection in a horizontal line; degree-preserving, fixing every `e(s)`; standard for KLRW algebras at parameters 1,
  hence for `A` by 1.1), and `M^⊛ := Hom_κ(M, κ)` with `T̃` acting through `⋆`. Then `ch(M^⊛)(q) = ch(M)(q^{-1})` at every
  state. Assume
  > **(S)** every simple `L_T` satisfies `L_T^⊛ ≅ L_T⟨k_T⟩` for some `k_T ∈ ℤ`.

  `T̃` is parity-graded: a diagram `s → s'` has degree `≡ Σ (α_a, α_b)` over the pairs of strands whose order differs in
  `s, s'` (red–black pairs counted with `⟨λ, α^∨⟩`), so `e(s)T̃_k e(s') ≠ 0 ⇒ k ≡ p(s) + p(s') (mod 2)` for a function `p` on
  states. Hence `k_T` is even, and `L^{sd}_T := L_T⟨k_T/2⟩` is `⊛`-self-dual (palindromic character). In the normalisation
  `c^{sd}` in which every `L_T` is placed as `L^{sd}_T`, `⋆` induces a degree-preserving anti-isomorphism of the regraded
  basic algebra, `B^{sd}(T, U)_k ≅ B^{sd}(U, T)_k`. So the symmetry hypothesis of Lemma 24.3 holds for `c^{sd}`.
* *(S) and Webster's normalisation.* (S) holds if simples are determined up to shift by their ungraded characters (then
  `L^⊛_T` and `L_T` have the same type). Geometrically, Webster's normalisation is `c^{sd}` when every `IC_ν` is Verdier
  self-dual (then the multiplicity spaces of `IC_ν` in the self-dual `L_σ = p_*ℂ[dim]` are palindromic); this holds for
  self-dual local systems, as expected for the Lusztig–Li sheaves here [expected, not proved here].
* *Computed [by R24, §3.1].* Every character of every simple at every state is palindromic (34 / 143 / 124 types, all 180 /
  5040 / 5040 states), so (S) holds in the three exact cases; and the centre of the character of `L_T` equals the offset
  `c_T` fitted in 21 §12 for **all** types (including the 8 types with `c_T = ±1`). So the constant of Lemma 24.3 is **0**:
  21's offsets are the self-dual normalisation on the nose. (The opposite sign convention would give `2c_T`, not constant on
  the connected block, hence excluded by the lemma.)
* The offsets fitted in 21 §§11–12 satisfy positivity (computed). So, given (S), they are the self-dual offsets up to one
  constant per connected component — and the data say the constant is 0.
* The positivity computed in 21 §12.1 is therefore an instance of Theorem 24.2. It holds for every minuscule pair, with
  offsets given geometrically — the pure normalisation, i.e. the canonical basis of `U^− ⊗ V(ω) ⊗ V(ω^*)`.
* What 21 §12.1 adds is the check that the *fitted* offsets are these.

### 3.2 The cyclotomic quotients: Koszul, and homologically embedded

**Theorem 24.4 [lit].** For finite-dimensional graded `T^+`-modules `M, N`, inflation induces `Ext^i_{T^+}(M, N) ≅
Ext^i_{T̃}(M, N)` for all `i`; the same holds for `T^-`.

*Citations and how they combine.* *[Rewritten after R24 (E2); the first version routed this through (†′), which is not
needed, and through a Morita argument "under (†)" that was not the clean one.]*
1. *The Steinberg algebra is the KLRW algebra.* 1611.06541 `thm:wKLR`: the Steinberg algebra `A_{I'_φ}` (the Ext-algebra
   of the pushforwards `L_σ`, `σ ∈ I'_φ`) is isomorphic to the weighted KLR algebra of the (Crawley-Boevey) quiver. With the
   framed group `G = PGL_{(v,1)} ≅ GL_v` (the framed form allowed in 1611.06541 §examples) there is no extra factor `K[t]`;
   with the Crawley-Boevey group it is `T̃ ⊗ K[t]` (1209.2463 intro Theorem), which changes no statement below (Künneth:
   all Poincaré series acquire the same factor).
2. *The reduced weighted KLR algebra is `T̃`.* 1409.4461 §5.1 ("`W̄^ϑ_ν` is isomorphic by [WebwKLR 3.5] to … `T̃^λ_ν`"),
   1209.2463 Thm. 3.5: for the tensor-product weighting the unsteady (= violating) loadings are those with a black strand
   left of all red strands.
3. *The kernel of the steadied quotient is `I_{>0}`.* 1611.06541 `thm:steadied`, first sentence, which is unconditional:
   "the ideal `I_{>0}` coincides with the kernel of the quotient map … to its steadied quotient". (Only its second
   sentence, `I_{>0} = I_ξ`, needs (†′); it is not used.) The steadied quotient for the standard charge is `T^+`
   (1409.4461 §5.1: "The steadied quotient … corresponding to positive powers of the determinant characters is the tensor
   product algebra `T^λ`"; 1209.2463 Thm. after 3.5).
4. *Homological embedding.* 1611.06541 `lem:stratification` at `β = 0`: `Ext^i_{A/I_{>0}}(M, N) ≅ Ext^i_A(M, N)` for all
   graded `A/I_{>0}`-modules `M, N`. It rests on the graded triangular basis of `lem:E-filtration` and on Brundan
   arXiv:2305.05122 §7, which I read. Two points (R24 E2(c),(d)):
   * Brundan's Lemma 7.4 (`mercedes`) alone gives `Ext^n_A(V, iW) ≅ Ext^n_Â(i^*V, W)` only for `V` with a Δ-flag. For *all*
     `Â`-modules — needed in Prop. 24.6 for `M = L` — one needs `Tor^A_{>0}(Â, Â) = 0`, i.e. that `A → Â` is a homological
     epimorphism. This follows from Brundan's `previousl` (`Tor^A_m(1_iÂ, V) = 0` for `m ≥ 1` and `V` with a Δ-flag),
     applied to `V = Â1_j = i^*(A1_j)`, which has a Δ-flag by `workout` and `previousc` there (`i^*` sends Δ-flags to
     Δ-flags, and `Δ̂(b) = Δ(b)`). Then `D(Â) → D(A)` is fully faithful. (Numbering, from the counters of the TeX source:
     §7 = "Truncation to upper sets", `workout` = Lemma 7.1, `previousl` = Lemma 7.2, `previousc` = Cor. 7.3, `mercedes` =
     Lemma 7.4 — the lemma Webster cites. R24 calls `previousl` "Lemma 7.3"; the content is the same. *[After R24b:
     R24b confirmed these numbers from the TeX counters, which have one theorem counter per section. R24's "7.3" was a
     slip.]*)
   * Orientation: Brundan's axiom reads `X(s, t) ≠ ∅ ⇒ ṡ > ṫ`, while 1611.06541 has `X(σ, τ) ≠ ∅ ⇒ β_τ ≥ β_σ`; so Brundan's
     weight poset is the *opposite* of the Kirwan–Ness order. Brundan's `Â` kills the idempotents of a Brundan-lower set,
     i.e. of a KN-upper set, which is exactly `I_{>β}` (the set `{γ : γ ≯ β}` is KN-downward closed). At `β = 0`, the unique
     KN-minimal stratum, nothing depends on this.
5. *The case of `T^-`.* `T^-` is the mirror image (left–right reflection of diagrams) of `T^{+}` for `(ω^*, ω)`. At
   generic parameters the mirrored relations are again the standard ones (1.1). Equivalently, `T^-` is the steadied
   quotient for the opposite charge (§6.1).

*Base change [after R24 (E5)].* The lemma is stated for graded modules over the locally finite algebra over any field;
Ext dimensions are invariant under field extension, so `κ ⊇ ℚ` is enough.

**Theorem 24.5 [lit].** `T^+` and `T^-` are Koszul in the grading of Theorem 24.2. That is the quotient grading of
`B^{geo}`: 1611.06541 `thm:O-fully-faithful` says `RHom(red L, red L)^{op} ≅ A_ξ = A/I_ξ` "as a formal dg-algebra", so the
grading used for `O_g` is the quotient grading.

Sources: 1409.4461 Thm. 5.5 — `M(v, w)` at weight 0 is smooth, and the tensor-product `ℂ^*` has isolated fixed points
because the factors `M(v_i, ω)` are points or empty for minuscule `ω`. It also uses Thm. 2.19, BLPW II Prop. 5.17, and
(✠) from Thm. 5.1. For `T^-` the same is applied to `(ω^*, ω)`. In type A also KIHRT `sln-Koszul` (Hu–Mathas; Webster).

### 3.3 Partial linearity of the cup (the main new statement)

**Proposition 24.6 [proved, from Theorems 24.2, 24.4, 24.5 and Prop. 24.1].** For every simply-laced `g` and minuscule
`ω` (in particular `sl_8` ω_4, `D_6` ω_6, `E_6` ω_1, `E_7` ω_7), let `P_• → L` be the minimal graded projective
resolution over `A`, normalised by Webster's offsets (equivalently by those of 21 §12, Lemma 24.3). For every type `T`
whose simple `L_T` is a `T^+`-module or a `T^-`-module, the summands `P_T⟨j⟩` of `P_h` occur only for `j = h`. There are
`2|W/W_P| − 1` such types.

*Proof.*
1. *Ext computes the multiplicities.* For a minimal resolution the complex `Hom_A(P_•, L_T⟨j⟩)` has zero differential, so
   the multiplicity of `P_T⟨j⟩` in `P_h` equals `dim Ext^h_A(L, L_T⟨j⟩)`. Here `B_0` is semisimple and `End(L_T) = κ`.
2. *Reduction to `T^+`.* Suppose `L_T` is a `T^+`-module. `L` is a `T^+`-module (Prop. 24.1). By Theorem 24.4,
   `Ext^h_A(L, L_T⟨j⟩) = Ext^h_{T^+}(L, L_T⟨j⟩)`.
3. *Koszulity.* By Theorem 24.5, `T^+` is Koszul in the quotient grading of `B^{geo}`. In a Koszul algebra
   `Ext^h(S, S'⟨j⟩) = 0` for `j ≠ h` between simples placed in degree 0. So `j = h`.
4. *The case `T^-`* is the same with Theorem 24.4 and 24.5 for `T^-`.
5. *The count* is Prop. 24.1. ∎

*Normalisation [after R24 (E3)].* "Webster's offsets" = the self-dual normalisation `c^{sd}` of Lemma 24.3's Application
(the Koszul grading of `T^±` is the quotient grading, `thm:O-fully-faithful`, and its simples are the self-dual ones). By
R24's data (Lemma 24.3, Application) the offsets of 21 are exactly `c^{sd}` (constant 0).

*Data test [computed by R24, `checks/R24_types_test.py`, log `checks/R24_logs/types_test.log`; after R24 (E3)].* In the
self-dual normalisation the computed minimal resolutions of sl_4 ω_2, sl_5 ω_2, D_4 ω_1 have `j = h` at the 11 / 19 / 15
types of Prop. 24.6 — and in fact at every computed type (`nonlinear_types = {}` in all three `21_data/top_*.json`), so
linearity itself is no test of the proposition; the normalisation and the type sets are.

*New data test [computed by front 21, round 8, 21 §13.5; recorded after R24b].* For the **sl_6 ω_3** cup (1120 types,
coverage certified at every vertex, characteristic 0 at every vertex state), the types supported only on states with no
black strand left of `W_L` (resp. right of `W_R`) are 20 and 20, with the cover in both. By Prop. 24.1 these are
`Irr T^+` and `Irr T^-` (39 types). The multiset of their Ext polynomials is exactly the Schubert multiset
`{t^{codim X_w} IP(X_w; t²)}` of `Gr(3,6)`, for `Irr T^+` and again for `Irr T^-`. All 39 are linear in the self-dual
normalisation (in fact all 1120 are). This confirms Prop. 24.6 and Cor. 24.7's prediction on data that did not exist
when they were written. (Observed there too: every Ext polynomial is `t^{h_0}·(palindromic in t²)`, symmetric about
`h = 9 = N`.)

| case | types | covered by Prop. 24.6 (`2|W/W_P| − 1`) |
|---|---|---|
| sl_4 ω_2 / sl_5 ω_2 / sl_6 ω_2 | 34 / 143 / 561 | 11 / 19 / 29 |
| D_4 ω_1 / D_5 ω_1 | 124 / 449 | 15 / 19 |
| sl_6 ω_3 / D_5 ω_5 / sl_8 ω_4 / D_6 ω_6 / E_6 ω_1 / E_7 ω_7 | 1120 / 1630 / 97301 / 32948 / 50604 / **15 302 509** (23 §10 counts; E_7 by R24 `R24_counts.py`, after R24) | 39 / 31 / 139 / 63 / 53 / 111 |

The numbers in the first two columns are `#types` = `dim(U(n^−) ⊗ V(ω) ⊗ V(ω^*))_0`. They are a theorem (1.3(3)) except
that "the cup uses all of them" is only observed (23 §10). *[After R24:]* all values recomputed independently by R24
(`checks/R24_counts.py`, log `checks/R24_logs/counts.log`). §7 adds the column "types in some chamber quotient".

**Corollary 24.7 (type A) [follows from the cited theorems, given (α); (α) expected].** Let `g = sl_n`, `ω = ω_k`.
1. *The equivalence.* By KIHRT `equiv`, `trans-act`, `sln-Koszul` and its graded-lift corollary (BGS 2.5.2), `T^+` is
   graded equivalent to the regular block `O^p_0(gl_n)` of parabolic category O for the Levi `gl_k × gl_{n−k}`. That block
   is equivalent to the mixed category of Schubert-constructible perverse sheaves on `X = Gr(k, n)` (BLPW II §9.1 item (5)
   ⟸ BGS 3.5.1), with `L(w·0) ↦ IC(X_w)`.
2. *(α).* Under this, `L ↦ L(0) ↦ ℂ_X[N]`.

   *Reason for (α).* `L` is the unique weight-0 simple killed by all `E_i` (Prop. 24.1). Under `trans-act` the `E_i` are
   translation functors. The trivial module `L(0)` is the only finite-dimensional simple of `O^p_0`, and it is killed by the
   translation functors onto walls. Writing out the `sl_n`-indexing of Brundan–Kleshchev's categorification is not done
   here.
3. *Consequence.* Granting (α), for the `|W/W_P|` Schubert types `X_w` of one Borel (and, by the mirror, of the opposite
   Borel):
   * `Σ_h dim Ext^h_A(L, L_{X_w}) t^h = Σ_h dim Ext^h_{D^b_{(B)}(X)}(ℂ_X[N], IC(X_w)) t^h = t^{codim X_w} IP(X_w; t²)`,
     using Theorem 24.4 and `D^b(Perv_{(B)}(X)) ≃ D^b_{(B)}(X)` (BGS 3.3; strata are affine spaces);
   * `Ext^*_A(L, L) = H^*(Gr(k, n))`.

   This is **Conjecture 23.2.1(iii) on the Schubert part** (in type A; in general, expected). It matches 23 §2: "The 6 types
   of sl_4 ω_2 whose representative state has no black strand left of `W_L` have as `K` exactly the 6 Schubert varieties of
   one Borel". That observation is now explained: those 6 types are `Irr(T^+)`. *[After R24: the representative-state
   criterion gives the right set on the left only (6 / 10 / 8); on the right it gives 12 / 29 / 43 types, so membership in
   `Irr T^-` must be read off the supports, not off representative states (R24 §3.1).]*

*Data test [computed by R24, `checks/R24_types_test.py` with its own Kazhdan–Lusztig code; after R24 (E3)].* The multiset
`{(codim, Ext/t^{codim})}` of `Irr T^+`, and also of `Irr T^-`, equals the Schubert multiset `{(codim X_w, IP(X_w))}` of
`G/P` in all three exact cases — **including D_4 ω_1** (the quadric `Q^6`), where Cor. 24.7 is only expected. In particular
`Ext^*(L, L) = H^*(G/P)`: `(1,1,2,1,1)`, `(1,1,2,2,2,1,1)`, `(1,1,1,2,1,1,1)`. Labels cross-checked against `types.json`.

**Remark 24.8 (other chambers) [expected].** *[Superseded after R24 by §6, which states and proves what can be proved
about the chamber quotients; kept for the record, with R24's correction E7: `lem:stratification` holds for every ξ
unconditionally — (†′) for ξ is needed only for the Koszulity input, via `thm:O-fully-faithful`.]* By 1611.06541
`thm:Coulomb-O`, the Coulomb category O for a generic character `ξ` is `(A/I_{−ξ})`-mod.
* *`L` is in every one of these quotients.* Bounded chambers are strongly ξ-bounded for every ξ, so `I_ξ ⊂ I_0`, and
  `A/I_0`-mod = finite-dimensional modules (`rem` after `thm:Coulomb-O`). So `L` is an `A/I_ξ`-module for **every** ξ
  (this is [lit]).
* *The argument of Prop. 24.6 would extend.* It extends to `∪_ξ Irr(A/I_ξ)` once, for each ξ:
  * ~~(†′) holds, so that `lem:stratification` applies to the Kirwan–Ness stratification of ξ;~~ *[after R24 (E7):
    `lem:stratification` needs nothing; (†′) for ξ belongs to the next item]*
  * the Higgs O for `−ξ` is Koszul and its Koszul dual is the steadied quotient, which needs (†′) for `−ξ`
    (`thm:O-fully-faithful`) and isolated fixed points. At weight 0, `M_ξ(v, w) ≅ M_+(v, w)`
    by `G_w`-equivariant reflection isomorphisms (Lusztig, Maffei, Nakajima; not re-read here). All Weyl chambers occur as
    GIT chambers because every positive root is `≤ v = ω + ω^*`.
* *Status of (†).* 1611.06541's introduction states (†) "is proven in cases (1) and (2) in [Webqui]". I checked
  1409.4461 Thm. 5.1 only for the standard stability. *[After R24b (E3): 1611.06541 also states, l. 2630 of the
  v2026-08 TeX, "It's shown that (†) holds for the ADE quiver case in [Webqui, Th. 5.1]", in a section where `ξ` is
  arbitrary. The cited proof gives (†a) for every stability. It gives (†b) only for the tensor-product chamber (and its
  opposite by symmetry). So for the other chambers (†b)_ξ is claimed in the literature but not proved there; see Lemma
  24.14(3).]*
* *Expected outcome.* On the Coulomb side `Irr(A/I_ξ)` should be the Schubert types of `B_{w(ξ)}`. The union would be
  **all `W`-translates of Schubert varieties** — exactly the types found in 23 §1, all but 1 / 11 / 12 types of
  sl_4 ω_2 / D_4 ω_1 / sl_5 ω_2. The remaining "extra" types are the genuinely non-cyclotomic part. No theorem in the
  literature says anything about them.

**Remark 24.9 (`T̃` is not Koszul in every weight space) [proved].** Let `i` be a vertex with
`⟨ω + ω^*, α_i^∨⟩ = 0` (e.g. `i = 1` for sl_4 ω_2), and take the weight space `ν = α_i` of `T̃^{(ω,ω^*)}`. It has one black
strand of colour `i`.
* Both red–black bigons are 1, so the three states `(i W W)`, `(W i W)`, `(W W i)` are isomorphic through invertible
  crossings.
* The endomorphism algebra is `κ[x]` with `deg x = 2` (basis theorem).
* Its basic algebra `κ[x]` has `Ext^1(κ, κ)` in internal degree 2, so it is not Koszul **in Webster's grading**. *[After
  R24 (E8): after halving the grading — allowed in this weight space, where all degrees are even — `κ[x]` is Koszul.]*

Similarly for `λ = ∅`, `R_{α_i} = κ[x]`. So Koszulity of the cup's block is a property of the weight space
`ν = ω + ω^*`, where every simple sits on a 2-cycle of arrows (21 §12: every type has in- and out-arrows). A general
"`T̃^λ` is Koszul in Webster's grading" theorem cannot exist. (The choice of `i` with `⟨ω + ω^*, α_i^∨⟩ = 0` matters: for `i`
adjacent to a red strand the basic algebra is an oriented 2-cycle, which is Koszul — cf. the example in 1611.06541
§Koszul.)

### 3.4 What exactly is open, and the verdict

**Verdict: (c) open.**

*For the whole algebra.* "`A`'s block is (graded Morita equivalent to) a Koszul algebra" is not proved in any source read.
1. *What Koszulity is equivalent to.* By 1409.4461 Thm. 2.19, with (✠) from Thm. 5.1 and `dagger-implies-maltese`,
   Koszulity is **equivalent** to:
   > **(K)** `D^b(pO) → D_{pO}` is a quasi-equivalence, for the tensor-product pre-category O on `E^w_v/G_v`.

   *[Corrected after R24 (E9): the first version wrote "`v = w = ω + ω^*`", conflating two vectors.]* The dimension vector
   is `v = ν`, the simple-root coordinates of `ω + ω^*`; the framing is `w_i = ⟨ω + ω^*, α_i^∨⟩`. For sl_4 ω_2:
   `v = (1, 2, 1)`, `w = (0, 2, 0)`. Also: 1611.06541's (†) has a third clause ("every weakly unsteady σ is unsteady") that
   1409.4461's (†) lacks; what is used here is 1409's (†), and its consequences (✠) (`dagger-implies-maltese`) and, via
   1611's Proposition after (†′), (†′).

   Equivalently: Ext-groups between the simple D-modules computed in the abelian category `pO` agree with those computed in
   `D(E_v/G_v)`, which are pure by Theorem 24.2.
2. *Why the category-O argument does not reach (K).* For category O, the analogous equivalence is BLPW II Prop. 5.17. It
   uses the highest-weight structure after reduction (isolated fixed points). Before reduction it fails in general: for
   `V = 0`, `D_{pO} = H^*(BG)`-modules, which is not `D^b(Vect)` (1611.06541 remark after the Koszul-duality Proposition;
   compare Remark 24.9).
3. *What is missing.* No paper proves (K), or its Coulomb counterpart L5 of §5, for any non-hypertoric case.

*For the cup alone.* Linearity at the types outside `Irr(T^±)` is open.
* **[heuristic — after R24 (E10); not a proof of a reduction]** KIHRT `sta-res` + `pro-res` + Theorem 24.4 suggest reducing
  it to linearity, over `T̃`, of the minimal resolutions of the standard modules of `T^+` — the project's P1 (the "BGG
  resolution" route). As R24 notes, the standards in `sta-res` carry grading shifts, and linearity of the total complex
  needs those shifts to line up with the homological degree; this is not checked.
* The same obstruction remains: Ext from a `T^+`-module into a simple `S` with `Γ_+ S ≠ 0`.
* By the recollement of the stratification this Ext is computed through `RHom_{fCf}(fC, fS)`, where `fCf` is a stratum
  algebra containing finite-type KLR factors `R_{v'}`, which are not Koszul (Remark 24.9). So the purity of these complexes
  is the missing input.

*Partial results that are theorems:*
* positivity (Thm. 24.2);
* Koszulity of `T^±` (Thm. 24.5);
* the homological embedding (Thm. 24.4);
* linearity at `2|W/W_P| − 1` types (Prop. 24.6);
* `sl_{n+1}` ω_1 fully (BLPW 1010.2001 Lemma 8.25; 21 §5).

## 4. Question 2: which category is `B^!`?

### 4.1 The theorem

**Theorem 24.10 [lit].** `B^!-gmod ≅ \widetilde{pO}`. Sources: 1611.06541 `th:O-ff` ("This induces equivalences
`A_ξ^!-gmod ≅ Õ_g` and `A^{+!}-gmod ≅ \widetilde{pO}`", under (†′)), with Thm. 5.1 / Cor. 5.4 of 1409.4461 for the
tensor-product case. Here:
* `\widetilde{pO}` is the graded lift (Def. `tOg`) of Webster's pre-category O. That is the category of strongly
  `G_v`-equivariant D-modules on the framed representation space whose `gr` is killed by the positive-weight invariant
  functions (Def. `Og`). The flavour is the tensor-product cocharacter.
* `B^!` is the graded endomorphism algebra of its projective generator.
* Its simples are Li's tensor-product sheaves (1409.4461 §5.1, citing Li 8.2.1).
* The Koszul complex of the cup is `B ⊗_{B_0} (B^!)^* e_L` (21 Lemma 4.4(b), wherever the resolution is linear).
* So `(B^!)e_L` is the endomorphism space of the projective of `pO` attached to the cup. *[Corrected after R24 (E4):]* In
  general `(B^!)e_L` is only the diagonal part `⊕_{T,h} Ext^h_A(L, L_T⟨h⟩)`; it equals `⊕_T Ext^*_A(L, L_T)` **iff the
  minimal resolution of `L` is linear**.

This identification needs no Koszulity. But it does not make `B^!` explicit: the literature has no formula for the graded
Cartan matrix of `pO`.

### 4.2 Candidates against the hard data

| candidate for `B^!` (or for `B^!`-mod) | #simples (7, 15, 34, 143, 561, 124, 449; 354 at one chart) | `dim B^!` (1668, 47972, 38450) | arrows = KL μ (90, 563, 474 pairs) | status |
|---|---|---|---|---|
| **Higgs pre-category O** (D-modules on `Rep(Q^{CB}, v)/G_v`) | = `dim(U^− ⊗ V ⊗ V^*)_0` [lit] | = `dim End(proj. gen.)` [lit, Thm. 24.10]; no independent formula | no formula | **theorem**, not explicit |
| **Ext-algebra of `⊕_T IC(K_T)` on `G/P`, `K_T` ↔ components of the GT zero fibre `Λ`** (23 Conj. 2.1, §5) | matches the computed components of `Λ` in all 9 cases with data [computed, 23] | matches by torus localisation (23 §5.1; caveat E4 there: equivalent to a KLRW reciprocity + local IH values) [computed] | matches pair by pair [computed] | **conjecture**; consistent with every number; not in the literature |
| Schubert-constructible sheaves on `G/P` = parabolic `O^p_0` = category O of `Y^{ω+ω^*}_0` (KTWWY `co:main`) = `T^+` | `|W/W_P|`: 6, 10, 15, 8, 10, … | — | — | **killed** as a model of the block: it is the cyclotomic part `Irr(T^+)` (Prop. 24.6, Cor. 24.7) |
| GT / integral weight modules over the quantized slice | the same category as `A`-mod_nil (KTWWY `co:tilde-main`) [lit] | — | — | this is the `A` side; its Koszul dual is `B^!` |
| integral GT modules of `gl_n` (full `U(gl_n)`) | 3, 20, 259, 6005, … (regular) [lit, as reported] | — | — | a different Coulomb branch (`v = (1, …, n−1)`, framing `n` at one end); not the cup's block |
| hypertoric (ω_1 of `sl_{n+1}`) | `2^{n+1} − 1` [lit + 21 Prop. 2.1] | finite-dimensional "extended" algebra (BLPW Lemma 8.25) | — | **theorem** for ω_1 only |
| Aganagic's `A^∨` (right thimbles / vanishing cycles) | — | — | — | expectation (Aganagic II §5.4) |

**How the two first rows fit.**
* If `A` is Koszul and the Coulomb localisation of §5 holds, then `A`-mod is the category `Perv_Λ(X)` of (mixed) perverse
  sheaves on `X` with singular support in `Λ`, and `B^! = Ext(⊕ simples)` is the second row.
* Theorem 24.10 says `B^!`-mod is the Higgs `pO`.
* So Conjecture 23.2.1 together with the formula for `B^!` is a **symplectic-duality statement at the level of
  weight-module / pre-O categories**: Higgs `pO` of `M(ω + ω^*, ω + ω^*)` is Koszul dual to `Perv_Λ(T^*(G/P_ω))`.
* For category O (Schubert part) this is BLPW II Def. 10.1 / Thm. 10.4-type, and KTWWY Cor. 1.3 (sketch).

### 4.3 GT modules and the GT nilfibre: what is known

As reported by the GT sub-reader; I spot-checked 1904.05415 and 1611.06541 myself.
* *No bijection is in the literature.* No paper states a bijection between simple GT modules — in a regular integral block
  of `gl_n`, or annihilated by a primitive ideal, or for a quantized slice — and the irreducible components of a GT
  zero fibre.
* *What is known about the nilfibre.*
  * Ovsienko: the strongly nilpotent variety is a complete intersection, equidimensional of dimension `n(n−1)/2`. This is
    used for the finiteness of simples per character. Not read; as cited by Colarusso–Evens 1303.6661.
  * Colarusso–Evens 1105.1726 Thm. 4.5: its strongly regular part has exactly `2^{n−1}` components.
  * Kostant–Wallach survey 1111.2868 (a remark): "strong empirical evidence … that the quantum version of the complexified
    Gelfand-Zeitlin system is the category of Gelfand-Zeitlin modules". This is an expectation.
* *The bijection that is proved lives on the Higgs side.* Simple integral GT modules with central character `χ`
  correspond to orbits of `P_χ × ∏_{i<n} GL_i` on `⊕ Hom(ℂ^i, ℂ^{i+1})` with trivial local systems (Webster 2001.07584
  `all-ICs` + Thm. A; 1904.05415 Thm. 4.10).
* *A computation, not in the literature.* The sub-reader found (Singular, not rechecked by me) 2, 7, 40 components of the
  strongly nilpotent variety for `gl_2, gl_3, gl_4`, equal to the number of simples of maximal GK dimension in the regular
  integral block (from the Silverthorne–Webster tables). This is consistent with the affine shadow of the Coulomb picture:
  in the affine fibre only the components of top GK dimension are visible, and smaller supports collapse, the zero section
  ↦ 0. That is why 23 works in the resolution `T^*X`.

**Lemma 24.11 [proved; standard].** This is the easy half of "characteristic varieties lie in Λ".

*Setting.* Let `U` be a filtered algebra with `gr U` commutative, `Γ ⊂ U` a commutative subalgebra, and `M` a finitely
generated `U`-module on which `Γ` acts locally finitely. Then `Supp(gr M)` lies in the common zero set `Λ_0` of the
symbols `σ(z)`, `z ∈ Γ` of positive filtration degree.

*Proof.*
1. *A good filtration.* Choose generators `m_1, …, m_r` in generalized `Γ`-weight spaces `M_{χ_a}`, and put
   `F_kM = U_{≤k}·span(m_a)`.
2. *A power of each symbol kills the generators.* Let `z ∈ Γ` have degree `d ≥ 1`, and choose `p` with
   `(z − χ_a(z))^p m_a = 0` for all `a`. Expanding, `z^p m_a = −Σ_{j<p} binom(p, j)(−χ_a(z))^{p−j} z^j m_a ∈ F_{(p−1)d}M`,
   which lies in `F_{pd−1}M`. So `σ(z)^p [m_a] = 0` in `gr_{pd}`.
3. *It kills all of `gr M`.* `gr U` is commutative, so `σ(z)^p σ(u)[m_a] = σ(u)σ(z)^p[m_a] = 0`, and
   `σ(z)^p gr M = 0`. ∎

*[After R24 (table, Lemma 24.11):]* step 1 needs the generalized weight decomposition, i.e. `κ` algebraically closed or the
`Γ`-action split; and the conclusion is about the zero set of the symbols, which is `Λ_0` by definition.

*Application.* For the quantized slice, `Γ` is the BFN Cartan (GT) subalgebra. Then `Λ_0` is the zero fibre of the GT map
on `W̄^{ω+ω^*}_0` and `Λ = μ^{-1}(Λ_0) ⊂ T^*X` (23 §2). Given the localisation L3, the characteristic variety of
`Loc(M)` lies in `Λ` for every GT module `M`, integral or not. Integrality is a monodromy condition, not a support
condition.

## 5. Question 3: a proof plan for Conjecture 23.2.1 (i), (iii)

| link | statement | status |
|---|---|---|
| L1 | `A ≅ T̃^{(ω,ω^*)}_ν ⊗ κ` | **[project]** 21 Remark 1.2 (explicit rescaling, over `ℚ` and over the Laurent ring); 20 Lemma 1.1 only for `κ` algebraically closed *[after R24 (E1)]* |
| L2 | `A`-mod_nil `≃` integral weight modules over `Y := Y^{ω+ω^*}_0(R)`, `R` generic integral. `L ↦` the unique finite-dimensional simple. `T^± ↦ O^±`. | **[lit]** KTWWY `co:tilde-main`, `co:main`, `ex:parity` (KWWY `co:wKLR`); Prop. 24.1 |
| L3 | `Y ≅ Γ(X, D_χ)` for a TDO on `X = G/P_ω` at a period where Beilinson–Bernstein holds, compatibly with the GT subalgebras; `L ↦ O_X`. | **[expected]**. For `T^*(G/P)`: BLPW II §9.1 (3)–(4) [lit]. Needs `W̄^{ω+ω^*}_0 ≅` the Richardson orbit closure of `P_ω` and the quantum version. Type A: Mirković–Vybornov and Webster–Weekes–Yacobi's quantum MV isomorphism — recalled, **not read**. General minuscule: open as far as I found. |
| L4a | every GT module localises to a D-module with SS ⊂ Λ | **[proved]** Lemma 24.11, given L3 |
| L4b | the simple integral objects of `Perv_Λ(X)` are exactly the `IC(K_T, ℂ)`, one per component of `Λ`, and every such D-module comes from a GT module of the block. Needs `Λ` Lagrangian, `SS(IC(K_T)) ⊂ Λ`, and trivial local systems only. | **[open]**. Count: #simples is a theorem (1.3(3)); #components = the same number is only computed (23 §10). `Λ` Lagrangian: Ovsienko for the full `gl_n` nilfibre; computed in 23. |
| ⇒ (i) | types ↔ components of `Λ` | from L2–L4b |
| L5 | `Ext^*_A(L, L_T) ≅ Ext^*_{D^b_c(X)}(ℂ_X[N], IC(K_T))`, i.e. `D^b(GT_int) → D^b_c(X)` is fully faithful on these objects | **[open — the crux]**. It is the Coulomb counterpart of (K) in §3.4. **Known on the Schubert part:** Theorem 24.4 reduces to `T^+` = Schubert-constructible sheaves, and `D^b(Perv_{(B)}) = D^b_{(B)}` (BGS 3.3); type A, Cor. 24.7. |
| L6 | `Ext^h(ℂ_X[N], IC(K)) = IH^{h − codim K}(K)`, pure | **[lit]** (definition of IH; decomposition theorem for purity) |
| ⇒ (iii) | `Σ_h dim Ext^h(L, L_T) t^h = t^{codim K_T} IP(K_T; t²)`; by purity the cup's resolution is linear, hence the Koszul complex (21 Lemma 4.4) | from L5, L6 |
| (whole `B^!`) | L5 for all pairs + pointwise purity of `Ext(IC(K_T), IC(K_{T'}))` ⇒ Koszulity of `B` and `B^! ≅ Ext(⊕IC(K_T))` | **[open]** |

**Where the plan goes through.**
1. *`sl_{n+1}` ω_1 (hypertoric).* (i) and (iii) are proved: 21 Prop. 2.2, 23 Prop. 3.1 / Cor. 3.2, and the fixed-point
   dictionary of 23 §9.1. Koszulity of the block is BLPW 1010.2001 Lemma 8.25, and the supports of all simple weight modules
   are the extended-core components, i.e. the components of `Λ` (Lemma 5.6 there, as reported, + 23 Prop. 3.1). Nothing
   new is needed.
2. *Every minuscule `(g, ω)`, Schubert types only.* Linearity at the `2|W/W_P| − 1` types of `T^±` (Prop. 24.6, a
   theorem). In type A, (iii) at these types modulo the identification (α) (Cor. 24.7).
3. *No other class.* No other class of cases goes through. Type A beyond ω_1 still needs L4b and L5. The obstruction is the
   same in all types: Ext into the non-cyclotomic simples. For the "W-translate" types it is reduced, modulo (†) for all
   chambers, to the Schubert case (Remark 24.8). For the 1 / 11 / 12 "extra" types of sl_4 ω_2 / D_4 ω_1 / sl_5 ω_2 nothing
   is available.

# ROUND 2 (after R24, 2026-11-30): the chamber route (Part B)

## 6. The chamber quotients: what is a theorem for every stability

Notation as before; `v = ν` (simple-root coordinates of `ω + ω^*`), `w_i = ⟨ω + ω^*, α_i^∨⟩`, `M_ξ = M_ξ(v, w)` the quiver
variety for the stability `ξ`, `𝕋` the tensor-product flavour torus (`T̃` is the KLRW algebra of the flavour that separates
`W_L` from `W_R`), `η` a dominant stability (Nakajima's), `C_+ = {ξ : ξ_i > 0 ∀i}`. `W` acts on `ξ` by `(wξ)·d = ξ·(w^{-1}d)`.

### 6.1 Parametrisation and the explicit steadiness condition

*Definitions [lit].* Crawley-Boevey quiver: vertices `I ∪ {∞}`, dimension `(v, 1)`; a real stability `ξ ∈ ℝ^I` is extended by
`ξ_∞ := −Σ ξ_i v_i` (1611.06541 §steadied, "the condition `Σ ξ_i v_i = 0` becomes … `ξ_∞ = −Σ_{i≠∞} ξ_i v_i`"). Charge
`c_ξ(j) := ξ_j + √−1` (`j ∈ I ∪ {∞}`), extended linearly. 1209.2463 §2.6: an indecomposable projective is *unsteady* if it is
a summand of an induction `M_1 ∘ M_2` with `|M_1| >_c |M_2|` (preorder by the argument of `c`); the steadied quotient is
`W^ϑ_ν/I_c`, `I_c` = the two-sided ideal of elements factoring through unsteady projectives ("diagrams where in the middle
… there is a horizontal slice whose induced loading is `i_1 ∘ i_2` with `|i_1| >_c |i_2|`"). Call `ξ` *generic* if
`ξ·d ≠ 0` for every `0 < d ≤ v` (`d ∈ ℕ^I`).

**Lemma 24.12 (the steadiness condition) [proved; it is R24's model, §3.3 there].** For generic `ξ`, a state
`s = (a | W_L | b | W_R | c)` (black words `a, b, c`) *splits unsteadily* (has a horizontal slice whose loading is
`i_1 ∘ i_2` with `|i_1| >_c |i_2|`) iff
(i) some non-empty initial segment `a'` of `a` has `ξ·wt(a') < 0`, or (ii) some non-empty final segment `c'` of `c` has
`ξ·wt(c') > 0`. *[After R24b (E5): the first version said "is unsteady iff". 1209.2463 §2.6 defines unsteadiness for
projective modules, and `T̃e(s)` can be unsteady without `s` splitting. Example: `(1 3 | W_L …) ≅ (3 1 | W_L …)` through
an invertible crossing of non-adjacent colours. When `ξ_3 < 0 < ξ_1 + ξ_3`, the second state splits and the first does
not. Since `I_c` is generated by the split idempotents (Definition below), it contains such isomorphic idempotents, and
nothing downstream changes. In this section "unsteady state" means "splits unsteadily". For supports this makes no
difference, because `e(s)M ≅ e(s')M` for isomorphic idempotents.]*

*Proof.*
1. For `0 < d < (v, 1)`: `c(d) = ξ·d + √−1·|d|` with `|d| > 0` the number of strands, so `arg c(d)` is strictly decreasing in
   `ξ·d/|d|`. For a split `(v, 1) = d_1 + d_2` we have `ξ·d_1 + ξ·d_2 = 0`, so `ξ·d_1/|d_1| < ξ·d_2/|d_2| ⟺ ξ·d_1 < 0`. Thus
   `|d_1| >_c |d_2| ⟺ ξ·d_1 < 0`, strictly by genericity.
2. In `T̃` the red strands are the ghosts of the one `∞`-strand, placed far apart (our regime, KTWWY `ex:parity`), and the
   black–black ghosts sit on their strands (the KLRW limit of 1209.2463 Thm. 3.5 / 1409.4461 §5.1). A slice of `s` splits as
   `i_1 ∘ i_2` (all strands and ghosts of `i_1` left of those of `i_2`) iff either the `∞`-strand is in `i_2` — then all red
   strands are in `i_2`'s region and `i_1` is an initial black segment left of `W_L` — or it is in `i_1`, and then `i_2` is a
   final black segment right of `W_R`. *[After R24b (E5):]* the real `∞`-strand crosses black strands invertibly,
   because it interacts with them only through its ghosts, the red strands (R24b §3, against 1209.2463). So where it
   is drawn among the black strands does not matter, and the two cases above are all the splittings.
3. In the first case `d_1 = wt(a')`; in the second `d_1 = (v, 1) − wt(c')` and `ξ·d_1 = −ξ·wt(c')`. Since `I_c` is generated
   by the idempotents of the unsteady slices, step 1 gives (i) or (ii). ∎

*Consequences.* `ξ ∈ −C_+`: (i) holds for every non-empty `a`, (ii) never — the quotient is `T^+`; `ξ ∈ C_+`: `T^-`.
*[After R24b (E8): sign convention.]* Here `ξ ∈ −C_+` gives `T^+`, while 1409.4461 §5.1 says that "positive powers of
the determinant characters" give `T^λ`. The two sign conventions for `ξ` differ by `ξ ↦ −ξ`. Both chambers `±C_+` are
treated here, so nothing depends on which convention is Webster's.

**Definition.** `T^ξ := T̃/I^ξ`, `I^ξ` = the two-sided ideal generated by the `e(s)`, `s` unsteady. Write
`Irr T^ξ = {T : e(s)L_T = 0 for all unsteady s}`. Since `e(s) = Σ` (primitive idempotents of the types `T` with
`e(s)L_T ≠ 0`), `I^ξ = T̃ e' T̃` with `e' = Σ_{T ∉ Irr T^ξ} e_T`: the quotient is determined by the set of types it keeps.

**Remark (which `ξ` give the same quotient).** Lemma 24.12 depends on the signs of `ξ` on all `0 < d ≤ v`, a finer
arrangement than the Weyl arrangement (e.g. `α_1 + α_3` for sl_4 ω_2). Nevertheless:
* [computed by R24, `R24_chambers.py`] among 20 000 random `ξ` there are exactly `|W|` = 24 / 192 / 120 distinct
  quotients for sl_4 ω_2 / D_4 ω_1 / sl_5 ω_2;
* **[computed by R24b, exhaustive; after R24b (E2)]** `checks/R24b_regions.py` (logs `R24b_logs/regions_{A3_w2,D4_w1,
  A4_w2}.log`; exact rational arithmetic, sage `HyperplaneArrangements`) enumerates **every** region of the common
  refinement of the steadiness arrangement (all prefix and suffix weights; 11 / 35 / 35 hyperplanes with the roots) and
  the Weyl arrangement: 62 / 3300 / 3300 regions, one interior point each. Results: the quotient is constant on every Weyl
  chamber; there are exactly `|W|` = 24 / 192 / 120 distinct quotients; `|Irr T^ξ| = |W/W_P|` in every region; the cup
  lies in every quotient. The characters used are 23's (`23_data/chars_*.json`, all states, mod `p = 2^31 − 1`). They
  are the characteristic-0 characters for sl_4 ω_2 and D_4 ω_1 by Lemma 24.24 (§6.5). For sl_5 ω_2 they are only
  mod p. So the first bullet is superseded and the second is proved in these three cases, in characteristic 0 for two of
  them;
* [expected, sketch] the set `Irr T^ξ` depends only on the Weyl chamber of `ξ`: restricted to the black strands left of
  `W_L`, a finite-dimensional `T̃`-module is an `R_β`-module, and for a simple `R_β`-module the convex hull of the prefix
  weights of its words is its Mirković–Vilonen polytope (Tingley–Webster, arXiv:1210.6921; recalled, not re-read), whose
  edges are parallel to roots; "`ξ > 0` on all non-zero prefix weights" is then a condition on the signs of `ξ` on the
  roots along the edges at the vertex `0`. Same on the right with suffixes.
So the chambers are parametrised by `w ∈ W` (`T^+` ↔ `−C_+`, `T^-` ↔ `C_+`); I write `T^w` for the quotient of the chamber
`w(−C_+)` when the distinction does not matter.

### 6.2 Every chamber quotient is homologically embedded and contains the cup

**Theorem 24.13 [proved, from the cited theorems].** For every generic `ξ`:
(a) `T^ξ = A/I_{>0}` for the charge `c_ξ` (1611.06541 `thm:steadied`, first sentence — unconditional);
(b) `Ext^i_{T^ξ}(M, N) ≅ Ext^i_{T̃}(M, N)` for all graded `T^ξ`-modules `M, N` and all `i`;
(c) the cup `L` is a `T^ξ`-module;
(d) `τ := θ ∘ μ` — `μ` the left–right mirror `T̃^{(ω,ω^*)} ≅ T̃^{(ω^*,ω)}` (reflection in a vertical line, same-colour
crossings `↦ −ψ`), `θ = −w_0` the relabelling of colours (`θ(ω^*) = ω`) — is a degree-preserving automorphism of `T̃` with
`τ(I^ξ) = I^{w_0ξ}`, hence `T^ξ ≅ T^{w_0ξ}`, and `τ(L) ≅ L`.

*Proof.*
(a) As in Theorem 24.4 steps 1–3; nothing there uses the standard charge.
(b) Theorem 24.4 step 4 verbatim (`lem:stratification` at `β = 0` for the Kirwan–Ness stratification of `ξ`, with Brundan's
`previousl` for arbitrary modules); `lem:E-filtration` (the graded triangular basis) is proved in 1611.06541 for every
flavour and stability.
(c) `L` is non-zero only at states `W_L b W_R` (20 §5, 21 §1). These have `a = c = ∅`, so they are steady for every `ξ`
(Lemma 24.12), i.e. `e(s)L = 0` for every unsteady `s`.
(d) `μ` and `θ` are the standard symmetries of KLRW algebras at parameters 1 (hence of `A`, §1.1), both degree-preserving.
`τ` maps the state `(a | W_L | b | W_R | c)` to `(θc^{rev} | W_L | θb^{rev} | W_R | θa^{rev})`. Its initial segments are
`θ(c'^{rev})` for final segments `c'` of `c`, and `(w_0ξ)·θ(d) = ξ·(w_0θd) = −ξ·d`. So condition (i) for `τ(s)` and `w_0ξ`
is condition (ii) for `s` and `ξ`, and vice versa: `s` is `ξ`-unsteady iff `τ(s)` is `w_0ξ`-unsteady. `τ` swaps `Γ_+` and
`Γ_-`, so `τ(L)` is the unique simple killed by both (Prop. 24.1). ∎

So the `|W|` chamber quotients come in `|W|/2` pairs of isomorphic algebras; for `ξ ∈ −C_+` the pair is `{T^+, T^-}`. I know
no other algebra isomorphism between chamber quotients.

### 6.3 Koszulity of `T^ξ`: what Webster's theorems need for an arbitrary chamber

*The hypotheses, exactly.*
* 1409.4461's (†) (§2.6) has two clauses: **(†a)** every simple of `pO` is a summand of a shift of `L = ⊕_σ L_σ`;
  **(†b)_ξ** every simple with `ξ`-unstable singular support is a summand of `L_σ` for some `ξ`-unsteady `σ`.
* 1611.06541's (†) adds **(†c)_ξ** (every weakly unsteady `σ` is unsteady); its (†′)_ξ is (†a) for the simples `M` with
  `Ext(L, M) ≠ 0` together with (†b)_ξ for those.
* `pO` (1409 Def. before Prop. `red-functor`) does not depend on the stability: "the natural category whose reductions lie
  in `O_g` for any different choice of GIT stability condition". So (†a) is stability-free; (†b)_ξ is not.

**Lemma 24.14 [lit; proofs checked].**
1. (†a) holds for every ADE quiver datum with a tensor-product flavour, in particular here: the proof of 1409.4461
   Thm. 5.1 (`alg-bla`) pulls `M ∈ pO` back along `E^{λ+λ'} → E^λ` with `⟨λ', α_i^∨⟩ ≥ v_i`, where the *standard*
   stability detects it, and applies Lemma `red-zero` (Li 8.2.1(5) + localisation + counting). No stability of the
   original datum enters.
2. Hence (✠) holds (`dagger-implies-maltese` uses only (†a): the simples are summands of the pure object `L`).
3. (†b)_ξ for `ξ ∈ ±C_+` is Li's Lemma 8.2.1(4) (quoted in 1409.4461 §5.1). For the other chambers it is in none of the
   sources read (1409.4461, 1611.06541, 1806.07519, 2203.12429 — KWWY's `thm:O-steady` is for the standard character).
   *[Corrected after R24b (E3):]* "in none of the sources read" should read **claimed, not proved**. 1611.06541 states (l.
   2630, v2026-08 TeX) "It's shown that (†) holds for the ADE quiver case in [Webqui, Th. 5.1]" for its fixed but
   arbitrary `ξ`. The cited proof (1409.4461 `alg-bla`) gives (†a). It gives (†b) only for the tensor-product chamber,
   through Li 8.2.1(4), and for the opposite chamber by symmetry (`τ` and Lemma 24.15, or Li for the reversed datum).

*[After R24b (E4):]* item 1 rests on a proof that the source itself calls "only a sketch": "This is sufficiently similar to
the proof of Proposition `prop-L` that we only give a sketch" (1409.4461, proof of `alg-bla`, read in the TeX). The sketch
includes the descent from `p^*𝓜` (a summand of some `L_𝐢` on the larger datum) to `𝓜`. I did not fill in the details.

**Lemma 24.15 [proved, from the cited theorems].** Let `U_ξ` be the set of types whose `pO`-simple has `ξ`-unstable singular
support, and `N_ξ` the set of types killed in `T^ξ` (= types `T` with `e(s)L_T ≠ 0` for some unsteady `s` = types whose
`pO`-simple is a summand of an unsteady `L_σ`). Then `N_ξ ⊆ U_ξ` and `#(types ∖ U_ξ) = |W/W_P|`. Hence
`|Irr T^ξ| ≥ |W/W_P|`, **with equality iff (†b)_ξ holds**.

*Proof.*
1. *`N_ξ ⊆ U_ξ`.* For `σ` unsteady there is `γ` with `⟨ξ, γ⟩ > 0` and `(T^*V)_γ ⊇ (T^*V)_σ` (1611.06541, Def. before
   `lem:unsteady-unbounded`); by Hilbert–Mumford every point of `(T^*V)_σ` is `ξ`-unstable, so `red_ξ(L_σ) = 0` and every
   summand of `L_σ` has unstable singular support. (This is the mechanism behind `thm:steadied` and `thm:O-fully-faithful`;
   I use it as stated there.)
2. *Simples of `O_g(M_ξ)`.* `red_ξ : pO → O_g` is exact with a left adjoint `red_!` and `red ∘ red_! ≅ id` (1409 Prop.
   `red-functor`, Cor. `preO-quotient`), so it is a Serre quotient functor: the simples of `O_g(M_ξ)` are the `red_ξ(S)`,
   `S` a simple of `pO` with `red_ξ S ≠ 0`, pairwise non-isomorphic. By (†a) these `S` are the types outside `U_ξ`.
3. *Counting.* `O_g(M_ξ)` is highest weight with standard objects indexed by the `𝕋`-fixed points when these are isolated
   (BLPW II Prop. 5.17 `ghw`, as read by R24). Maffei's `H × 𝕊`-equivariant isomorphism `M_η(v, w) ≅ M_{wη}(v, w)`
   (1409.4461 §4.4, Prop. citing [MaffWeyl, Th. 26]; at weight 0 the dimension vector is fixed by `W`) is `𝕋`-equivariant,
   and `M_η^𝕋 = ∐_{v_1+v_2=v} M_η(v_1, ω) × M_η(v_2, ω^*)` consists of `|W/W_P|` points (proof of 1409.4461 Thm. 5.5:
   minuscule factors are points or empty; count `#{(μ_1, μ_2) ∈ Wω × Wω^* : μ_1 + μ_2 = 0}`). So `#(types ∖ U_ξ) = |W/W_P|`.
4. `Irr T^ξ = types ∖ N_ξ ⊇ types ∖ U_ξ`; the cardinalities agree iff `N_ξ = U_ξ`, which is (†b)_ξ (it says `U_ξ ⊆ N_ξ`). ∎

**Theorem 24.16 (chamber quotients are Koszul, given (†b)_ξ) [proved from the cited theorems, assuming (†b)_ξ].** Let
`ξ` be generic with (†b)_ξ. Then:
(i) `T^ξ` is Koszul in its grading (Webster's = the project's, self-dual normalisation);
(ii) the cup's minimal resolution is linear at every `T ∈ Irr T^ξ`: `P_T⟨j⟩` occurs in `P_h` only for `j = h`;
(iii) `T^ξ` is graded Morita equivalent to `T^+` [this part also uses BGS Cor. 2.5.2, uniqueness of Koszul gradings —
recalled, not re-read].

*Proof.*
1. (†a) (Lemma 24.14) and (†b)_ξ give (†′)_ξ. By `thm:O-fully-faithful`, `RHom^*(red L, red L)^{op} ≅ A/I_ξ` as a formal
   dg-algebra (Ext-degree = Webster's grading), and by `rem:steady` `I_ξ = I_{>0}`; with Theorem 24.13(a), `A/I_ξ = T^ξ`.
2. `O_g(M_ξ)` is Koszul in its Hodge grading: 1409.4461 Cor. after Thm. 2.19 (`maltese-koszul` + BLPW II 5.17), whose
   hypotheses are (✠) (Lemma 24.14.2; a statement about `pO`, so valid for every `ξ`) and isolated `𝕋`-fixed points on `M_ξ`
   (Lemma 24.15.3).
3. 1409.4461 Prop. (§2.5): under (✠) the endomorphism algebra `R^!` of the projective generator of `O_g` is the quadratic
   dual of the Ext-algebra `R` of its simples; `R = RHom(red L, red L) = T^ξ` (step 1, formal and pure). `R^!` Koszul ⇒
   `R = (R^!)^!` Koszul. This is (i).
4. (ii): Prop. 24.6's proof with Theorem 24.13(b),(c) in place of Theorem 24.4 and (i) in place of Theorem 24.5.
5. (iii): Maffei's isomorphism induces an equivalence `O_g(M_ξ) ≅ O_g(M_η)` (1409.4461 §4.4, Prop. "The isomorphism of
   varieties `φ` induces an equivalence of categories `(O_g)^η_ν ≅ (O_g)^{wη}_{wν}` for any fixed cocharacter `𝕋 → H`",
   periods matched by `χ ↦ wχ`). Both sides are Koszul (step 2); by uniqueness of Koszul gradings the equivalence lifts
   to the graded categories; Koszul duality turns it into a graded Morita equivalence `T^ξ ~ T^+`. ∎

*Status of (†b)_ξ.*
* `ξ ∈ ±C_+`: Li (lit). Theorem 24.16 then re-proves Theorems 24.4–24.5 and Prop. 24.6.
* ~~**[computed, by R24's data]** For sl_4 ω_2, D_4 ω_1, sl_5 ω_2, **in every chamber** `|Irr T^ξ| = |W/W_P|` (6 / 8 / 10 for
  each of the 20 000 random `ξ`, `R24_logs/chambers.log`); by Lemma 24.15 this *is* (†b)_ξ. (Characters computed mod
  `p ≈ 2^31`; that they agree with characteristic 0 is assumed, as everywhere in 21–23.)~~ *[Replaced after R24b (E2):]*
  **[computed by R24b, exhaustive]** For sl_4 ω_2, D_4 ω_1, sl_5 ω_2 `|Irr T^ξ| = |W/W_P|` (6 / 8 / 10) in **every** one
  of the 62 / 3300 / 3300 regions of the refined arrangement (`checks/R24b_regions.py`, §6.1 Remark); by Lemma 24.15 this
  is (†b)_ξ for every generic `ξ`. **Characteristic:** for sl_4 ω_2 and D_4 ω_1 the characters used are those of
  characteristic 0 (Lemma 24.24, `checks/24_char0transfer.py`), so (†b)_ξ holds there in characteristic 0 for every
  generic `ξ` **[proved, given computations]**. For sl_5 ω_2 the statement is mod p. It passes to characteristic 0 given
  (LI) of §6.5, or given a characteristic-0 certificate of the kind Lemma 24.24 uses (not done).
* **[computed, vertex data; after R24b]** For sl_6 ω_2 and sl_6 ω_3, `checks/24_vertexchambers.py` (§7) settles 100 of 720
  and 92 of 720 Weyl chambers. In each settled chamber `|Irr T^ξ| = |W/W_P|` = 15 / 20 for every generic `ξ` in it, in
  characteristic 0, and the Ext multiset is the Schubert multiset. The other chambers are not decided by vertex data.
* **[expected, reduced]** In general. 1611.06541's Proposition after (†′) derives (†′) from its Conjecture `cuspidal`. Read
  closely, the only use of the conjecture in the (†b)-part of that proof is: the simple `M'` on the Levi datum
  `(G_β, 𝕍_β)` produced by `lem:unstable-induce` (from Kempf's optimal cocharacter, `⟨ξ, β⟩ > 0`) is a summand of an
  induction from `𝕍_{β''} = 0` — i.e. (†a) for the Levi datum. For quiver data with tensor-product flavour, `𝕍_β` is the
  representation space of the `β`-graded quiver, a disjoint union of copies of subquivers of the ADE diagram with framings,
  for which (†a) is again 1409.4461 Thm. 5.1 (Prop. `prop-L` when unframed). **Not checked here:** that `M'` lies in the
  pre-category O of the Levi datum (singular support in its relative precore, `𝕋`-regular), so that (†a) applies to it.
  If it does, (†b)_ξ — and with it Theorem 24.16 — holds for every chamber and every minuscule pair.
  *[Sharpened after R24b (E6), following R24b §4.3, which reads the same proof.]* For the framed group,
  `(G_β, 𝕍_β) = ∏_{k≠0}` (unframed ADE datum on `V_{•,k}`) × (framed datum on `V_{•,0}`, same framing `W`, tensor-product
  flavour). On the unframed factors (†a) holds for **every** simple equivariant D-module: finitely many orbits, connected
  stabilisers, and every IC sheaf is a Lusztig sheaf in finite type [lit, Lusztig; recalled, not re-read]. So the only
  unchecked point is that the **framed** factor of `M'` is `𝕋`-regular with singular support in its relative precore. The
  inclusion `T^*𝕍_β ∩ precore(V) ⊆ precore(𝕍_β)` is immediate. What is missing is a singular-support estimate for the
  hyperbolic restriction that produces `M'`. Also used, as by Webster: the chamber of `kβ' + β''` indexes an idempotent in
  `I'_φ`. **[open]**

*How `T^ξ` is related to `T^+` (the question asked).*
1. **Actual isomorphism** `T^ξ ≅ T^{w_0ξ}` by `τ` (Theorem 24.13(d)) [proved]. No other symmetry of `T̃` does it: the
   chamber of `ξ` is not changed by relabelling which strands are "left of the red strands" except through `μ`.
2. **Higgs side, abelian equivalence** `O_g(M_ξ) ≅ O_g(M_η)` [lit, 1409.4461 §4.4 via Maffei]: at weight 0 the Weyl group
   acts on the stability parameters with fixed dimension vector, and the reflection isomorphisms are `H × 𝕊`-equivariant.
3. **Graded Morita equivalence** `T^ξ ~ T^+` given (†b)_ξ [Theorem 24.16(iii)].
4. **Derived equivalences** between the categories O of different chambers by twisting functors `𝒯_w` (1409.4461 §4.4: a
   strong braid group action on `⊕_w D^b(O_g^{wη})`, identified with Rickard complexes by [BLet 3.4]); under Koszul duality
   they become shuffling functors on the `T^ξ` side (1611.06541 Thm. B, under (†)) [lit; not used].
5. **Where the cup goes.** Under 3, `L ∈ Irr T^ξ` goes to some `Φ_ξ(L) ∈ Irr T^+` with `Ext^*_{T^+}(Φ_ξL, Φ_ξL) ≅
   Ext^*_{T̃}(L, L) = H^*(G/P)` (Theorem 24.13(b); independent of `ξ`). *In type A this forces `Φ_ξ(L) = L`* [proved, given
   Cor. 24.7's chain `T^+ ≃ Perv_{(B)}(Gr(k,n))`]: in `D^b_{(B)}(X)`, `Ext^m(IC_x, IC_y) = 0` for `m > d_x + d_y` (stalks of
   `IC_x` on a cell `C_z` in degrees `≥ −d_x`, costalks of `IC_y` in degrees `≤ d_y − 2d_z`), so `Ext^{2N}(S, S) ≠ 0` forces
   `S = IC(X) = L`. In general [expected]; [computed by R24]: in every chamber of the three cases the multiset of
   `(codim, Ext/t^{codim})` over `Irr T^ξ` is the Schubert multiset of `G/P` (including D_4 ω_1).

### 6.4 Consequence (B2): linearity at all chamber types

**Corollary 24.17.** Let `𝒞 := ∪_ξ Irr T^ξ` (the *chamber types*).
1. [proved, assuming (†b)_ξ for all chambers] The cup's minimal resolution is linear at every type in `𝒞`.
2. ~~[proved, given R24's finite computation of (†b)_ξ, done mod p]~~ *[Relabelled after R24b (E2).]* For sl_4 ω_2 and
   D_4 ω_1: **[proved, given computations, in characteristic 0]** — R24b's exhaustive enumeration of all regions
   (`R24b_regions.py`) together with Lemma 24.24 (`24_char0transfer.py`) gives (†b)_ξ for every generic `ξ` in
   characteristic 0, and then Theorem 24.16 gives linearity at all 33 / 113 chamber types (of 34 / 124). For sl_5 ω_2:
   **[proved, given R24b's exhaustive computation, which is mod p, and (LI) of §6.5]** — (†b)_ξ for every `ξ` and
   linearity at every characteristic-0 chamber type (10 per chamber). That these number 131 (of 143) in characteristic 0
   needs, in addition, a bijection of simples that preserves supports (§6.5, step 3). Without (LI) the statement concerns
   the mod-p characters only. For sl_4 ω_2 this leaves exactly one type, §8. (Linearity at *all* types of these three cups is computed directly anyway — 21; the point here is the proof.)
3. [proved in type A, given (†b)_ξ and Cor. 24.7's chain; expected in general; computed in the three cases] For
   `T ∈ Irr T^ξ` the Ext polynomials form the Schubert multiset `{t^{codim X_w} IP(X_w)}` of `G/P` — those of the
   Schubert varieties of one Borel. That the Borel is `B_ξ` and that the type `T` corresponds to the translated Schubert
   variety `w X_v` with that polynomial is the geometric model (23 §§1–4) [computed]. This is Conjecture 23.2.1(iii) for
   all `K_T` that are `W`-translates of Schubert varieties.

### 6.5 From mod p to characteristic 0 *[new after R24b (E2)]*

*Setting.* `T̃_ℤ` is the KLRW algebra over `ℤ` at parameters 1; for `κ = ℚ` or `F_p`, `T̃_κ = T̃_ℤ ⊗ κ` is the algebra of the
project over `κ` at generic parameters (21 Remark 1.2, §1.1). By the basis theorem (F1) every `e(s)T̃_ℤe(t)` is a free
`ℤ`-module of finite rank in each degree. Fix the block `ν`, which has finitely many states. For a finite-dimensional graded
module `M`, put `ch(M) := (dim_q e(s)M)_s ∈ ℤ[q^{±1}]^{states}`. Graded simple modules are finite-dimensional: `T̃_κ` is a
finitely generated module over the non-negatively graded central subalgebra `Z_κ` of colour-symmetric polynomials in the
dots (F1), with `(Z_κ)_0 = κ`; graded Nakayama gives `Z_+S ≠ S`, so `Z_+S = 0` for a simple `S`, and `S` is a module over
the finite-dimensional algebra `T̃/Z_+T̃` [proved, standard]. Simples of `T̃_ℚ` are absolutely irreducible (base-change
paragraph of Theorem 24.2). `Irr_0`, `Irr_p` denote the graded simples up to shift in characteristic 0 and `p`;
`Irr_0 T^ξ`, `Irr_p T^ξ` those with `ξ`-steady support.

**Step 1 (reduction mod p) [proved, standard].** Let `S ∈ Irr_0` and `p` a prime. Choose a homogeneous `v ≠ 0` in `S` and
put `S_ℤ := T̃_{ℤ_(p)}v`. Only finitely many degrees `k` have `(T̃_ℤ)_k v ≠ 0` (as `S` is finite-dimensional), and each
`(e(s)T̃_ℤe(t))_k` is finitely generated. So `S_ℤ` is a finitely generated, torsion-free, hence free graded
`ℤ_(p)`-module, `T̃`-stable, spanning `S` (as `S` is simple). `S̄ := S_ℤ/pS_ℤ` is a graded `T̃_{F_p}`-module with
`ch(S̄) = ch(S)`. Writing its graded composition factors as `ch(S) = Σ_{U∈Irr_p} d_{S,U}(q) ch(U)` with `d_{S,U} ∈ ℕ[q^{±1}]`
gives `supp U ⊆ supp S` whenever `d_{S,U} ≠ 0`. In particular every composition factor of a `ξ`-steady `S` is `ξ`-steady.

**Step 2 (the general argument; R24b §4.4).** Fix a generic `ξ`. Step 1 gives a `ℚ(q)`-linear map
`D_ξ : ℚ(q)^{Irr_0 T^ξ} → ℚ(q)^{Irr_p T^ξ}` with `ch_0 = ch_p ∘ D_ξ` on `Irr_0 T^ξ`. Assume
> **(LI)** the characters `ch(S)`, `S ∈ Irr_0` (one per shift class), are linearly independent over `ℚ(q)`.

Then `D_ξ` is injective, so `|Irr_0 T^ξ| ≤ |Irr_p T^ξ|`. If a mod-p computation gives `|Irr_p T^ξ| = |W/W_P|`, then
Lemma 24.15 (a characteristic-0 statement, `≥`) gives `|Irr_0 T^ξ| = |W/W_P|`, i.e. (†b)_ξ in characteristic 0, and Theorem
24.16 applies at `ξ`.
*Status of (LI).* For KLR algebras this is Khovanov–Lauda, arXiv:0803.4121, **Thm. 3.17** ("The character map
`ch: G_0(R(ν)) → ℤ[q,q^{−1}]Seq(ν)` is injective"; read in the TeX; over the paper's arbitrary ground field). For `T̃` I found
it in none of the sources read (1309.3796, 1611.06541, 1409.4461, 2305.05122) — **[open in the sources read]**. One would
expect to prove it from the standard stratification (KIHRT `tilde-SS`: simples are heads of standardisations of KLR-type
simples) by a unitriangularity argument that reduces it to Khovanov–Lauda 3.17 **[expected; not carried out]**.

**Step 3 (what the counts need).** Injectivity of every `D_ξ` gives (†b)_ξ, but not the number of chamber types
`|∪_ξ Irr_0 T^ξ|`. For that one needs a bijection `Irr_0 ↔ Irr_p` that preserves supports, e.g. decomposition numbers
`d_{S,U} = q^{a}δ_{U,U_S}`. Lemma 24.24 gives exactly this where the project has characteristic-0 data at vertex states.

**Lemma 24.24 (transfer of characters) [proved; its inputs (a), (b), (α), (β) are computations].** Let `𝒱` be a set of
states and `ch_𝒱` the restriction of characters to `𝒱`. Let `p` be a prime. Suppose:
(a) there is a list of `N := |Irr_0|` "types" `T` with Laurent-polynomial vectors `ch_𝒱(T)` and a bijection
    `Irr_0 → {types}`, `S ↦ T_S`, with `ch_𝒱(S) = q^{a_S}ch_𝒱(T_S)`;
(b) a list `𝒰` containing every element of `Irr_p`, with the characters `ch(U)` at **all** states;
(α) the vectors `ch_𝒱(T)` and `ch_𝒱(U)`, `U ∈ 𝒰`, agree up to shifts under a bijection `T ↦ U_T`;
(β) the `ch_𝒱(U)`, `U ∈ 𝒰`, are linearly independent over `ℚ(q)`.
Then for every `S ∈ Irr_0` the reduction `S̄` is `U_{T_S}` up to shift, `S ↦ U_{T_S}` is a bijection `Irr_0 → Irr_p`, and
`ch(S) = q^{b}ch(U_{T_S})` at **every** state. In particular `supp S = supp U_{T_S}`, and every statement about supports
computed from `𝒰` holds in characteristic 0.
*Proof.* By Step 1, `Σ_U d_{S,U}ch_𝒱(U) = ch_𝒱(S)`. By (a) and (α), `ch_𝒱(S) = q^{b}ch_𝒱(U_{T_S})`. By (β), `d_{S,U} =
q^{b}δ_{U,U_{T_S}}`. So `S̄` has a single composition factor, `S̄ ≅ U_{T_S}⟨b⟩`, and `ch(S) = ch(S̄) = q^{b}ch(U_{T_S})`.
The map is a composite of two bijections. ∎

*Where (a) comes from* [computed + proved; R21c §B.4, 21 §11.5]. `𝒱` is the set of vertex states of the cup brane, and the
types are 21's. At every vertex state the exact `ℚ`-rank of the trace form (parameters 1) equals the mod-p rank and
`Σ_T m_T(s)²` (R21c, logs `R21c_logs/char0_{A3_w2,D4_w1}.log`, `p = 268435399`, round-6 types; the round-8 types used
below have the same vertex characters, check (γ) of `24_char0transfer.py`). Lifting idempotents over `ℤ_p`, every computed type `T`
lifts to a graded projective `P̂_T` over `T̃_{ℤ_p}`. The rank equality at a vertex state where `T` occurs makes
`P̂_T ⊗ ℚ_p ≅ P_{S_T}⟨a_T⟩` indecomposable. The map `T ↦ S_T` is injective. Suppose `S_T = S_{T'}` for `T ≠ T'`. The graded `Hom`-spaces between `P̂_T` and `P̂_{T'}` are
free over `ℤ_p` and specialise to both characteristics. So `dim_q Hom(P_T, P_{T'}) = q^{δ}dim_q End(P_T)` and
`dim_q Hom(P_{T'}, P_T) = q^{−δ}dim_q End(P_T)`, with `End(P_T)_0 ∋ id`. In the positive normalisation one of the two
spaces then has a non-zero component of degree `≤ 0`, which contradicts the positivity computed mod p (21 §12.1;
Lemma 24.3's application). Webster's count gives `|Irr_0| = N`: KIHRT `tilde-iso`, 1.3(3), equal to the computed number
of types. So `T ↦ S_T` is a bijection. Finally, `T̃e(s) ⊗ ℚ_p = ⊕_T P_{S_T}⟨a_T⟩^{m_T(s)}` at every vertex state, and
the graded multiplicity of `P_S` in `T̃e(s)` is `dim_q e(s)S` (since `End S = κ`). So
`ch_𝒱(S_T) = q^{±a_T}ch_𝒱(T)`, which is (a).
*Where (b) comes from* [computed, 23]: `23_data/chars_{A3_w2,D4_w1}.json` — 34 / 124 simples mod `p = 2^31 − 1`,
characters at all 180 / 5040 states. The list is complete because its length equals Webster's count (KIHRT `tilde-iso`,
whose statement has no hypothesis on the characteristic of the ground field).
*Computation* (`checks/24_char0transfer.py`, logs `24_logs/char0transfer_{A3_w2,D4_w1}.log`, a few seconds): (α) every
one of the 34 / 124 round-8 types matches exactly one of 23's simples by its normalised vertex character, bijectively
(56 / 288 vertex states); (β) the 34 × 56 and 124 × 288 matrices of vertex characters at `q = 1` have full rank 34 / 124
(a dependence over `ℚ(q)` would kill every maximal minor at `q = 1`); (γ) the round-8 vertex characters are those of the
R21c-certified round-6 types; and every one of 23's simples is non-zero at some vertex state.

**Corollary 24.25 [proved, given the computations named].** For sl_4 ω_2 and D_4 ω_1 the supports of the characteristic-0
simples are those in `23_data/chars_*.json`. Hence R24b's exhaustive enumeration (`R24b_regions.py`) holds in
characteristic 0, for every generic `ξ`. Then `|Irr T^ξ| = |W/W_P|`, which is (†b)_ξ. `Irr T^ξ` depends only on the Weyl
chamber, there are `|W|` = 24 / 192 distinct quotients, and the chamber types number 33 / 113 (of 34 / 124). By Theorem
24.16, the cup's minimal resolution is linear at these 33 / 113 types; this is a proof, not a computation of the
resolution.
For sl_5 ω_2, input (a) is missing: 21 has no characteristic-0 certificate for this cup. A run of 21's round-8 pipeline
on `22_data/brane_A4_w2_canon.json.gz`, with the trace-form test, would supply it (cheap; not done here).

## 7. How many types are chamber types (B2, counts)

**Lemma 24.18 [proved].** Let `X_v = \overline{BvP/P}`, `v ∈ W/W_P`, with weight `μ = vω ∈ Wω` (`X_e` = point ↔ `ω`).
(a) `Stab_W(X_v) = W_{J(μ)}` with `J(μ) = {i : ⟨μ, α_i^∨⟩ ≤ 0}`.
(b) If `wX_{v'} = X_v` for some `w ∈ W`, then `v = v'`.
Hence the number of distinct `W`-translates of Schubert varieties is
`C(g, ω) = Σ_{μ ∈ Wω} |W| / |W_{J(μ)}|`.

*Proof.* *[After R24b (E9): the stabiliser parabolics are now called `Q_J`, `Q`, so that `P = P_ω` keeps its meaning.]*
(a) The stabiliser of `X_v` in `G` is a parabolic `Q_J ⊇ B`, with `i ∈ J` iff `Q_i X_v = X_v` (`Q_i` the minimal
parabolic of `i`) iff `s_i v ≤ v` in `W/W_P` (Demazure); for the minimal representative with weight `μ`, `s_iv < v` iff
`⟨μ, α_i^∨⟩ < 0` and `s_i v ∈ vW_P` iff `⟨μ, α_i^∨⟩ = 0` (minuscule: `s_iμ = μ − ⟨μ, α_i^∨⟩α_i`, and going down in weight is
going up in Bruhat order). And `ẇ ∈ Q_J ⟺ w ∈ W_J`. (b) `X_{v'} = w^{-1}X_v` is stable under `B` and `w^{-1}Bw`, hence
under the parabolic `Q ⊇ B` they generate. `w^{-1}Bw ⊆ Q` is `Q`-conjugate to `B`, say `w^{-1}Bw = pBp^{-1}` with
`p ∈ Q`; then `p^{-1}ẇ^{-1} ∈ N_G(B) = B`, so `ẇ^{-1} ∈ Q`, hence `X_v = wX_{v'} = X_{v'}` and `v = v'`. Then sum
`|W/Stab|` over `v`. ∎

*Computation* (`checks/24_chambercount.py`, log `checks/24_logs/chambercount.log`; prediction 33 / 131 / 113 recorded in the
script before the run — confirmed; `#types` recomputed with R24's `R24_counts.count`):

| case | `\|W\|` | `\|W/W_P\|` | `2\|W/W_P\|−1` (Prop. 24.6, theorem) | `C(g, ω)` (chamber types) | `#types` | `C/#types` | extra types |
|---|---|---|---|---|---|---|---|
| sl_3 ω_1 / sl_4 ω_1 | 6 / 24 | 3 / 4 | 5 / 7 | 7 / 15 | 7 / 15 | 100 % | 0 |
| sl_4 ω_2 | 24 | 6 | 11 | **33** | 34 | 97 % | **1** |
| sl_5 ω_2 | 120 | 10 | 19 | **131** | 143 | 92 % | **12** |
| sl_6 ω_2 | 720 | 15 | 29 | 473 | 561 | 84 % | 88 |
| D_4 ω_1 | 192 | 8 | 15 | **113** | 124 | 91 % | **11** |
| D_5 ω_1 | 1 920 | 10 | 19 | 373 | 449 | 83 % | 76 |
| sl_6 ω_3 | 720 | 20 | 39 | 883 | 1 120 | 79 % | 237 |
| D_5 ω_5 (half-spin) | 1 920 | 16 | 31 | 1 115 | 1 630 | 68 % | 515 |
| sl_8 ω_4 (`Λ⁴ℂ⁸`) | 40 320 | 70 | 139 | 44 929 | 97 301 | 46 % | 52 372 |
| D_6 ω_6 (half-spin) | 23 040 | 32 | 63 | 13 349 | 32 948 | 41 % | 19 599 |
| E_6 ω_1 | 51 840 | 27 | 53 | 16 363 | 50 604 | 32 % | 34 241 |
| E_7 ω_7 | 2 903 040 | 56 | 111 | 732 949 | 15 302 509 | 4.8 % | 14 569 560 |

*What the column `C` means, by status.*
* `C(g, ω)` = number of distinct `W`-translates of Schubert varieties [proved, Lemma 24.18].
* `|𝒞| = C(g, ω)` [computed for the three exact cases: R24's unions 33 / 113 / 131 — bold]; [expected] in general (it needs
  the types of `T^ξ` to be the Schubert varieties of `B_ξ` in the geometric model, and equal translates to be equal types).
  *[After R24b:]* the three unions are now exhaustive over all regions (R24b), and in characteristic 0 for 33 / 113
  (Cor. 24.25).
* **sl_6 ω_2 and sl_6 ω_3 against the vertex data of 21 [computed; recorded after R24b].** The prediction `C(sl_6, ω_3) =
  883` has been on record in this table since round 2. The minimal model of the sl_6 ω_3 cup was computed afterwards
  (21 §13, 1120 types). `checks/24_vertexchambers.py` (logs `24_logs/vertexchambers_{A3_w2,D4_w1,A5_w2,A5_w3}.log`)
  takes, for every type `T`, the vertex states carrying `T` and closes them under invertible crossings. This gives a
  subset `S_T` of `supp L_T` (the multiplicities at vertex states are the characteristic-0 ones, 21 §13.6). `T` is
  *vertex-steady* for `ξ` if `S_T` has no `ξ`-unsteady state (Lemma 24.12), and `V_ξ := {T vertex-steady}` contains
  `Irr T^ξ`.
  * *Union (exact LP over ℚ, every `ξ` at once):* the types vertex-steady for some generic `ξ` number **33 / 113 / 473 /
    883** for sl_4 ω_2 / D_4 ω_1 / sl_6 ω_2 / sl_6 ω_3. This is `C(g, ω)` in all four cases, and it equals the exact
    union where that is known (sl_4 ω_2, D_4 ω_1). So for sl_6 ω_3 **at least 237 types are extra** (they are unsteady
    for every `ξ`) and **at most 883 are chamber types**: the prediction 883 is attained by the upper bound.
  * *Per Weyl chamber (all 720, exact):* vertex states see too little of some supports, already in sl_4 ω_2, where 10 of
    the 24 chambers stay undecided (the full-state answer is known there). A chamber is *settled* if `V_ξ` has
    `|W/W_P|` elements for every `ξ` in it; then `Irr T^ξ = V_ξ` in characteristic 0, by `Irr ⊆ V` and Lemma 24.15's
    `≥`. Settled: 14 / 84 / 100 / 92 chambers. In every settled chamber the Ext multiset of `V_ξ` is the Schubert
    multiset. The settled chambers give lower bounds 29 / 105 / 252 / **393** for `|𝒞|`. In the undecided chambers the
    vertex data bound `|V_ξ|` by 7 / ≤ 11 / ≤ 22 / ≤ 30.
  * *My additional prediction for this run (RESUME NOTES, before the run): every chamber settled, union 883.* The union
    part is confirmed; the per-chamber part failed, for the method's reason above, not the mathematics'.
  * So for sl_6 ω_3: **`393 ≤ |𝒞| ≤ 883`, with 883 the prediction**, in characteristic 0. Closing the gap needs the
    characters of the 1120 simples at non-vertex states.
* For sl_n ω_2 the chamber types are exactly 23's model components with at most one parallel class of size `≥ 2`
  (`checks/24_extraA.py`, log `24_logs/extraA.log`, n = 4..7: model 34 / 143 / 561 / 2122, of which 33 / 131 / 473 / 1611).
* For ω_1 of `sl_{n+1}` every type is a chamber type (the coordinate subspaces of `ℙ^n` are translated Schubert varieties),
  consistent with ω_1 being fully proved (21 Prop. 2.2, 23 Cor. 3.2).

**Reading.** The chamber route turns linearity into a theorem (modulo (†b)_ξ) for 97 % of the types of sl_4 ω_2 but for a
fraction that falls fast with the size of the case (46 % for `Λ⁴ℂ⁸`, 4.8 % for `E_7`). The extra types are not a small
correction in general; an argument that reaches them (§8) is needed for the conjecture beyond the smallest cases.

## 8. The extra types (B3)

### 8.1 What they are

*In 23's geometric model [computed there; the descriptions below follow from 23's equations].*
* **sl_n ω_2.** Extra = the components `K(L, π)` with **at least two** parallel classes of size `≥ 2` (pairwise aligned):
  1 / 12 / 88 / 511 for n = 4..7 (`24_extraA.py`). Each is an intersection of translated Schubert varieties:
  `K(L, π) = {V ⊆ ℂ^{[n]∖L}} ∩ ⋂_{B big} {V ∩ ℂ^{[n]∖B} ≠ 0}` (`rank(V → ℂ^B) ≤ 1` iff `V ∩ ker ≠ 0`). With two big classes
  and no loops it is a Richardson variety `X^{B_w}_u ∩ X^{B_w^-}_{u'}` for a suitable `w`: choose a `T`-fixed flag through
  `ℂ^{[n]∖B}` whose opposite flag passes through `ℂ^{[n]∖B'}` (possible since the two subspaces span `ℂ^n`).
  * sl_4 ω_2: the single extra type is `K_{12|34} = ℙ^1 × ℙ^1 = {V ∩ ℂ^{12} ≠ 0} ∩ {V ∩ ℂ^{34} ≠ 0}` — **the Schubert
    divisor intersected with the opposite Schubert divisor.**
  * sl_5 ω_2 (`24_logs/extraA.log`): `{12|345}`, `{123|45}` (dim 3), five of type `{a|bc|de}` (dim 4), five with one loop
    `{ab|cd}` (dim 2).
  * Not every such intersection is a component: of the three `ℙ^1 × ℙ^1` of `Gr(2,4)` only the aligned `{12|34}` is (23
    §3.2). The GT flag `1 < 2 < ⋯ < n` breaks the `W`-symmetry.
* **D_4 ω_1** (23 §4 list). The 11 extra types are: the join `J(Q_{12}, Q_{34})` (two blocks); `Q^4` on `{2,3,4}`
  (`F = {1}`); 8 cones over `Q^2` with a point vertex (`F = {1}`, or `F = {2}, H = {1}`); `Q^2` on `{3,4}` (`F = {1,2}`).
  1 + 1 + 8 + 1 = 11. Again intersections: `{y_j = 0} ∩ Q` is a translated Schubert divisor (the tangent cone at `e_{−j}`),
  so e.g. `Q^4 = {y_1 = 0} ∩ {y_{−1} = 0} ∩ Q` is a divisor intersected with its opposite — the exact analogue of sl_4's
  `ℙ^1 × ℙ^1`.

*On the KLRW side [proved].* `T` is extra iff for every chamber `ξ` the simple `L_T` is non-zero at some `ξ`-unsteady state.
**The sl_4 ω_2 extra type in detail** (`23_data/closed_A3_w2.json`, type `"Q"`, 21's type 14):
* representative state `s_Q = (2 | W_L | 3 1 | W_R | 2)` — one colour-2 strand outside each red strand — with primitive
  idempotent `e(s_Q)` itself (`idempotent_kind: e_s`), so `e(s_Q)L_Q ≠ 0`;
* fixed points `13, 14, 23, 24`; Ext polynomial `t^2(1 + t^2)^2 = t^{codim} IP(ℙ^1 × ℙ^1)`; it occurs in `P_2`, `P_4` (twice),
  `P_6` of the resolution (21, 23 §16.1: first at `h = 2`).
* **Why it is in no chamber quotient** [proved]: by Lemma 24.12, `s_Q` is unsteady for *every* generic `ξ` — through the
  prefix `α_2` if `ξ_2 < 0`, through the suffix `α_2` if `ξ_2 > 0`. Hence `L_Q ∉ Irr T^ξ` for all `ξ`. (Geometrically:
  the two outer colour-2 strands are the two Schubert conditions, one for `B`, one for `B^-`.)

### 8.2 What kind of argument can reach them

**(a) The Serre-duality criterion [proved].**

**Proposition 24.19.** Let `S` be a simple `T̃`-module and suppose
> **(CY_S)** `Ext^h_{T̃}(L, S⟨j⟩)^* ≅ Ext^{2N−h}_{T̃}(S⟨j⟩, L⟨2N⟩)` for all `h, j`

(`N = dim G/P`; the shift `⟨2N⟩` is the one with `Ext^{2N}(L, L⟨2N⟩) ≠ 0`, i.e. the top class of `H^*(G/P)`). Then the
cup's minimal resolution is linear at `S`.

*Proof.* Fix the positive normalisation (Theorem 24.2). Positivity for the resolution of `L`: `Ext^h(L, S⟨j⟩) ≠ 0 ⇒
j ≥ h`. If it is non-zero, (CY_S) gives `Ext^{2N−h}(S, L⟨2N − j⟩) ≠ 0`, and positivity for the resolution of `S` gives
`2N − j ≥ 2N − h`, i.e. `j ≤ h`. So `j = h`. ∎

No self-duality of `S` is used — only positivity, twice, and the shift `(2N, 2N)` being diagonal.
*[After R24b (§2.1 there), which checked every inequality, the shifts and the normalisation:]* the proof uses only the
dimension equalities in (CY_S), with no naturality, and no finite global dimension (all Ext groups involved are
finite-dimensional, since minimal resolutions are by finitely generated projectives). **The diagonal shift is forced,
not assumed.** Suppose (CY_S) held with `L⟨m⟩` in place of `L⟨2N⟩`. Take `S = L` and `h = j = 0`; this gives
`Ext^{2N}(L, L⟨m⟩) ≠ 0`. Linearity at the type of `L`, which is a theorem by Prop. 24.6 since `L ∈ Irr T^+`, then forces
`m = 2N`.

**Corollary 24.20 (a second proof of the linearity in Prop. 24.6, without Koszulity of `T^±`) [proved, from lit].** For
`S ∈ Irr T^+`, (CY_S) holds: KIHRT 1309.3796 Prop. `serre` (the Serre functor of the perfect complexes of `T^λ` is the full
twist of the red strands up to shift) and its Theorem in §"Functoriality" ("for minuscule `λ`, `𝔖 L_co ≅
L_co(−4⟨λ,ρ⟩)[−4ρ^∨(λ)]`", with `4⟨ω, ρ⟩ = 2⟨ω, 2ρ⟩ = 2N`; all modules are perfect since `T^{(ω,ω^*)}` has finite global
dimension, `fin-dim`) give Serre duality with the diagonal shift `(2N, 2N)` in `D^b(T^+)` (KIHRT's sign conventions for
shifts are fixed by their stated consequence `Ext^{4⟨λ,ρ⟩}(L_co, L_co) ≅ Hom(L_co, L_co)^*`); Theorem 24.4 transports it to
`T̃`. Same for `T^-`, and for `T^ξ` whenever `T^ξ ~ T^+` with `Φ_ξ(L) = L` (§6.3). ∎

**(b) The crux: is the cup a `2N`-Calabi–Yau object over `T̃` itself?** By Prop. 24.19, linearity at **every** type —
extra or not — follows from (CY_S) for all simples `S`, i.e. from
> **(CY)** the cup `L` is a `2N`-Calabi–Yau object of `D^b(T̃-fdmod)`: `Ext^h(L, Y)^* ≅ Ext^{2N−h}(Y, L⟨2N⟩)` naturally in `Y`.

Two routes, both **[expected]**:
* *(b1) Coulomb side, Gorenstein property.* The quantised Coulomb branch `𝒜` (type A: `U(gl_n)/J`) has `gr 𝒜 = ℂ[\overline
  W^{ω+ω^*}_0]`, a normal Gorenstein (symplectic) singularity of dimension `2N`; filtered algebras with commutative
  Gorenstein associated graded are Auslander–Gorenstein and Cohen–Macaulay (Björk, Levasseur; recalled), so
  `Ext^i_𝒜(L, 𝒜) = 0` for `i ≠ 2N` for the finite-dimensional `L`, `Ext^{2N}_𝒜(L, 𝒜) ≅ L^∨`, and (CY) holds in
  `D(𝒜-mod)` (given finite projective dimension of `L`). Missing: that Ext between weight (GT) modules computed in the
  weight category `≅ T̃-mod_nil` (KTWWY `co:tilde-main`) equals Ext in `𝒜-mod` — plausible from flatness of `𝒜` over the
  Gelfand–Tsetlin subalgebra (local cohomology of torsion modules vanishes), not checked. ~~Strong form: then
  `RHom_{T̃}(L, T̃) ≅ L^⊛[−2N]`, i.e. **the minimal resolution is self-dual**, `Hom_{T̃}(P_•, T̃)^⋆ ≅ P_{2N−•}⟨2N⟩`.~~
  *[Relabelled after R24b (E7):]* **[heuristic]** "Strong form: then `RHom_{T̃}(L, T̃) ≅ L^⊛[−2N]`" does **not** follow.
  `T̃` is not a weight module, so a statement in the weight category says nothing directly about `RHom_{T̃}(−, T̃)`. The
  Calabi–Yau statement in `D(𝒜-mod)` also needs `pd_𝒜 L < ∞` over the singular `𝒜`. *Remark (R24b §2.2, recorded):*
  `T̃_ν` is free of finite rank over its central ring `Z` of colour-symmetric polynomials in the dots (Krull dimension
  `|ν|`, 4 for sl_4 ω_2). So `RHom_{T̃}(L, Hom_Z(T̃, Z)) = RHom_Z(L, Z)` is concentrated in degree `|ν|`, while (SD) puts
  `RHom_{T̃}(L, T̃)` in degree `2N` (8 for sl_4 ω_2). Hence `Hom_Z(T̃, Z) ∉ add T̃`: `T̃` is not a Gorenstein `Z`-order, and
  (SD) is not a formal consequence of a Frobenius structure over the centre. This is consistent with (b1), where `2N` is
  the dimension of the Coulomb branch and `|ν|` that of its Gelfand–Tsetlin subalgebra.
* *(b2) Cyclotomic approximation.* `T̃ ≈ T^{(Nλ_0, ω, ω^*)}` for large `N` (KIHRT's functor `r_N`, full, faithful in
  bounded degree), whose Serre functor on perfect complexes is the full twist (KIHRT `serre`), which fixes the cup up to
  `⟨2N⟩[2N]` by the ribbon/pitchfork relations of KIHRT's tangle invariant. Missing: perfectness of `L` over
  `T^{(Nλ_0,ω,ω^*)}` and the comparison of the relevant Ext groups with those over `T̃`. (In the toy case sl_2, `ν = α`,
  `T̃ → T^{(N,1,1)}` is a homological epimorphism on the cup — computed by hand: the ideal `T̃x^N e_0T̃ ≅ T̃e_0 ⊗_{κ[x]} e_0T̃`
  is projective as a right module.)

**(c) A stratification reduction [proved as a reduction; not carried out].** Let `β` be a Kirwan–Ness stratum of some
chamber `ξ` that is minimal among the non-zero strata, and `Â := T̃/I_U` with `U` = all strata except `{0, β}` (a KN-upper
set, so `Â` is homologically embedded: Brundan §7 as in Theorem 24.4). Let `e` be the idempotent of the stratum `β`,
`S = L_T` a simple of that stratum, `N = eS` (simple over `eÂe`), and `∇_S := Hom_{eÂe}(eÂ, N)`. If `eÂ` is projective over
`eÂe` (standard stratification), then `RHom_Â(L, ∇_S) = RHom_{eÂe}(eÂ ⊗_Â L, N) = 0` because `eL = 0`; and
`e(∇_S/S) = 0`. *[After R24b:]* this uses `S ↪ ∇_S`. The adjunction gives a map `S → ∇_S` that is non-zero because
`eS = N ≠ 0`, and it is injective because `S` is simple. So `Ext^h_{T̃}(L, S) ≅ Ext^{h−1}_{T^ξ}(L, ∇_S/S)`, and linearity at `S` reduces, given Theorem 24.16, to the
grading of the `T^ξ`-module `∇_S/S` (it must be "linear" for the Koszul algebra `T^ξ`). Which stratum `L_Q` lies in, and the
grading of `∇_Q/L_Q`, I have not computed.

**(d) A numerical identity alone does not suffice [proved].** `T̃` is parity-graded (Lemma 24.3, Application), so every
summand `P_T⟨j⟩` of the minimal resolution has `j ≡ π(T)` mod 2 for a fixed parity `π(T)` (connect the summand to `P_0`
through non-zero components). For `Q`, all `j` are even. Positivity gives `j ≥ h`; the Euler characteristic
`χ_Q(q) = Σ (−1)^h e_{h,j}(Q) q^j` (determined by `K_0`) fixes `Σ_h (−1)^h e_{h,j}` but not the `h`'s: e.g.
`(e_{3,4}, e_{4,4}) = (1, 3)` and `(0, 2)` have the same `χ`. What is missing is exactly an upper bound `j ≤ h`, which is what
(CY) supplies (Prop. 24.19).

**Summary for sl_4 ω_2.** Linearity of the whole resolution is: a theorem at 11 types (Prop. 24.6); a theorem at 33 types
given (†b)_ξ for the 24 chambers, which R24's finite computation verifies (mod p) *[after R24b: exhaustively over all 62
regions and in characteristic 0, Cor. 24.25]*; open at the single type `Q =
K_{12|34}`, where (CY_Q) suffices (Prop. 24.19): `Ext^h(L, L_Q⟨j⟩)^* ≅ Ext^{8−h}(L_Q⟨j⟩, L⟨8⟩)` for all `h, j`. (CY_Q)
follows from the self-duality (SD) of §8.3, which is *computed* for sl_4 ω_2 but not proved.

### 8.3 The minimal resolution of the sl_4 ω_2 cup is self-dual [computed, exact over ℚ]

**Lemma 24.23 (the cup has finite projective dimension) [proved, from the literature; new after R24b (E1)].** For every
simply-laced `g` and minuscule `ω`, `pd_{T̃} L ≤ gl.dim T^+ + ℓ(0) < ∞`, where `ℓ(0)` is the length of the longest chain
in the (finite) poset of Kirwan–Ness strata of the standard stability. Hence the minimal graded projective resolution
`P_• → L` is **finite**, of length `pd L`, by finitely generated projectives.

*Proof.*
1. *A graded triangular basis.* Let `A` be Webster's algebra `A_{I'_φ}` for the tensor-product flavour and a stability
   `ξ ∈ −C_+`. It is Morita equivalent to `T̃` with `A/I_{>0} ↔ T^+` (Theorem 24.4, steps 1–3); projective dimension is a
   Morita invariant. 1611.06541 `lem:E-filtration`: "The data above define a graded triangular basis" in the sense of
   Brundan's Def. 1.1 (`raspberries`), with special idempotents all `e(σ)`, weight poset `Λ` = the KN strata (`σ ↦ β_σ`),
   `H(σ, σ')` a basis of `ι_β(A̲_0)`, and `X`, `Y` the elements `stand(σ, β')^{(⋆)}`. `Λ` is finite, since the block has
   finitely many idempotents. Brundan's order is the opposite of Webster's (24.4 step 4), so the semistable stratum `0`
   is Brundan-**maximal**.
2. *`T^+` is a Δ-layer.* In Brundan's notation `A_{≥0}` is the quotient of `A` by the idempotents `e_μ` with `μ ≱ 0`,
   i.e. by all `e(σ)` with `β_σ ≠ 0`. That ideal is `I_{>0}` (it contains `E_β` for `β ≠ 0`, and conversely
   `e(σ) ∈ E_{β_σ}`), so `A_{≥0} = A/I_{>0} = T^+`. As a left module, `A_{≥0} = ⊕_{β_σ = 0} A_{≥0}1̄_σ =
   j^0_!(⊕_σ A_0 1̄_σ)`, the standardisation of a finitely generated projective `A_0`-module. So it is a **Δ-layer of type
   0** (Brundan Def. `defup`).
3. *Its projective dimension.* Brundan, arXiv:2305.05122, **Lemma 11.1** (`step`; numbering from the TeX counters, one
   counter per section): "the graded projective dimension of a Δ-layer of type `λ` is `≤ ℓ(λ)`", with `ℓ(λ)` the maximal
   length of a descending chain from `λ`. Its proof uses only `gym` and `bggproj`, i.e. the triangular basis; the
   Noetherian and global-dimension hypotheses of that section enter only from Lemma 11.2 on. So `pd_A T^+ ≤ ℓ(0) < ∞`.
4. *`T^+` has finite global dimension.* KIHRT 1309.3796 Prop. `fin-dim`, proof: if all `λ_i` are minuscule, "`T^λ-mod`
   is a highest weight category. Any highest weight category with finitely many simples has finite homological
   dimension". Here `λ = (ω, ω^*)`, both minuscule.
5. *Change of rings.* `L` is a `T^+`-module (Prop. 24.1). Take a graded projective `T^+`-resolution
   `0 → Q_n → ⋯ → Q_0 → L → 0` with `n ≤ gl.dim T^+`. Each `Q_i` is a summand of a sum of shifts of `T^+`, so
   `pd_A Q_i ≤ pd_A T^+`. Dimension shifting along the resolution (Weibel Ex. 4.1.2(1), as in Brundan's proof of `step`)
   gives `pd_A L ≤ n + pd_A T^+`.
6. *The minimal resolution.* `T̃_ν` is Noetherian (finite over its central polynomial ring, F1) and locally
   finite-dimensional and bounded below, so `L` has a minimal graded projective resolution by finitely generated
   projectives (projective covers: Brundan Lemma `tech1`). Every graded projective resolution is the minimal one plus a
   contractible complex, so the minimal one has length `pd L`. ∎

*Same route as 25 Prop. 25.5 [after R25 (E3); paragraph added by 25's round-2 fixer, checked in the TeX of 2305.05122
v2].* Steps 3 and 5 together are, in substance, the proof of Brundan's **Lemma 11.2** (`logs`): "Suppose that we are given
λ ∈ Λ such that A_λ has finite left graded global dimension d(λ). Then any Δ̄-layer of type λ has finite graded
projective dimension that is ≤ ℓ(λ) + d(λ)". Its proof resolves over `A_λ`, applies `j^λ_!` and uses `step`. Here
`λ = 0`, and Brundan's Cartan algebra is all of `T^+`: in `A_{≥0}` the special idempotents of the strata `≠ 0` are killed,
so `ē_0 = 1` and `A_0 = ē_0A_{≥0}ē_0 = A_{≥0} = T^+`. Hence `j^0_!` is inflation, `L` is a `Δ̄`-layer of type 0, and
`d(0) = gl.dim T^+`. Lemma 11.2 gives the bound of Lemma 24.23 in one citation; 25 Prop. 25.5 cites both forms, with this
route as the primary one. Correction to step 3: neither Lemma 11.1 nor Lemma 11.2 uses a Noetherian hypothesis. That
hypothesis enters from Lemma 11.3 (`lugs`) on. The finite global dimension of `A_λ` is a hypothesis of Lemma 11.2 itself,
supplied here by step 4.

*The route R24b suggested, and why it is not used.* Brundan's **Thm. 11.6** (`birdie`): "Assume `A` is unital, both left
and right graded Noetherian, and that each `A_λ` has finite graded global dimension. Then `A` has finite graded global
dimension." `T̃_ν` is unital and Noetherian. But Webster's Cartan algebras `A_β = ē_βA_{≥β}ē_β` (spanned by `ι_β(A̲_0)`,
the steadied quotient of the Levi datum of `β`) would all need finite global dimension. For `β = 0` this is `T^+`
(item 4). For `β ≠ 0` they are built from the steadied quotients of the unframed factors (semicuspidal-type quotients of
finite-type KLR algebras) and of the framed factor, and I have not verified this. So **`gl.dim T̃_ν < ∞` stays [open]**.
Only `pd L < ∞` is needed, and Lemma 24.23 proves it.

*Consequence for (SD).* With `P_•` finite of length `ℓ`, graded Nakayama gives `Ext^ℓ(L, T̃) ≠ 0`: the last map has image
in the radical, so its dual has a non-zero cokernel. So (SD) forces `ℓ = 2N` (R24b §2.2.1). For sl_4 ω_2 the computed
resolution has length 8 = 2N.

**Lemma 24.21 (self-duality ⇒ (CY) ⇒ linear everywhere) [proved].** *[Revised after R24b (E1): finiteness is Lemma
24.23, not an assumption; (SD) up to shift; R24b's shorter proof is now the main proof.]* Let `P_• → L` be the minimal
resolution (finite, by finitely generated graded projectives: Lemma 24.23). Suppose
> **(SD)** `Ext^i_{T̃}(L, T̃) = 0` for `i ≠ 2N`, and the right module `R := Ext^{2N}_{T̃}(L, T̃)` satisfies `R^⋆ ≅ L⟨k⟩` for
> some `k ∈ ℤ`

(`⋆` = the flip anti-involution, turning right modules into left ones). Then `k = −2N`, (CY) holds for every
finite-dimensional graded `Y`, and the resolution is linear at every type.

*The shift is forced (R24b §2.2.6).* `R` is the cokernel of the last map of the complex `Hom_{T̃}(P_•, T̃)`, which is a
minimal complex. So `Hom(P_{2N}, T̃)` is the projective cover of `R`, and `Hom(P_{2N}, T̃)^⋆` that of `R^⋆ ≅ L⟨k⟩`.
`Hom(P_T⟨j⟩, T̃)^⋆ ≅ P_{T^⋆}⟨−j⟩`, where `T^⋆` is the type of `L_T^⊛` (`= T` in the self-dual normalisation, R24 §3.1).
So `P_{2N} = P_L⟨−k⟩`. Linearity at the type of `L` (Prop. 24.6, as `L ∈ Irr T^+`) gives `−k = 2N`.

*Proof of linearity (R24b §2.2.7; no Tor, no Ext adjunction, and no positivity of the resolutions of the other simples).*
Write `P_h = ⊕_{T,j} P_T⟨j⟩^{m_{h,T,j}}`. By (SD) and finiteness, `Q_• := Hom_{T̃}(P_{2N−•}, T̃)^⋆` is a projective
resolution of `R^⋆ ≅ L⟨−2N⟩`. It is minimal: its components are `⋆` of compositions with radical maps, hence radical.
By uniqueness of minimal resolutions `Q_• ≅ P_•⟨−2N⟩`, and comparing summands gives
`m_{h,T,j} = m_{2N−h,T^⋆,2N−j}`. Positivity of the resolution of `L` (Theorem 24.2, self-dual normalisation) gives
`m_{h,T,j} ≠ 0 ⇒ j ≥ h`. Applied to the right-hand side, `m_{h,T,j} ≠ 0 ⇒ 2N − j ≥ 2N − h`. So `j = h`. ∎ In the
normalisation of 24 every `T^⋆ = T` (computed, R24 §3.1), so (SD) makes the multiplicity table symmetric under
`(h, j) ↦ (2N − h, 2N − j)`. That symmetry is the numerical shadow of (SD); the converse is not claimed.

*Second proof of (CY) (the round-2 proof, kept; checked line by line by R24b §2.2).* `Hom_{T̃}(P_•, T̃)` is a complex
of finitely generated projective right modules with cohomology `R` in degree `2N` only (finiteness: Lemma 24.23), i.e. a
projective resolution of `R[−2N]`. For finite-dimensional `Y`, `Hom(P_h, Y) = Hom(P_h, T̃) ⊗_{T̃} Y`, so
`Ext^h(L, Y) ≅ Tor^{T̃}_{2N−h}(R, Y)`. By the graded tensor–Hom adjunction, `Tor_k(R, Y)^* ≅ Ext^k(Y, R^∨)` with `R^∨ =
Hom_κ(R, κ)` as a left module, and `R^∨ = (R^⋆)^⊛ = L^⊛⟨2N⟩ ≅ L⟨2N⟩` (the cup's character is palindromic about 0, R24 §3.1;
`c_L = 0`). So `Ext^h(L, Y)^* ≅ Ext^{2N−h}(Y, L⟨2N⟩)`. ∎

**Computation** (`checks/24_selfdual.py`, log `checks/24_logs/selfdual_A3_w2.log`, dual complex stored as
`24_logs/selfdual_dual_A3_w2.json`; 57 s, 0.62 GB). Input: the explicit minimal resolution of sl_4 ω_2 over the KLRW algebra
(23 §16.1, `23_data/closed_A3_w2.json`, 100 summands, 438 components). Output, exact over `ℚ` at parameters 1, at all 180
states of the block, in all degrees:
* `⋆` is an anti-involution on the data: `⋆⋆ = id` on all 438 components and 100 idempotents; `⋆(xy) = ⋆(y)⋆(x)` on all
  1886 composable pairs of components.
* The `⋆`-dual complex (`Q_{8−h} = ⊕_{h(a)=h} T̃⋆(g_a)`, components right multiplication by `⋆(x_{ab})`) has `d² = 0` and
  is **exact in every homological degree `≥ 1` at every state**; its `H_0` is one-dimensional at exactly `W2 2 1 3 2 W2` and
  `W2 2 3 1 2 W2` — the two states where the cup lives (= `H_0` of the original complex, `23_logs/exactfile_closed_A3_w2.log`)
  — so `H_0 ≅ L` up to a grading shift, which is `⟨−8⟩` by the degrees of the summands. Negative control (`H_7` without
  the last map) non-zero at 180 of 180 states.
* *Prediction* (recorded before the run, RESUME NOTES): confirmed, except that I had written "the 6 states" — a slip: the
  cup lives at the 2 linear extensions `2 1 3 2`, `2 3 1 2` of its heap, as 23's exactness log shows.

So **(SD) holds for sl_4 ω_2**, with `2N = 8`. For sl_4 ω_2 this adds no new proof of linearity — the resolution used is
itself the computed (linear) one — but it identifies the mechanism: by Lemma 24.21 and Prop. 24.19, *(SD) for every minuscule
pair would make the whole resolution linear, extra types included*, using only positivity (Theorem 24.2). (SD) is exactly
what route (b1) predicts (the quantised Coulomb branch is Gorenstein of dimension `2N`, and `L` is finite-dimensional).

**Independent confirmation and new evidence [computed by R24b; recorded after R24b].**
* *Method (R24b §2.3).* R24b uses a fibre criterion: its Lemma R1, proved there, on bounded complexes of free modules
  over the dot polynomial ring `S_s` of a state. It has its own implementation of `⋆` (`⋆⋆ = id` and
  anti-multiplicativity on 300 random pairs of basis elements with dots) and exact linear algebra over `ℚ`, without
  Singular (`checks/R24b_sdfiber.py`).
* *sl_4 ω_2, all 180 states* (log `R24b_logs/sdfiber_A3_w2.log`). For both the original and the dual complex, 178
  states are acyclic and the two cup states give `[1,4,6,4,1]`. The internal degrees are 0, …, 8 for the original and
  −8, …, 0 for the dual. Hence `Ext^i(L, T̃) = 0` for `i ≠ 8` and `R^⋆ ≅ L⟨−8⟩`: **(SD) is confirmed by a second, independent
  method**, which also re-proves that 23's complex resolves `L`. The negative controls fire (`…_neg.log`). R24b also
  reran `24_selfdual.py` verbatim: identical output and an identical dual complex (`R24b_logs/rerun24_selfdual_A3_w2.log`).
* *D_4 ω_1* (complex `23_data/kosz_D4_w1.json`, `2N = 12`). Both cup states give `[1,6,15,20,15,6,1]`, in degrees
  0, …, 12 for the original and −12, …, 0 for the dual (`R24b_logs/sdfiber_D4_w1_cup.log`). **96 random states**: all
  acyclic for both complexes (`…_s11…s16.log`).
* *sl_5 ω_2* (complex `23_data/kosz_A4_w2.json`, `2N = 12`). All **5 cup states** give the same pattern
  (`…_A4_w2_cup.log`), and **32 random states** are acyclic for both complexes (`…_s21.log`, `…_s22.log`).
* R24b's caveat: for D_4 ω_1 and sl_5 ω_2 the dual's homology is `Ext(L, T̃)^⋆` only where the original complex is known
  to be a resolution, which is shown only at the states tested. So these two cases are **evidence, not proof**. A run over
  all 5040 states (about 10.5 h each in chunks of 16) would prove (SD) for both (R24b repair item 8; not done here).
* *The numerical shadow of (SD) in all three exact cases* (`checks/R24b_palin.py`, log `R24b_logs/palin.log`, from 21's
  mod-p tables). In the self-dual normalisation every one of the 34 / 143 / 124 types is linear, and its multiplicity
  table is symmetric under `h ↦ 2N − h` (the Ext polynomials are palindromic about `t^N`). *Further case, from 21 §13.3
  (computed by front 21):* sl_6 ω_3, 1120 types, every Ext polynomial symmetric about `h = 9 = N`, consistent with (SD) for
  the first cup with a colour three times.

**Conjecture 24.22 [expected; computed for sl_4 ω_2 by two independent methods; supported at sampled states of D_4 ω_1 and
sl_5 ω_2 (R24b)].** For every minuscule pair, `RHom_{T̃}(L, T̃) ≅ (L⟨−2N⟩)^⋆[−2N]`:
the minimal resolution of the cup is self-dual. (By Lemma 24.21 it implies linearity at every type.) *[After R24b:]* no
finiteness hypothesis is needed (Lemma 24.23), and "up to shift" suffices (Lemma 24.21). The round-2 sentence "Not tested
for D_4 ω_1, sl_5 ω_2" is out of date and withdrawn; see the evidence above.

## Status

**Round 3 (after R24b) — new or relabelled.**
* *Proved (from the literature, hypotheses checked in the TeX):* **Lemma 24.23**, `pd_{T̃} L < ∞` for every minuscule
  pair (Brundan 2305.05122 Lemma 11.1 `step` + Webster 1611.06541 `lem:E-filtration` + KIHRT `fin-dim`). Hence
  the finiteness in Lemma 24.21 and Conj. 24.22 is **derived, not assumed**. Not proved: `gl.dim T̃_ν < ∞` (Brundan Thm.
  11.6 `birdie` would give it, but needs finite global dimension of every Cartan algebra `A_β`, unverified) **[open]**.
* *Proved:* Lemma 24.21 in its revised form: (SD) up to shift; the shift is forced; R24b's short proof. Steps 1–3 of
  §6.5 (reduction mod p; injectivity of `D_ξ` given (LI)) and Lemma 24.24 (transfer, given (a), (b), (α), (β)).
* *Proved, given computations, in characteristic 0 (Cor. 24.25):* for sl_4 ω_2 and D_4 ω_1, (†b)_ξ for **every**
  generic `ξ`, `|W|` quotients, chamber types 33 / 113, and linearity there by Theorem 24.16. Inputs: R24b's exhaustive
  regions (`R24b_regions.py`) + 21/R21c's characteristic-0 vertex certificates + `24_char0transfer.py`.
* *Mod p only:* the same for sl_5 ω_2 (R24b's exhaustive regions, 131 chamber types). It passes to characteristic 0 given
  **(LI)** (linear independence of the characteristic-0 characters of simple `T̃`-modules), which is **[open in the sources
  read]** (the KLR case is Khovanov–Lauda Thm. 3.17), or given a characteristic-0 certificate (not done).
* *Computed (vertex data of 21, characteristic 0):* sl_6 ω_2 / sl_6 ω_3. The types steady for some `ξ` number exactly
  473 / **883** = `C(g, ω)`, with 88 / **237** extra types that are proved unsteady for every `ξ`. Chamber types: 252 ≤
  `|𝒞|` ≤ 473 and **393 ≤ `|𝒞|` ≤ 883**. 100 / 92 Weyl chambers are settled, and in each `(†b)_ξ` holds with the Schubert
  Ext multiset (`24_vertexchambers.py`). **The §7 prediction 883 agrees with the data** (as the upper bound; the lower
  bound needs characters at non-vertex states).
* *Computed by R24b (independent):* (SD) for sl_4 ω_2 at all 180 states by a second method; (SD) at both cup states and 96
  random states of D_4 ω_1, and at all 5 cup states and 32 random states of sl_5 ω_2 (evidence, not proof); multiplicity
  tables symmetric under `h ↦ 2N − h` in all three exact cases.
* *Computed by front 21, round 8 (21 §13), recorded here:* the sl_6 ω_3 cup. There are 1120 types. The 39 types of
  `Irr T^±` have exactly the Schubert Ext polynomials of `Gr(3,6)`, for each Borel, which **confirms Prop. 24.6 / Cor.
  24.7 on new data**. Every Ext polynomial is symmetric about `h = 9`.
* *Lit, corrected:* (†b)_ξ for chambers other than `±C_+` is **claimed** in 1611.06541 (l. 2630) but not proved in the
  cited source (E3); 1409.4461 `alg-bla`'s proof is a sketch (E4).
* *Open, unchanged:* (†b)_ξ for general chambers (the framed-factor singular-support step, §6.3); (CY)/(SD) over `T̃` in
  general; (LI) for `T̃`; `gl.dim T̃_ν < ∞`.

**Round 2 (after R24) — new.**
* *Proved:* Lemma 24.12 (steadiness condition for every stability); Theorem 24.13 (every chamber quotient is homologically
  embedded in `T̃` and contains the cup; `τ : T^ξ ≅ T^{w_0ξ}`); Lemma 24.15 (`|Irr T^ξ| ≥ |W/W_P|`, equality ⟺ (†b)_ξ);
  Lemma 24.18 (count of `W`-translates of Schubert varieties); Prop. 24.19 (Serre duality + positivity ⇒ linearity);
  Cor. 24.20 (second proof of Prop. 24.6's linearity via KIHRT's Serre functor); the KLRW-side reason why `K_{12|34}` is in no
  chamber quotient.
* *Proved assuming (†b)_ξ:* Theorem 24.16 (Koszulity of `T^ξ`, linearity at `Irr T^ξ`, graded Morita equivalence with
  `T^+` — the last using BGS 2.5.2 as recalled); Cor. 24.17.1. In type A also `Φ_ξ(L) = L` and the Schubert Ext multiset.
* *Proved given a finite computation (R24's, mod p):* linearity at 33 / 113 / 131 types of sl_4 ω_2 / D_4 ω_1 / sl_5 ω_2.
  *[After R24b: exhaustive (R24b) and, for 33 / 113, in characteristic 0 (Cor. 24.25); see Round 3.]*
* *Proved:* Lemma 24.21 (self-dual resolution (SD) ⇒ (CY) ⇒ linear at every type, by positivity). *[After R24b: the
  finiteness it assumed is now Lemma 24.23.]*
* *Computed (exact over ℚ):* (SD) for sl_4 ω_2 — the `⋆`-dual of the minimal resolution is a resolution of `L⟨−8⟩`
  (`24_selfdual.py`); Conjecture 24.22 ((SD) for every minuscule pair) is the proposed route to the extra types.
* *Computed:* chamber-type counts `C(g, ω)` for all minuscule pairs incl. `Λ⁴ℂ⁸`, D_6 half-spin, E_6, E_7 (§7 table);
  the extra types of sl_n ω_2 in 23's model (`24_extraA.py`).
* *Lit, checked:* (†a) and (✠) for every stability (stability-free, 1409.4461 Thm. 5.1's proof); (†b)_ξ for `ξ ∈ ±C_+` (Li).
* *Open:* (†b)_ξ for the other chambers (reduced in §6.3 to one check in Webster's framework); (CY) over `T̃` (the extra
  types); `|𝒞| = C(g, ω)` beyond the three exact cases (expected).
* *Recalled, not re-read:* Tingley–Webster (MV polytopes), BGS Cor. 2.5.2, Björk/Levasseur (Auslander–Gorenstein),
  absolute irreducibility of KLR simples (Khovanov–Lauda).

**Round 1 (refereed in R24, repaired above).**

**Proved here**
* Prop. 24.1: the cup is the unique simple killed by both violating ideals (= `L_co`, = the unique finite-dimensional
  simple), and `|Irr T^+ ∪ Irr T^-| = 2|W/W_P| − 1`.
* Lemma 24.3: positivity offsets are unique up to a constant per component, given a symmetric arrow quiver. Hence 21's
  offsets are Webster's geometric ones. *[After R24 (E6): the symmetry hypothesis is proved for the self-dual
  normalisation given (S); (S) and constant 0 are computed by R24.]*
* **Prop. 24.6: the cup's minimal resolution is linear at all `T^±`-types, for every minuscule pair.** *[After R24: data
  test by R24 (types, normalisation, Schubert polynomials incl. D_4) recorded.]*
* Remark 24.9: `T̃^{(ω,ω^*)}` is not Koszul in every weight space.
* Lemma 24.11: GT modules have associated variety in the GT zero fibre.

**Theorems in the literature used**
* Positivity, purity and formality of `T̃` (1611.06541).
* Koszulity of `T^±` (1409.4461 Thm. 5.5).
* The homological embedding `T^±`-mod ⊂ `T̃`-mod (1611.06541 `lem:stratification` + `thm:steadied`, 1409.4461 Thm. 5.1).
* The criterion "Koszul ⟺ (K)" (1409.4461 Thm. 2.19).
* `B^!-gmod ≅ \widetilde{pO}` (1611.06541 `th:O-ff`).
* The dictionary with integral GT modules (KTWWY `co:tilde-main`, `co:main`).
* Counts (KIHRT `tilde-iso`; KTWWY `lem:tildeP-crystal`).
* `sl_{n+1}` ω_1 Koszul (BLPW 1010.2001 Lemma 8.25).

**Follows, modulo a stated identification:** Cor. 24.7 (type A: Ext polynomials of the Schubert types are
`t^{codim}IP(X_w)`, `Ext(L, L) = H^*(Gr(k, n))`), given (α) `L ↦ L(0)`, whose reason is sketched.

**Expected:** Remark 24.8 (all `W`-translates of Schubert types via all GIT chambers, given (†) for every chamber) —
*superseded by §6, where it is a theorem modulo (†b)_ξ*; link L3 in general.

**Open:** Koszulity of `B` (equivalently (K)); linearity of the cup at the non-cyclotomic types; L4b; L5. No theorem
in the literature implies Conjecture 23.2.1 beyond ω_1 and the Schubert part.

**Not accessed / not read by me:**
* Ovsienko (LAA 2003), and FGR beyond abstracts — read by the sub-reader through citations only.
* Webster–Weekes–Yacobi (quantum Mirković–Vybornov) and Brundan–Kleshchev's papers — not read.
* ~~Brundan's "graded triangular bases" Lemma 7.4 (cited inside `lem:stratification`) — not read.~~ *[After R24: read in
  round 2, §7 of arXiv:2305.05122; see Theorem 24.4.]*
* Aganagic I/II, ADLSZ, KWWY, BLPW 1010.2001 and most of BLPW II — read by sub-readers; quoted as reported.
* The theorem numbers of KTWWY/KWWY/BLPW given above are those inferred by the sub-reader from the TeX counters; the
  labels are verbatim.
