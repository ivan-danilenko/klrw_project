# 30 — The indecomposable projectives of `T̃^{(ω,ω*)}` are Lusztig's canonical basis (Conjecture 27.1(II))

## REVISION NOTES (after R29 §6, P-30.1; R29 fixer, 2026-12-01; changed text marked "[after R29]")

R29 (on front 29) found that `Ae_{s_c}` is not indecomposable at D_6 ω_6, E_6 ω_1, sl_8 ω_4. Marked edits in Cor. 30.10 only:
the hypothesis "26 (F3)" replaced by "KIHRT Lemma 7.3 (`L` a quotient of `Ae_{s_c}`)"; in (a) the parenthesis "the head of
`Ae_{s_c}`" (false at the thresholds, never used) replaced; the optional remark of R29 §3.3 added after the proof (the cover's
class is the canonical basis element labelled `1 ⊗ v_{w_0ω} ⊗ v′_{ω*}`; it is `m_{s_c}` iff `s_c` is whole). **Cor. 30.10 is
unaffected at the thresholds** (R29 §3.3); no other statement of this file changes.

## REVISION NOTES (after R30b, the referee report `R30b_referee.md`; fixer, 2026-11-30; changed text marked "[after R30b]")

**R30b's verdict:** Prop. 30.7′ is a proof after minor repairs R1–R4 (no gap, no circularity; WebCB Cor. 8.10 does not use
Thm 7.4); Lemma 30.7″ is a proof; §5.3 and Thm 30.1(d′) are correct; the notes in 26, 27 are accurate. **Applied** (the
list given to this fixer):
* **R1** — new **Lemma 30.7‴** (§5.1, support of standard modules): KIHRT only *asserts* `e_βS ≠ 0 ⇒ β ≤ α_S` (inside the
  proofs of its Thm 5.8, Prop. 5.17, Prop. 5.26). R30b §4.2's proof, **checked line by line by this fixer**, is written
  out with the details it leaves implicit (the strict reading of KIHRT's `U^κ_i`; the completing diagram `D_2`; why exactly
  the inverted pairs cross). Cited in Steps 1, 2 of Prop. 30.7′ and in the §2 row instead of "KIHRT".
* **R2** — KIHRT Cor. 5.24 (+ Lemma 5.29) cited for the classes of standards and the additivity of `η` along standard
  filtrations (Steps 0, 4; §0; §2).
* **R3** — Step 1(a): the chain argument written out (any linear refinement of the preorder; subquotients
  `S^{κ_φ}⟨deg x_φ⟩` by the dimension count), with the unsigned shifts `⟨deg x_φ⟩`.
* **R4** — "no bilinear form at all" corrected (statement of Prop. 30.7′, §5.2, the R30 notes below): KIHRT Prop. 5.26's
  proof uses KIHRT's Euler-form identification, but only in a form insensitive to `Θ` vs `Θ̄`.
* **R5** — §7: the proofs of Cor. 30.8 and Cor. 30.10 cite (d′); Cor. 30.10's normalisation hypothesis is "`⊛`-self-dual",
  with `κ[P′_T] ∈ B_0` attributed to Thm 30.1(c). **The same restatement in Cor. 30.8's hypothesis** ("normalised by
  `κ[P′_T] ∈ B_μ`, i.e. `⊛`-self-dual" also used (c) for "i.e."; not listed in R30b).
* **R6** — Lemma 30.7″(ii): the hedge "`β` = bar or identity, whichever …" **dropped**, after checking VV's conventions in
  its TeX (VV §0, (0.2): `q[M] = [M[1]]`, `M[r]_i = M_{i+r}`; (2.15), §3.2: KL's grading; (4.4): `γ_𝒜` is `𝒜`-linear): `ι = σ∘γ_𝒜^{−1}`.
* **N1** — 26 §0 bullet: (S) is proved in 24 §3.1's form; the "palindromic in Webster's normalisation" form of 26 §1 is
  not proved and not needed.
* Status labels "not refereed" for Lemma 30.7″ / Prop. 30.7′ in this file (§0, §5.1, §5.3, §8, §10) → refereed in R30b;
  **§10 Status** updated: what Thm 30.1(c) now rests on (R30b §8), what nobody has checked.

**Not applied** (not in the list given to this fixer): R7 (WebwKLR numbering — WebCB Prop. 8.6's content is WebwKLR
Thm 3.5, Thm 4.5, Cor. 4.7 in the latest e-print, not "4.9"; the old citation is still in (I1) and §10); the "not yet
refereed" labels in 27 §0, §11.1 (R30b item 9; 27 is outside this fix).
**Found while checking, not in R30b:** KIHRT's proof of Prop. 5.21 states its key inclusion `x_φ·U^{κ_φ}_{i_φ} ⊆ P_{>φ}` in one
sentence without argument. Step 1(a) and R30b use it as part of the cited Prop. 5.21; it is not re-proved (Step 1(a), §10).

## REVISION NOTES (after R30, the referee report `R30_referee.md`; fixer, 2026-11-30 from ~22:45; changed text marked "[after R30]")

**R30's verdict:** Theorem 30.1 is a theorem modulo the cited literature, minor repairs (E1–E8), none touching the logic.
**All repairs of R30 §10 applied; none declined** (one repair, E8, applied in the strengthened form R30 itself proposes):
* **E1** (§0 caveat (i), §2 table, Thm 30.7 "How the sources give it", §10): the sketch in WebCB Thm 7.4 is now located
  where R30 found it — the real sketch is condition (II) against the **stringy** standard basis; the almost-orthogonality
  sentence is the easy part (three-line argument given, §5.2). Bao–Wang Thm 2.12(1) is described as a second published
  statement with a one-sentence proof resting on WebCB, not an independent proof. **Dependency map** (checked against the
  proofs, not copied): §5.3.
* **Part B (the bypass, new mathematics):** **Proposition 30.7′** (§5.1) proves Thm 30.7(2) — the self-dual indecomposable
  projectives of the cyclotomic tensor product algebra give Lusztig's canonical basis — **without WebCB Thm 7.4**, from
  VV Thm 4.5 (one red strand), WebCB Cor. 8.10 (mixedness) and KIHRT's standard stratification (§5 of KIHRT), ~~with no
  bilinear form at all~~ [after R30b, R4: overstated — no form beyond the one inside KIHRT Prop. 5.26's proof, which is
  insensitive to `Θ` vs `Θ̄`; statement of Prop. 30.7′]. It is a variant of the bypass R30 suggested (R30 §4: Thm 1.9 + Prop. 7.7 + VV 4.5); why the variant
  and not R30's literal route: §5.2. **Status: my argument, checked line by line, NOT refereed.** [after R30b: refereed
  in R30b — proof after minor repairs R1–R4, applied; see the R30b notes above.]
* **E2** (Cor. 30.10(a)): restated for the grading it proves (`L` with `e_{s_c}L` in degree 0); what would identify it with
  25's normalisation is said, and that nothing needs it.
* **E3** (Prop. 30.3(i)): the missing line (`P ≇ P⟨k⟩` for `k ≠ 0`).
* **E4** (§1.4, Lemma 30.5(c)): Fang–He Lemma 3.1 is for `M_ζ ⊗ Λ_λ` only; the several-factor formula is proved by 30's own
  transport argument.
* **E5** (§1.2): `q_W = v` from the identical presentations; almost orthonormality is a consistency check.
* **E6** (Cor. 30.10's proof): one paragraph on exactly what 27 Thm 27.1(I)(b) needs about `T̃` and where it now comes from.
* **E7** (Thm 30.7): WebCB Thm 5.13 is the ungraded `K_0` statement; the graded identification is KIHRT Thm 4.38.
* **E8** (Thm 30.1(d)): restated and proved as **(d′)** independently of (c) (self-dual shift defined by Ψ-invariance).
* **Status** (§10): R30's independent cyclotomic check added; new consistency check `checks/30_posit.py` (§9′).

## RESUME NOTES (keep at the top; saved after every finished step)

* **Fixer after R30 (2026-11-30 from ~22:45).** Read README_FOR_PROVERS, R30 in full, 30 in full, 27 §0, §5.1′, §11,
  26 §0, §1.7, §7.1–7.2, §10.2, §12′, 24 §3.1, 25 §2.6. Sources: WebCB v5 and KIHRT v3 TeX (re-read: WebCB §1, §6, §7, §8;
  KIHRT §4.7 Prop. 4.33, Thm 4.38, Prop. 4.39 and §5 in full up to Prop. 5.26), Bao–Wang (Thm 2.9, 2.12), Fang–He (σ, 14.4.3),
  **Varagnolo–Vasserot arXiv:0901.3992 (e-print fetched; §0, §4 incl. Thm 4.5 and its proof §4.7 read)**. Theorem numbers
  recomputed with my own counter on the TeX (WebCB with `\excise` removed; KIHRT numbers also = its `merged.aux`).
  ~23:05 Part B decided: R30's bypass works in a form-free variant → Prop. 30.7′ (§5.1). ~23:10 `checks/30_posit.py` run
  (sl_4 ω_2 at BIG = (1,2,1), (2,2,2); sl_5 ω_2 at (1,2,2,1); all pass, control detects signs; logs `checks/30_logs/posit_*`).
  Then Part A edits, then Part C notes in 26, 27. **Nothing of mine runs.**
  ~23:40 **Parts A and B done in this file** (REVISION NOTES above; §5.1 Lemma 30.7″ + Prop. 30.7′, §5.2, §5.3 dependency map,
  §6 (d′), §7 E2/E6/Cor. 30.11 notes, §9′, §10). Next: Part C (27 §0, §11.1; 26 §0, §10.2, §12′).
  ~23:55 **Part C done** (marked "[after 30 / R30]": 27 §0 paragraph + two §11.1 rows; 26 §0 bullet, §10.2 bullet, §12′
  head note + sl_7 ω_3 row + two status lines). **Fix finished; nothing of mine runs.** Open: a referee for §5.1
  (Prop. 30.7′, Lemma 30.7″); STATUS.md left to the coordinator.

* 2026-11-30 start (front 30, prover). Read: README_FOR_PROVERS; 27 REVISION NOTES, §0, §5.1′, §§10–11 (incl. §10.8,
  §11.2, §11.3); R27 in full; 24 §§1–3.1 (Thm 24.2, Lemma 24.3, ⊛); 25 §0.0, §§2.6–2.7; 26 §7.1.
* Plan: (1) fetch arXiv TeX sources (KIHRT 1309.3796, WebCB 1209.0051, Fang–He 2510.12154, others as needed) into a fresh
  scratch directory; read Prop. 4.39 + proof, WebCB Thm 8.7 + definitions; (2) write the proof: categorical step (algebra
  map `φ_N`, full, injective in low degrees, own proof from the basis theorem), quantum step (`q_N`), conventions;
  (3) cheap numerical sanity check of the quantum step (sl_4 ω_2, small N) in `checks/30_*.py`.
* ~21:50 sources fetched (KIHRT v3, WebCB v5 — its tarball contains KIHRT's `merged.aux`, which confirms KIHRT's numbers
  4.16, 4.36–4.39, 7.3, 7.5 —, Fang–He v2). Read: KIHRT §Notation, Defs 4.3–4.7, §4.3 (basis, Prop 4.16), §4.7 (Prop 4.33,
  Lemma 4.36, 4.37, Thm 4.38, Prop 4.39 + proof); WebCB §Notation, §1 (Defs 1.1–1.12, Lemmas 1.3, 1.8, 1.13, 1.15, Thm 1.9,
  Prop 1.10), §5 (Thm 5.3, Lemma 5.10, Cor 5.11, Thm 5.13, Prop 5.16, Thm 5.17), §7 (Defs 7.1–7.2, Prop 7.3, Thm 7.4,
  Prop 7.5, Thm 7.8), §8 (Def 8.1, Thms 8.5, 8.7, Prop 8.6, Cor 8.8, Lemma 8.9, Cor 8.10); Fang–He §1 (restatements of
  Lusztig 14.4.6, 14.4.11, Θ, Ψ, 24.1.2, Bao–Wang 2.7), Lemma 3.1, §6.1 (Lusztig 27.3.6, Bao–Wang 2.9). WebCB numbering computed from the TeX counters with the
  `\excise{}` blocks removed (one excised proposition in §8; without removing it one gets 8.8 for `tensor`).
* ~22:10 outcome of the analysis: **route of 27 §11.2 closes** (outcome (A) modulo cited theorems); write-up in progress.
  Key simplifications: `r_M` is extension of scalars along an algebra surjection `φ_M : T̃ → T^{(Mλ_0,λ)}`, injective in
  degrees `< 2(Mm_0 − n(n−1))` (own proof, Prop 30.2; the limit label is called `Mλ_0` in the body); only degree-0
  injectivity is needed for (II); the quantum step is elementary (Lemma 30.4–Prop 30.6).
* ~22:15 sanity check (S1) `checks/30_qN_dims.py` (log `checks/30_logs/qN_dims.log`, 14 s): `q_N` bijective exactly from
  `N = max_i ν_i` on (λ_0 = ρ) in all seven cases; dim 𝕍_0 = 34, 124, 143, 561, 449, 1120, 1630.
* ~22:12 literature search (generic terms): no paper states (II) for the non-cyclotomic algebra; found a second published
  source for the cyclotomic input: Bao–Wang, *Canonical bases in tensor products revisited*, arXiv:1403.0039 (TeX read):
  Thm 2.7, 2.9 (existence/uniqueness of tensor-product canonical bases, Lusztig's conventions), Thm 2.12(1) (Webster's
  indecomposable projectives = that canonical basis, symmetric type, all labels dominant).
* ~22:20–22:50 body §§0–10 written (below); references to Fang–He corrected (their "Preliminary" is §1). **Finished;
  nothing of mine runs.** If resumed: only polishing; the proof is complete modulo the literature listed in §2 (Lusztig's
  book read only in restatements; WebCB Thm 7.4's case (3) is a sketch in the source, Bao–Wang Thm 2.12(1) restates it).

**Notation clash avoided in this file:** `N := dim G/P_ω` (= number of black strands of the cup, as in 25–27); the large
red label of the limit argument is **`Mλ_0`** (27 §11.2 and KIHRT call it `Nλ_0`); `n := ht ν` = number of black strands
in the general statement (`n = N` for the cup).

## 0. Outcome and the theorem

**Outcome (A).** Conjecture 27.1(II) is a theorem — for every simply-laced finite type, every minuscule `ω`, every field of
characteristic 0, every point of non-zero parameters — and in fact for every sequence of dominant red labels and every
weight space. The proof follows the route of 27 §11.2, with all its unchecked steps closed: the categorical step
(KIHRT's functor `r_N`, asserted there without proof) is proved here from the basis theorem (Prop. 30.2–30.3); the quantum
step is elementary (Lemma 30.4–Prop. 30.6); the conventions are matched (§1.5, §5). It is a proof **modulo cited theorems**:
* read in the TeX source: KIHRT (arXiv:1309.3796v3) Defs 4.3–4.7, Prop. 4.16, Lemma 4.37, Thm 4.38; WebCB
  (arXiv:1209.0051v5) Cor. 8.10 with Thm 7.4, Prop. 1.10, Prop. 7.3, Prop. 5.16, Thm 5.17, Thm 5.3; and, as an independent
  published statement of the same cyclotomic input, Bao–Wang (arXiv:1403.0039) Thm 2.9 and Thm 2.12(1)
  [after R30: 2.12(1) is a second statement, not an independent proof];
* **[after R30]** alternatively, **without WebCB Thm 7.4** (Prop. 30.7′, §5.1, fixer's argument, ~~not refereed~~ [after
  R30b: refereed in R30b, proof after minor repairs R1–R4, applied]): WebCB Cor.
  8.10, Props 5.16, 7.3 (bar part), Thms 7.8, Lemma 8.9; KIHRT Thm 4.38 and §5 (Props 5.6, 5.7, 5.21, 5.26, Thm 5.8, Lemma
  5.19; [after R30b] also Def. 5.4 / Prop. 5.3 and Cor. 5.24 (+ Lemma 5.29); the support statement that KIHRT only
  asserts is proved here, Lemma 30.7‴); Varagnolo–Vasserot (arXiv:0901.3992) Thm 4.5; Bao–Wang Thm 2.9 — all read in the TeX source;
* **not read in the source** (Lusztig's book was not accessible): four standard facts of Lusztig, *Introduction to quantum
  groups* — 14.4.11 (canonical basis of `V(λ)` = non-zero `b^-v_λ`), the presentation `V(λ) = M(λ)/ΣU^-F_i^{⟨i,λ⟩+1}v_λ`, 4.1.2 /
  24.1.2 (shape and intertwining property of `Θ`), 27.3.2 / 27.3.6 (tensor-product canonical basis, associativity) — each read
  as restated, with Lusztig's numbers, in Fang–He (arXiv:2510.12154v2, §1 "Preliminary"; their Thm 1.4 restates Bao–Wang 2.7) or Bao–Wang (§2).

Two caveats on the cited literature, stated so that nothing is hidden: ~~(i) WebCB's proof of Thm 7.4 (Lusztig's basis is
"canonical" in Webster's sense) is, for tensor products of several highest weight modules, the sentence "the same argument
extends easily to (3)"; Bao–Wang's Thm 2.12(1) states the conclusion we need (projectives = Lusztig-type canonical basis)
by a different combination (WebCB Props 7.6–7.7 and Thm 8.8 of the version they read, with their Thm 2.9) and is likewise
a one-paragraph argument.~~ **(i) [after R30, E1]** The cyclotomic input Thm 30.7(2) is, in WebCB, Cor. 8.10 + **Thm 7.4**
+ Prop. 1.10. WebCB's proof of Thm 7.4 for case (3) (tensor products of several highest weight modules) is a sketch in
two places (§5.2): the almost-orthogonality sentence ("the same argument extends easily to (3)" — the easy part, argued
in three lines in §5.2), and — **the substantive sketch** — condition (II), unitriangularity of Lusztig's basis against
Webster's *stringy* standard basis ("easily carries over to the more general cases (1-3)" plus an unproved claim about
the lexicographic order). Bao–Wang Thm 2.12(1) states exactly the conclusion needed, but its proof is one sentence
("combining [We12] Props 7.6, 7.7, Thm 8.8 with our Thm 2.9"), all categorical content being WebCB's: a second published
statement, **not an independent proof**. **New in this revision: Prop. 30.7′ (§5.1) proves Thm 30.7(2) without WebCB
Thm 7.4** (VV Thm 4.5 + WebCB Cor. 8.10 + KIHRT §5's standard stratification; fixer's argument, ~~not refereed~~ [after
R30b: refereed in R30b, proof after minor repairs, applied]). Which
statements of this file depend on Thm 30.7(2) at all: the dependency map §5.3 (only Thm 30.1(c), Cor. 30.10(c),(e),
Cor. 30.11(a) (the bijection, not the count), (c) and Remark (iii); Cor. 30.11(b) only as proved here). (ii) The project's algebra is identified with KIHRT's `T̃` by the rescaling of 21 Remark 1.2 /
24 §1.1 (project-internal, refereed); WebCB Cor. 8.10 allows arbitrary `Q`, so no particular sign convention is needed.

**Theorem 30.1.** Let `g` be simply-laced of finite type, `λ = (λ_1, …, λ_ℓ)` a sequence of dominant weights, `ν ∈ ℕ[I]`
with `n := ht ν`, `μ := Σλ_j − ν`, `κ` a field of characteristic 0, and `T̃ := T̃^λ_ν` KIHRT's (non-cyclotomic) tensor product
algebra with black strands of total weight `ν` (Def. 4.5/4.7; any admissible `Q`). Let `𝕍 := f ⊗ V(λ_1) ⊗ ⋯ ⊗ V(λ_ℓ)` (the
"Verma module at infinity", §1.3), `𝕍_μ` its weight-`μ` space, `Ψ` the bar involution of §1.4 and `B_μ` Lusztig's canonical
basis of `𝕍_μ` (Definition 30.0).
(a) `B_μ` exists and is unique; it is a `ℤ[v^{±1}]`-basis of `𝕍^ℤ_μ := ℤ[v^{±1}]·(B(∞) ⊗ B(λ_1) ⊗ ⋯ ⊗ B(λ_ℓ))_μ`.
(b) There is a unique `ℤ[q^{±1}]`-linear isomorphism `κ : K_0(T̃) → 𝕍^ℤ_μ` (`q ↦ v^{−1}`) with `κ[T̃e(s)] = m^{full}_s` for every
state `s` (§1.3); it is the map used in 27 §5.1′ (`κ[T̃g_s⟨N_s⟩] = m_s`).
(c) For every indecomposable graded projective `P` there is exactly one `k ∈ ℤ` with `Ψ(κ[P⟨k⟩]) = κ[P⟨k⟩]`; then
`κ[P⟨k⟩] ∈ B_μ`, and `P ↦ κ[P⟨k⟩]` is a bijection {indecomposable graded projectives up to iso and shift} → `B_μ`.
(d) Writing `P′_b` (`b ∈ B_μ`) for the indecomposable with `κ[P′_b] = b`: `Hom(P′_b, P′_{b′})_d = 0` for `d < 0` and
`= δ_{bb′}κ` for `d = 0` (positivity in this normalisation); `P′_b ≅ (P′_b)^⊛` for the diagram-flip duality; every `P′_b` is
absolutely indecomposable.
**(d′) [after R30, E8 — the same content, independent of (c)].** Every indecomposable graded projective `P` has exactly
one shift `P′ = P⟨k⟩` with `P′ ≅ P′^⊛`, and this is the unique shift with `Ψ(κ[P′]) = κ[P′]`. For two such `P′, P″`:
`Hom(P′, P″)_d = 0` for `d < 0`, `= δ_{P′P″}κ` for `d = 0`; `P′` is absolutely indecomposable. ((d) is (d′) read through the
bijection of (c).)

For the project (`λ = (ω, ω*)`, `ν = ω + ω*`, `μ = 0`, `T̃ ≅ A` at any non-zero parameters) this is **Conjecture 27.1(II)**:
the classes `[P′_T]` of the indecomposable projectives, normalised by Ψ-invariance (equivalently: self-dual), are exactly
Lusztig's canonical basis of `𝕍_0` — the basis computed in 27 §10 (Prop. 30.6(d)). Corollaries for the minimal resolution of
the cup: §7, Cor. 30.10.

## 1. Setting and conventions

### 1.1 Algebras

* `T̃^λ` (KIHRT Def. 4.5, 4.7, read): Stendhal diagrams (red strands labelled `λ_1, …, λ_ℓ` left to right, black strands
  labelled by `I`), modulo the KLR relations, the relations letting black crossings and dots pass red strands, and the
  "cost" relation (a red–black bigon = `λ^i` dots). Composition `ab` = `a` stacked on top of `b`; diagrams read bottom to top.
  `T̃^λ_ν` = the part with black strands of total weight `ν`.
* Degree (KIHRT Def. 4.4, read): black–black crossing `−⟨α_i,α_j⟩`, dot `⟨α_i,α_i⟩ = 2`, red–black crossing `⟨α_i, λ_p⟩ = λ_p^i`.
  This is the project's `q`-grading (24 §1.1).
* Violated diagram (KIHRT Def. 4.3): some black strand is the leftmost strand at some horizontal slice. `T^λ := T̃^λ/K`, `K` the
  two-sided ideal generated by violated diagrams (KIHRT Def. 4.6–4.7). Cutting a violated diagram at a generic slice where a
  black strand is leftmost writes it as `D_1 e(t) D_2` with `t` a **violating state** (a black strand left of all red strands);
  so `K` is spanned by products `x e(t) y` (`t` violating, `x, y` homogeneous).
* **Basis theorem** (KIHRT Prop. 4.16, read): `T̃^λ` has the basis `{ψ_{w,κ′} e(i,λ,κ) y^a}`, where for each bottom state
  `(i,κ)`, top position function `κ′` and `w ∈ S_n` a diagram `ψ_{w,κ′}e(i,κ)` is **chosen** such that the black–black crossings
  form a reduced word of `w` and **no red–black pair crosses twice**; `y^a` are dot monomials. (The choice is arbitrary.)
* The project's algebra `A` at non-zero parameters `≅ T̃^{(ω,ω*)}_{ω+ω*}` (some admissible `Q`) by a homogeneous rescaling fixing
  every `e(s)` (21 Remark 1.2, 24 §1.1).
* `⋆` = the reflection anti-automorphism (KIHRT, before Prop. 4.39: reflect through a horizontal line, sign on same-label
  crossings); degree-preserving, fixes each `e(s)`. It identifies right and left graded modules (`e(s)T ↔ Te(s)`); below all
  modules are **left** modules, KIHRT's right-module statements being transported by `⋆`.

### 1.2 Grading shifts and Grothendieck groups

* Project: `P⟨h⟩` has its generator in degree `h` (`P⟨h⟩_d = P_{d−h}`), `[P⟨h⟩] = q^h[P]` in `K_0` (split Grothendieck group of
  finitely generated graded projectives, a free `ℤ[q^{±1}]`-module on the indecomposables up to shift, by graded
  Krull–Schmidt). `Hom(P, Q)_d` = maps raising degree by `d`; `dim_q Hom(P,Q) = Σ_d dim Hom(P,Q)_d q^d`.
* KIHRT §Notation (read) and WebCB Lemma 1.3 (read): `A(i)_n = A_{i+n}` (degrees lowered), `[A(i)] = q_W^i[A]`. Hence
  `P⟨h⟩ = P(−h)` and `[P⟨h⟩] = q_W^{−h}[P]`.
* KIHRT's and WebCB's `U_q` (§Notation in both, read) is Lusztig's `U` with `v` renamed `q_W` — the same relations
  (`K_μE_i = q_W^{⟨α_i^∨,μ⟩}E_iK_μ`) and the same coproduct `Δ(E_i) = E_i⊗1 + K̃_i⊗E_i`, `Δ(F_i) = F_i⊗K̃_{−i} + 1⊗F_i` — and WebCB's
  canonical bases are almost orthonormal in `δ + q_W^{−1}ℤ[[q_W^{−1}]]`, which for Lusztig's bases is `δ + v^{−1}ℤ[[v^{−1}]]`
  (WebCB Thm 7.4 citing Lusztig 26.3.1). So `q_W = v`, and the project's **`q = q_W^{−1} = v^{−1}`** (as R27 §1.1 found).
  **[after R30, E5]** Precisely: `q_W = v` *is* the identification of the two presentations (KIHRT/WebCB's `U_q` is Lusztig's
  with `v` renamed `q_W`, and `η` is `ℤ[q_W^{±1}]`-linear with `q_W` acting on `K_0` by the shift `(1)`); the
  almost-orthonormality remark above is only a consistency check of that identification, not a derivation. (R30's control
  C2, `q = v`, fails and its test T4, `q = v^{−1}`, passes — R30 §5, §7.)

### 1.3 The quantum side

* `f` = Lusztig's algebra (`θ_i`), `U^- ≅ f`, `B(∞) := ` Lusztig's canonical basis `B` of `f` (Lusztig 14.4.6; restated
  Fang–He §1.6, read): bar-invariant, an `𝒜`-basis of `_𝒜f`, `𝒜 = ℤ[v^{±1}]`.
* `V(λ) := M(λ)/Σ_i U^-F_i^{⟨i,λ⟩+1}v_λ` (Fang–He §1.4's definition, read; Lusztig §3.5), `η_λ = v_λ`; bar on `V(λ)`:
  `\overline{u v_λ} = ū v_λ`. `B(λ) := {b^-v_λ : b ∈ B(∞)} ∖ {0}` is its canonical basis, and `b^-v_λ ≠ 0 ⟺ b ∉ ∪_i fθ_i^{⟨i,λ⟩+1}`
  (Lusztig 14.4.11, restated Fang–He §1.6 and eq. (14.4.11) in §3.2, read). For minuscule `ω`, `B(ω)` is the 0/1 weight basis
  (R27 §1.3).
* `𝕍 := f ⊗ V(λ_1) ⊗ ⋯ ⊗ V(λ_ℓ)`. `F_i` acts on `f` by **left multiplication** and on `𝕍` through the iterated `Δ`; `K̃` never acts on
  the `f` factor. Weight of `y ⊗ w` = `−|y| + wt(w)`.
* For a state `s` of `T̃^λ_ν` (black letters and red letters read left to right) `m^{full}_s ∈ 𝕍` is obtained from `1 ∈ f` by
  reading `s` from left to right: a black letter `i` applies `F_i` to the vector built so far, a red letter `λ_j` tensors
  `v_{λ_j}` on the right. `m_s` = the same with divided powers `F_i^{(a)}` on maximal runs `i^a`; `m^{full}_s = Π[a]!·m_s`. This is
  27 §5.1′/§10.1's convention (left-multiplication model).
* `S := (B(∞) ⊗ B(λ_1) ⊗ ⋯ ⊗ B(λ_ℓ)) ∩ 𝕍_μ` (the **standard basis** of `𝕍_μ`; finite, since `|b| = wt(w) − μ ≤ ν`),
  `ℒ := ℤ[v^{−1}]·S`, `𝕍^ℤ_μ := 𝒜·S`.

### 1.4 The bar involution and the canonical basis of `𝕍_μ`

**Definition 30.0.** `Ψ : 𝕍_μ → 𝕍_μ` is the unique `ℚ`-linear map with `Ψ(cx) = \bar c Ψ(x)` (`\bar v = v^{−1}`) and
`Ψ(m_s) = m_s` for every state `s` (existence and uniqueness: Lemma 30.5). The **canonical basis** `B_μ` is the set of
`b ∈ 𝕍_μ` with `Ψ(b) = b` and `b − e ∈ v^{−1}ℒ` for some `e ∈ S`.

Equivalent description (Lemma 30.5(c)): `Ψ = Θ ∘ (‾ ⊗ Ψ_{V(λ_1)⊗⋯⊗V(λ_ℓ)})`, `Θ = Σ_ν (−v)^{tr ν} Σ_{b ∈ B_ν} b^- ⊗ b^{*+}` the quasi-R-
matrix with its `U^-` part acting on `f` by left multiplication — Lusztig's 27.3.1 / Fang–He Lemma 3.1's construction for a
Verma module `M_ζ ⊗ M′`, which does not depend on `ζ` (R27's code used this form, 27's code the defining property).
**[after R30, E4]** Fang–He Lemma 3.1 treats `M_ζ ⊗ Λ_λ` (one simple factor) only; for several factors the formula is
*proved* by the transport argument of Lemma 30.5(c) (`q_M` + associativity, Lusztig 27.3.6 as restated in Bao–Wang §2.3),
not by Fang–He.

### 1.5 Dictionary of conventions (step (5) of 27 §11.2)

| item | project / 27 | KIHRT v3 | WebCB v5 | Lusztig / Bao–Wang / Fang–He |
|---|---|---|---|---|
| modules | left | right (`P^κ_i = e(i,κ)T`) | left (Lemma 1.3) | — |
| shift on `K_0` | `[P⟨h⟩] = q^h[P]`, degrees raised | `[A(i)] = q^i[A]`, degrees lowered | same as KIHRT | — |
| quantum parameter | `q = v^{−1}` | `q_W = v` | `q_W = v` | `v` (Bao–Wang write `q` for `v`) |
| coproduct | Lusztig 3.1.4 | Lusztig's (§Notation) | Lusztig's (§Notation) | 3.1.4 |
| class of a state | `m^{full}_s`, read left to right, each strand acts on what is left of it | `p^κ_i`: same rule (§4.7) | `v^κ_I`: same rule (before Thm 5.13) | — |
| `U^-` factor of `T̃` | left multiplication on `f` | displayed as a right action (before Prop. 4.39) — see Remark 30.6′ | — | Verma module `M_ζ = f`, left mult. |
| bar involution | `Ψ` fixing all `m_s` | — | `ψ^λ` = Lusztig's `Ψ` (Prop. 7.3) | 27.3.1 |
| canonical basis | `b ≡ e mod v^{−1}ℒ`, Ψ-invariant | — | orthodox = Lusztig's (Cor. 8.10, Thm 7.4) | 27.3.2; Bao–Wang Thm 2.9 |

## 2. Literature: what is used, and whether it was read

| source (version) | statement used | read? |
|---|---|---|
| KIHRT = Webster, *Knot invariants and higher representation theory*, arXiv:1309.3796 **v3** | Defs 4.3–4.7 (violated diagrams, degree, `T̃`, `T`, `T^λ_α`); **Prop. 4.16** (basis); §Notation (Δ, `K^0` conventions); **Lemma 4.37** (`[P^κ_i]` span `K_0(T^λ)`); **Thm 4.38** (`η : K_0(T^λ) ≅ V^ℤ_λ`, `[P^κ_i] ↦ p^κ_i`); Prop. 4.39 + proof (read for comparison; *not used*: its claim "`r_N` full, faithful in degree `d`" is stated without proof, Prop. 30.2 proves it) | read, TeX (numbers confirmed by KIHRT's own `merged.aux`, shipped in WebCB's source) |
| WebCB = Webster, *Canonical bases and higher representation theory*, arXiv:1209.0051 **v5** (Compositio 151 (2015)) | Defs 1.1, 1.2, 1.7, 1.11, 1.12; Lemma 1.3, 1.13; Prop. 1.10 (uniqueness of canonical bases); Thm 5.3 (`hl^λ ≅ T^λ`-pmod); Cor. 5.11; Prop. 5.16, Thm 5.17 (each indecomposable has a unique self-dual shift; humorous); Def. 7.1–7.2, **Prop. 7.3** (orthodox bar = Lusztig's Ψ, orthodox form = Lusztig's form, case (3)), **Thm 7.4** (Lusztig's bases are canonical for the orthodox pre-canonical structure), Prop. 7.5, Thm 7.8 (overfields); Def. 8.1, Thm 8.7, Lemma 8.9, **Cor. 8.10** (finite simply-laced, char 0, any `Q`: orthodox basis of `V^ℤ_λ` canonical) | read, TeX; numbering from the theorem counters with the `\excise{}` blocks removed (§8 contains one excised proposition) |
| **[after R30, E1] how complete is WebCB Thm 7.4** | Thm 7.4 (case (3)) is used only in Thm 30.7(2) (dependency map §5.3). Its written proof is a sketch at two points: almost orthogonality ("extends easily to (3)", easy: §5.2) and **condition (II) against the stringy standard basis** ("easily carries over to the more general cases (1-3)", lexicographic-order claim unproved) — the substantive one. Published (Compositio 151 (2015)), widely used, no known problem. **Bypassed by Prop. 30.7′ (§5.1).** | read, TeX |
| Bao–Wang, *Canonical bases in tensor products revisited*, arXiv:1403.0039 (Amer. J. Math. 138 (2016)) | Thm 2.7, **Thm 2.9** (existence, uniqueness, unitriangularity of tensor-product canonical bases, Lusztig's conventions), associativity paragraph of §2.3, **Thm 2.12(1)** (symmetric type, labels dominant: classes of indecomposable projectives of Webster's category = canonical basis of Thm 2.9) — **[after R30, E1]** 2.12(1) is a second published *statement*; its proof is one sentence combining WebCB Props 7.6, 7.7, Thm 8.8 (their version's numbers) with BW Thm 2.9, so it is **not an independent proof** (it avoids the stringy sketch (II) but leans on WebCB's (II′) paragraph after Thm 8.7, itself a sketch) | read, TeX |
| **[after R30]** Varagnolo–Vasserot, *Canonical bases and KLR-algebras*, arXiv:0901.3992 (e-print, TeX dated 2010-01; J. reine angew. Math. 659 (2011)) | §0 (field `k` of characteristic 0; `q[M] = [M[1]]`), §4.1–4.4 (KL's isomorphism `γ_𝒜 : _𝒜f → K(R)`, `θ_{i_1}⋯θ_{i_n} ↦ [R1_i]`), **Thm 4.5** (`γ_𝒜` maps `{q^d b : b ∈ B(∞)}` onto the indecomposable projectives; symmetric Cartan datum, geometric choice of `Q`) — used only in Lemma 30.7″ | read: statement and proof §4.7; the geometric input (§§1–3, Thm 3.6, Lemma 4.8) **not checked** |
| **[after R30]** KIHRT v3 §5 (standard modules; all labels dominant) | Def. of `S^κ_i`, of `𝕊` (after Prop. 5.3); **Prop. 5.6** (`η[S^κ_i] = s^κ_i`); **Prop. 5.7** (`𝕊` exact); **Thm 5.8** + proof (simples `h(L_1,…,L_k) = cosoc 𝕊(⊠L_j)`, `e_α h(L) ≅ ⊠L_j`); **Lemma 5.19, Prop. 5.21** + proof (filtration of `P^κ_i` by the `S^{κ_φ}_{i_φ}`, dimension identity); **Prop. 5.26** + proof (`𝕊` fully faithful; no higher Ext between standards of one root function); ~~`e_β𝕊(M) = 0` unless `β ≤` the root function of `M` — also in the proof of Thm 5.8~~ **[after R30b, R1]** the support statement `e_β𝕊(M) = 0` unless `β ≤` the root function of `M` is only *asserted* in KIHRT (inside the proofs of Thm 5.8, Prop. 5.17, Prop. 5.26), not proved there — it is proved here as **Lemma 30.7‴** (R30b §4.2's argument, from Prop. 4.16); **[after R30b, R2]** **Cor. 5.24** (+ Lemma 5.29, used in its proof): every standard has a finite projective resolution, so modules with a standard filtration have classes in `K_0` and `η` is additive along standard filtrations; Def. 5.4 / Prop. 5.3 (`𝕊`, the factor algebra) — used only in Prop. 30.7′ and Lemma 30.7‴ | read, TeX; numbers by own counter = KIHRT's `merged.aux` |
| Fang–He, *Canonical bases of tensor products and positivity properties*, arXiv:2510.12154 **v2** | §1 ("Preliminary"; Thm 1.4 = Bao–Wang 2.7): restatements of Lusztig 14.4.6, 14.4.11, the definition of `V(λ)`, the formula for `Θ`, 24.1.2, Bao–Wang 2.7; Lemma 3.1 (canonical basis of `M_ζ ⊗ Λ_λ`); §6.1 eq. (associativity) (Lusztig 27.3.6) | read, TeX |
| Lusztig, *Introduction to quantum groups* | 3.1.4, 3.5, 4.1.2, 14.4.6, 14.4.11, 24.1.2, 27.3.1–27.3.6 | **not read** (book not accessible); used only as restated in Fang–He / Bao–Wang / WebCB |
| 21 Remark 1.2, 24 §1.1 (project) | `A ≅ T̃` at non-zero parameters | refereed project results |
| 24 Prop. 24.19 (proof), 25 Thm 25.6, Cor. 25.7, 27 Thm 27.1(I)(b) (project) | for the corollaries of §7 only | refereed project results |

## 3. The categorical step: the algebra map `φ_M` and the functor `r_M`

Fix a dominant weight `λ_0` with `λ_0^i := ⟨α_i^∨, λ_0⟩ ≥ 1` for all `i` (e.g. `ρ`), `m_0 := min_i λ_0^i`, and `M ∈ ℕ`. Put
`T̃^{(M)} := T̃^{(Mλ_0, λ)}_ν`, `T^{(M)} := T^{(Mλ_0,λ)}_ν = T̃^{(M)}/K_M`, and `e_M := Σ e(s)` over the states of `T̃^{(M)}` in which
the red strand `Mλ_0` is leftmost. States of `T̃^λ_ν` ↔ states of `T̃^{(M)}` with `Mλ_0` leftmost, `s ↦ s′ := (Mλ_0 | s)`.

**Proposition 30.2 [proved].** (a) Adding a vertical red strand labelled `Mλ_0` at the far left is an isomorphism of graded
algebras `ι_M : T̃^λ_ν → e_M T̃^{(M)} e_M`. (b) `φ_M := π ∘ ι_M : T̃^λ_ν → T^{(M)}` (`π` the quotient map) is surjective, with
kernel `ι_M^{−1}(e_M K_M e_M)`. (c) `(ker φ_M)_d = 0` for every `d < 2(M m_0 − n(n−1))`. In particular `φ_M` is injective in
degree 0 as soon as `M m_0 > n(n−1)`, and in every fixed finite range of degrees for `M` large — uniformly over the finitely
many states of the weight space.

*Proof.* (a) The relations of `T̃^λ` are local and do not involve the new strand, so `ι_M` is a well-defined homogeneous
algebra map into `e_M T̃^{(M)} e_M`. By the basis theorem (KIHRT Prop. 4.16) applied to `T̃^{(M)}`, `e_M T̃^{(M)} e_M` has the basis
of the elements `ψ_{w,κ′}e(i,κ)y^a` whose bottom and top states lie in `e_M`. In such a basis diagram no black strand crosses
the strand `Mλ_0`: a black strand starting and ending to the right of it crosses it an even number of times, and no
red–black pair crosses twice. Hence we may *choose* these basis diagrams to be the `ι_M`-images of the chosen basis
diagrams of `T̃^λ` (the choice in Prop. 4.16 is free, subject only to the two reducedness conditions, which `ι_M` preserves).
Then `ι_M` maps a basis bijectively onto a basis.
(b) In `T^{(M)}`, `π(e(t)) = 0` for every state `t` with a black strand left of `Mλ_0` (violating), so `π(e_M) = 1` and
`π(e_M T̃^{(M)} e_M) = T^{(M)}`. The kernel of `π` restricted to `e_M T̃^{(M)} e_M` is `e_M T̃^{(M)}e_M ∩ K_M = e_M K_M e_M` (`e_M` is
idempotent).
(c) By §1.1, `e_M K_M e_M` is spanned by products `e(s) x e(t) y e(s′)` with `s, s′` in `e_M`, `t` violating, `x, y` homogeneous.
Write `x` in the basis: every basis element of `e(s)T̃^{(M)}e(t)` has the degree of `x` (the basis is homogeneous). In such a
basis diagram at least one black strand — say of colour `i`, starting left of `Mλ_0` in `t` (bottom) and ending right of it in
`s` (top) — crosses the strand `Mλ_0` exactly once, contributing `Mλ_0^i ≥ M m_0`; the other red–black crossings and the dots
contribute `≥ 0` (labels dominant); the black–black crossings form a reduced word of some `w ∈ S_n`, at most `n(n−1)/2`
crossings of degree `≥ −2`. So `deg x ≥ M m_0 − n(n−1)`; likewise `deg y`. Hence every element of `e_M K_M e_M` of degree
`d` vanishes if `d < 2(Mm_0 − n(n−1))`. ∎

*Remark.* This is the statement of KIHRT's proof of Prop. 4.39 ("`r_N` is full, and … faithful in degree `d` for
`N ≥ N(d, μ)`"), which KIHRT asserts without proof; the bound is explicit here. `r_M := T^{(M)} ⊗_{T̃} −` on modules is
extension of scalars along `φ_M`.

**Proposition 30.3 [proved].** Let `A → A′` be a surjective homomorphism `φ` of graded `κ`-algebras, each with a finite set of
orthogonal idempotents `e(s)` (resp. `φ(e(s))`) summing to 1, graded pieces of `e(s)Ae(t)` finite-dimensional and zero in degrees
below a constant; suppose `φ` is injective in degree 0. Let `r := A′ ⊗_A −`. Then:
(i) `r` induces a bijection between isomorphism classes of indecomposable finitely generated graded projective modules,
compatible with shifts; hence `r^* : K_0(A) → K_0(A′)` is an isomorphism of `ℤ[q^{±1}]`-modules (it maps the basis of
indecomposables-up-to-shift onto such a basis).
(ii) `dim Hom_A(P,Q)_d = dim Hom_{A′}(rP, rQ)_d` for f.g. graded projectives `P, Q` and every `d` such that `φ` is injective in
the degrees `d + c` (`c` running over the finitely many shift differences of the summands).
(iii) If `γ, γ′` are degree-preserving anti-automorphisms fixing the `e(s)` with `φγ = γ′φ`, and `P^⊛ := Hom_A(P, A)` made a
left module through `γ` (WebCB Lemma 1.3), then `r(P^⊛) ≅ (rP)^⊛`.
For `A = T̃^λ_ν`, `A′ = T^{(M)}`, `φ = φ_M` all hypotheses hold when `M m_0 > n(n−1)` (Prop. 30.2), with `γ = γ′ = ⋆`
(`φ_M` commutes with the reflection, which fixes the vertical red strand `Mλ_0`).

*Proof.* Standard facts (graded Krull–Schmidt; degree-0 endomorphism rings finite-dimensional): every indecomposable f.g.
graded projective is `≅ Ag⟨a⟩` with `g` a primitive idempotent of `A_0` (lying in some `e(s)A_0e(s)`); `End(Ag)_0 ≅ (gAg)_0^{op}` is
local; `Ag⟨a⟩ ≅ Ag′⟨b⟩` iff there are `x ∈ gAg′`, `y ∈ g′Ag` of opposite degrees `±(a−b)` with `xy = g`, `yx = g′`.
(i) `φ_0 : A_0 → A′_0` is surjective and injective, an isomorphism of finite-dimensional algebras, so it is a bijection on
primitive idempotents; `r(Ag) = A′φ(g)`. If `x, y` exhibit `Ag⟨a⟩ ≅ Ag′⟨b⟩`, then `φ(x), φ(y)` exhibit `r` of it. [after R30, E3] (`K_0` is free over `ℤ[q^{±1}]` on
the indecomposables up to shift because `P ≇ P⟨k⟩` for `k ≠ 0`: if `x ∈ (gAg)_k`, `y ∈ (gAg)_{−k}` with `xy = g = yx`, then
`x^my^m = g` for all `m`, impossible since one of `x^m, y^m` has degree `→ −∞` while `gAg` is bounded below.) Conversely, given
`x′, y′` for `A′φ(g)⟨a⟩ ≅ A′φ(g′)⟨b⟩`, choose homogeneous preimages and replace them by `gxg′`, `g′yg` (still preimages); then
`xy − g ∈ (gAg)_0 ∩ ker φ = 0`, and likewise `yx = g′`. So `r` is injective on isomorphism classes; surjective because every
primitive idempotent of `A′_0` is `φ` of one of `A_0`.
(ii) `Hom(Ag⟨a⟩, Ag′⟨b⟩)_d` is a graded piece of `gAg′`, mapped onto the corresponding piece of `φ(g)A′φ(g′)`, injectively in the
stated degrees.
(iii) For `P = Ag`: `P^⊛ = (gA)^γ ≅ Aγ(g)`, and `r(Aγ(g)) = A′φ(γ(g)) = A′γ′(φ(g)) = (rP)^⊛`; additivity and shifts. ∎

## 4. The quantum step: the map `q_M`

`V_M := V(Mλ_0) ⊗ V(λ_1) ⊗ ⋯ ⊗ V(λ_ℓ)`, weight space `(V_M)_{Mλ_0 + μ}`; `q_M : 𝕍_μ → (V_M)_{Mλ_0+μ}`, `y ⊗ w ↦ y^-v_{Mλ_0} ⊗ w`.
`S_M := (B(Mλ_0) ⊗ B(λ_1) ⊗ ⋯) ∩ (V_M)_{Mλ_0+μ}`, `ℒ_M := ℤ[v^{−1}]S_M`. For a state `s` of `T̃^λ_ν`, `p_{s′}` := KIHRT's / WebCB's
vector of the state `s′ = (Mλ_0|s)` of `T^{(M)}` (§1.5; divided powers on runs; `p^{full}_{s′} = Π[a]! p_{s′}`).

**Lemma 30.4 [proved, given Lusztig 14.4.11 as restated in Fang–He].** If `M λ_0^i ≥ ν_i` for all `i`, then `q_M` is a
`ℚ(v)`-linear bijection, maps `S` bijectively onto `S_M` (hence `ℒ` onto `ℒ_M` and `𝕍^ℤ_μ` onto `V^ℤ_M := 𝒜S_M`), and
`q_M(m_s) = p_{s′}`, `q_M(m^{full}_s) = p^{full}_{s′}` for every state `s`.
*Proof.* `q_M` commutes with `F_i^{(a)}` acting through `Δ` (the first tensor factor receives `F_i^{(a)}` or `1`, and
`F_i^{(a)}(y^-v) = (θ_i^{(a)}y)^-v`; `K̃` acts only on the later factors) and with tensoring `v_{λ_j}` on the right, and
`q_M(1) = v_{Mλ_0}`; this gives `q_M(m_s) = p_{s′}`. For `y ⊗ w ∈ 𝕍_μ`, `|y| = β ≤ ν`. The kernel of `f_β → V(Mλ_0)_{Mλ_0−β}`,
`y ↦ y^-v`, is `(Σ_i fθ_i^{Mλ_0^i+1})_β = 0`, since `fθ_i^{c}` lives in degrees `≥ cα_i` and `Mλ_0^i + 1 > β_i`; the map is onto
(`V = U^-v`). So it is a linear isomorphism, and it maps `B(∞)_β` into `B(Mλ_0)` (14.4.11: the non-zero `b^-v` form `B(Mλ_0)`),
injectively and — by dimension — onto `B(Mλ_0)_{Mλ_0−β}`. Tensoring with the identity on the other factors gives the claims. ∎

*Sanity check (S1), §9:* the dimension equality is exactly at the threshold `M = max_i ν_i` (`λ_0 = ρ`) in all seven
computed cases, and fails below it.

**Lemma 30.5 [proved, given WebCB Prop. 7.3, KIHRT Lemma 4.37/Thm 4.38, and (c) Bao–Wang §2.3 / Lusztig 27.3.6].**
(a) For `M` as in Lemma 30.4, `Ψ := q_M^{−1} ∘ Ψ_M ∘ q_M` (`Ψ_M` = Lusztig's bar involution of the tensor product of based
modules `V_M`, 27.3.1) is antilinear and fixes every `m_s`; the `m_s` span `𝕍_μ`. Hence `Ψ` is the unique antilinear map
fixing all `m_s`, it does not depend on `M`, and `Ψ² = 1`.
(b) (triangularity) For `e ∈ S`, `Ψ(e) − e` is a `ℚ(v)`-combination of elements `e′ ∈ S` with `key(e′) > key(e)`, where for
`e = y ⊗ w_1 ⊗ ⋯ ⊗ w_ℓ`, `key(e) := (wt w_ℓ, wt w_{ℓ−1}, …, wt w_1)` ordered lexicographically by the dominance order.
(c) `Ψ = Θ ∘ (‾ ⊗ Ψ_{V(λ_1)⊗⋯⊗V(λ_ℓ)})` (the form used by R27's code).
*Proof.* (a) WebCB Prop. 7.3, proof of case (3) (read): Lusztig's `Ψ_M` satisfies `Ψ_M(u·x) = ū·Ψ_M(x)` and commutes with
`x ↦ x ⊗ v_{λ}` for a highest weight vector; so it fixes every vector `p_{s′}` (built from `v_{Mλ_0}` by `F_i^{(a)}`, which are
bar-invariant, and by tensoring highest weight vectors), and these span `V_M` (WebCB: "the vectors `v_I` … span the space
`V_λ`"; equivalently KIHRT Lemma 4.37 + Thm 4.38). By Lemma 30.4, `q_M(m_s) = p_{s′}`, so `Ψ(m_s) = m_s`, and the `m_s` span `𝕍_μ`. An
antilinear map is determined by its values on a spanning set; `Ψ²` is linear and fixes a spanning set.
(b) It suffices to prove the analogous statement for `Ψ_M` on `S_M` and transport by `q_M` (which preserves keys). With the
left bracketing `Ψ_M = Θ_{(0…ℓ−1),ℓ} ∘ (Ψ_{0…ℓ−1} ⊗ ‾)` (factor 0 = `V(Mλ_0)`) (Lusztig 27.3.1, restated Bao–Wang §2.1; `Θ = Θ_0 + Σ_{ν>0}Θ_ν`, `Θ_0 = 1⊗1`,
`Θ_ν ∈ U^-_ν ⊗ U^+_ν`, Lusztig 4.1.2 restated Bao–Wang Remark 2.1 and Fang–He §1.8) and bar fixing each `B(λ_j)` (Fang–He
§1.6): `Θ_ν` with `ν > 0` raises the weight of the last factor by `ν`; induction on the number of factors. (For the first
factor `V(Mλ_0)` nothing is needed: it is never acted on by `U^+`.)
(c) The formula `Θ(y ⊗ x) = Σ (−v)^{tr ν} Σ_b b^-y ⊗ b^{*+}x` uses only left multiplication by `U^-` on the first factor, so
`q_M ∘ Θ∘(‾⊗Ψ_{V⊗⋯}) = Ψ^{right}_M ∘ q_M` term by term (with `\overline{y^-v} = ȳ^-v`), where `Ψ^{right}_M` is Lusztig's involution of
`V(Mλ_0) ⊗ (V(λ_1) ⊗ ⋯)`. By associativity of tensor products of based modules (Lusztig 27.3.6; restated Bao–Wang §2.3, Fang–He
§6.1 eq. (associativity), read) the two bracketings have the same canonical basis, hence the same bar involution (both are
antilinear and fix that basis). ∎

*Computed confirmation of (c):* R27's code (`R27_cb.py`) builds `Ψ` from the `Θ`-formula and checked `Ψ(m_s) = m_s` (all
states of sl_4 ω_2; 400 states of D_4 ω_1, sl_5 ω_2); 27 §10.2 found R27's basis = 27's basis (built from (a)) element by
element in three cases.

**Proposition 30.6 [proved, given Lemmas 30.4–30.5 and Lusztig 27.3.2 / Bao–Wang Thm 2.9 for `V_M`].**
(a) **Uniqueness.** If `x ∈ v^{−1}ℒ` and `Ψ(x) = x`, then `x = 0`. Hence for each `e ∈ S` there is at most one `b_e ∈ B_μ` with
`b_e − e ∈ v^{−1}ℒ`.
(b) **Existence, and `q_M(B_μ) = B^{Lus}_M`.** Let `B^{Lus}_M` be Lusztig's canonical basis of `(V_M)_{Mλ_0+μ}` (27.3.2 iterated;
Bao–Wang Thm 2.9 (1)–(3), read): the unique `Ψ_M`-invariant elements `b′_{e′} ∈ e′ + v^{−1}ℒ_M`, `e′ ∈ S_M`. Then
`B_μ = q_M^{−1}(B^{Lus}_M) = {b_e : e ∈ S}`, a `ℚ(v)`-basis of `𝕍_μ` and an `𝒜`-basis of `𝕍^ℤ_μ`, unitriangular to `S` with
off-diagonal coefficients in `v^{−1}ℤ[v^{−1}]`.
(c) `B_μ` does not depend on `M` or on the bracketing used to define `Ψ`.
(d) The object computed in 27 §10.1 — the `Ψ`-fixed solutions of `P − \bar P = Σ_{lower} A\bar P` with `A = M(t)M(1/t)^{−1}` (the
antilinear map fixing the `m_s` of a basis of states) and off-diagonal entries in `v^{−1}ℤ[v^{−1}]` relative to `B(∞)⊗` 0/1
bases — satisfies Definition 30.0; by (a) it **is** `B_0`, provided the code is correct (its checks: `Ψ(b) = b` at points,
Gram in `δ + qℤ[[q]]`, equality with R27's independently coded basis in three cases).
*Proof.* (a) Write `x = Σ_e c_e e`, `c_e ∈ v^{−1}ℤ[v^{−1}]`. If `x ≠ 0`, take `e` with `c_e ≠ 0` and `key(e)` minimal among those. By
Lemma 30.5(b) the coefficient of `e` in `Ψ(x) = Σ \bar c_{e′}Ψ(e′)` is `\bar c_e` (contributions to `e` come only from `e` itself and
from `e′` of strictly smaller key, whose coefficients vanish). So `\bar c_e = c_e ∈ v^{−1}ℤ[v^{−1}] ∩ vℤ[v] = 0`, a contradiction.
(b) `q_M` intertwines `Ψ` and `Ψ_M` (Lemma 30.5(a)) and maps `S, ℒ` onto `S_M, ℒ_M` (Lemma 30.4); so `q_M^{−1}(b′_{q_M(e)})` is
`Ψ`-invariant and `≡ e mod v^{−1}ℒ`. By (a) it is the unique such element. The basis and lattice statements transport from
Bao–Wang Thm 2.9(2)–(3).
(c) (a) characterises `B_μ` by `Ψ` and `ℒ` only, and `Ψ` is intrinsic (Lemma 30.5(a),(c)). (d) is (a). ∎

*Remark 30.6′ (KIHRT's display before Prop. 4.39).* KIHRT writes the `U^-` factor of `K_0(T̃)` with a *right* action
`(u⊗w)·F_i = uF_i ⊗ K_i^{−1}w + u ⊗ F_iw` and in the same paragraph `p_∅^{i} = F_{i_n}⋯F_{i_1}` and `q_N(u ⊗ w) = uv_{Nλ_0} ⊗ w`;
taken literally these are not mutually consistent (right multiplication gives `F_{i_1}⋯F_{i_n}`, and `u ↦ uv` does not
intertwine right multiplication with the action on `V(Nλ_0)`). The two models differ by the word-reversing anti-automorphism
`σ` of `f`, which preserves `B(∞)` (Lusztig 14.4.3, restated Fang–He §4.3). **Nothing here uses KIHRT's display:** `κ` is
*defined* through `r_M` and the cyclotomic `η` (§6), and comes out in the left-multiplication model (Lemma 30.4).

## 5. The cyclotomic input

**Theorem 30.7 [lit, read: WebCB Cor. 8.10 with Thm 7.4, Prop. 1.10, Prop. 7.3, Prop. 5.16/Thm 5.17, Thm 5.3, Def. 8.1;
KIHRT Thm 4.38; ~~independently~~ [after R30: restated, not independently proved, by] Bao–Wang Thm 2.12(1). [after R30]
(1), (3) do not use WebCB Thm 7.4; (2) is also Prop. 30.7′ below, without Thm 7.4].** Let `g` be simply-laced of finite type, `λ′ = (λ′_1, …, λ′_k)` dominant,
`κ` of characteristic 0, `T := T^{λ′}_{ν}` (any admissible `Q`), `η : K_0(T) → V^ℤ_{λ′}` KIHRT's isomorphism (`[Te(s)] ↦ p^{full}_s`,
with divided powers `[Tg_s⟨N_s⟩] ↦ p_s`; read through `⋆` for left modules, and `ℤ[q^{±1}]`-linear with `q ↦ v^{−1}` by §1.2). Then:
(1) every indecomposable graded projective `Q` has a unique shift `Q⟨k⟩` with `Q⟨k⟩^⊛ ≅ Q⟨k⟩` (`⊛` = flip duality);
(2) `{η[Q] : Q indecomposable, Q^⊛ ≅ Q}` is Lusztig's canonical basis of `(V_{λ′})_{Σλ′_j−ν}` (27.3, Bao–Wang Thm 2.9);
(3) for such `Q, Q′`: `Hom(Q, Q′)_d = 0` for `d < 0`, `= δ_{QQ′}κ` for `d = 0`.
*How the sources give it.* (1) is WebCB Prop. 5.16 / Thm 5.17 for `hl^{λ′} ≅ T^{λ′}`-pmod (Thm 5.3; `ψ̃^{λ′}` is the flip, §4 of
WebCB, = the Hom-duality of Lemma 1.3). (2): the orthodox basis (Def. 7.1) is canonical for the orthodox pre-canonical
structure (Cor. 8.10: finite simply-laced, char 0, any `Q` — via Thm 7.8 (field extension) and Lemma 8.9 (choice of `Q`));
Lusztig's basis is canonical for the same structure (Thm 7.4, case (3); the structure's bar involution and form are
Lusztig's by Prop. 7.3); a pre-canonical structure has at most one canonical basis (Prop. 1.10); so they coincide.
Bao–Wang Thm 2.12(1) states the same conclusion ("under Webster's identification `K^0_q(𝒳^λ) ≅ 𝕋^λ` the can⊕nical basis
coincides with the canonical basis of Thm 2.9", symmetric type). **[after R30, E1]** The proof of Thm 7.4 for case (3) is a
sketch, the substantive gap being condition (II) against the stringy standard basis (§5.2); Bao–Wang 2.12(1) is a second
statement, not an independent proof. **(2) is proved without Thm 7.4 in Prop. 30.7′ (§5.1)**, which is the route this file
now uses; the WebCB route is kept as the published one. **[after R30, E7]** The orthodox basis lives in `K_0` and is read
in `V^ℤ_{λ′}` through **KIHRT Thm 4.38** (graded `η`); WebCB's own Thm 5.13 is the *ungraded* (`q = 1`) statement (explicit
remark there), and WebCB's graded identification (Prop. 6.7 there) is KIHRT's. (3): "canonical" in Def. 8.1 means `⟨o_Q, o_{Q′}⟩ ∈
δ + q_W^{−1}ℤ_{≥0}[[q_W^{−1}]]` for the Euler form `⟨[X],[Y]⟩ = Σ_i q_W^{−i} dim Hom(X, Y(i))`; a degree-0 map `X → Y(i)` raises degrees
by `i`; so maps of degree `i ≤ 0` vanish except the scalars for `i = 0, Q = Q′` (this is WebCB Lemma 1.13's reformulation,
"mixed"). Field: Cor. 8.10 holds over any field of characteristic 0.

*Conventions checked (step (5) of 27 §11.2).* (i) WebCB's/KIHRT's class of a state is the left-to-right reading with
Lusztig's coproduct (KIHRT §4.7 definition of `p^κ_i`; WebCB before Thm 5.13: "`v^κ_I = E_{i_n}v^κ_{I^−}`", `F_i = E_{−i}`, red
strand: `⊗ v_ℓ` on the right) — the rule of §1.3. (ii) Order of tensor factors = order of red strands, all labels dominant,
which is the case covered (WebCB Notation: for dominant labels the usual coproduct, `ε_k = −1`; Bao–Wang note that only the
order lowest-weight-then-highest-weight is allowed, and all-highest is that order with `r = 0`). (iii) `q` vs `v` and the shift
direction: §1.2. (iv) Which bar involution: Lusztig's `Ψ` (WebCB Prop. 7.3), = ours under `q_M` (Lemma 30.5). (v) Lattice
direction: `v^{−1}ℤ[v^{−1}]` in WebCB/Bao–Wang (with `q_W = v`), in 27 §10.1 and in Definition 30.0. (vi) Dominance/position of the
large strand: WebCB needs all labels dominant, in any order; `(Mλ_0, λ_1, …, λ_ℓ)` qualifies, and the weight space
`Mλ_0 + μ` is one weight space among all, no restriction.

### 5.1 [after R30] Theorem 30.7(2) without WebCB Thm 7.4: Lemma 30.7″ and Proposition 30.7′

*Status: the fixer's argument (Part B of the R30 repair), checked line by line by me, ~~**not refereed**~~. It is a variant
of the bypass R30 §4 suggested; §5.2 says why the variant. Every input is a published statement read in the TeX source
(numbers from my own theorem counter; for KIHRT also = its `merged.aux`); the only inputs whose proofs I did not check are
those marked so in §2 (the geometry inside VV and inside WebCB Thm 8.7).* **[after R30b]** *Refereed in R30b: Lemma 30.7″ is
a proof; Prop. 30.7′ is a proof after minor repairs R1–R4 (no gap, no circularity), applied in this revision: Lemma 30.7‴
(R1) is new; Steps 0, 1, 2, 4 changed (R1–R3); the statement's remark on bilinear forms corrected (R4).*

Setting of Thm 30.7: `g` simply-laced of finite type, `λ′ = (λ′_1, …, λ′_k)` dominant, `κ` of characteristic 0, any
admissible `Q`, `T := T^{λ′}_ν` (finite-dimensional; left modules via `⋆`, §1.1), `η : K_0(T) ≅ V^ℤ_{λ′}` (KIHRT Thm 4.38),
`ℤ[q^{±1}]`-linear with `q ↦ v^{−1}`, so `η[X⟨h⟩] = v^{−h}η[X]` (`X⟨h⟩` has its generator in degree `h`, §1.2). `B(λ)` = Lusztig's
canonical basis of `V(λ)` (§1.3), `S′ := (B(λ′_1) ⊗ ⋯ ⊗ B(λ′_k))` ∩ weight space (pure tensors), `ℒ′ := ℤ[v^{−1}]S′`, `B^Lus` =
Lusztig's canonical basis of the weight space (Bao–Wang Thm 2.9). "Self-dual" = `⊛`-self-dual; `Hom(X, Y)_d` = maps raising
degree by `d`.

**Lemma 30.7″ (one red strand) [proved, given VV Thm 4.5, Lusztig 14.4.11 and 14.4.3 (restated in Fang–He v2, read),
WebCB Thm 7.8 and Lemma 8.9; [after R30b] refereed in R30b: proof].** For a dominant `λ` and any `ν`: `{η[Q] : Q a self-dual indecomposable graded projective
T^{(λ)}_ν-module} = B(λ) ∩ V(λ)_{λ−ν}`.
*Proof.* (i) *Reduction of field and `Q`.* By WebCB Thm 7.8 (the set of classes of self-dual indecomposables — the
orthodox basis — of `hl^{(λ)} = T^{(λ)}`-pmod does not change under field extension) we may pass from `κ` to `κ̄`, and by
WebCB Lemma 8.9 (simply-laced finite type, field containing all roots of unity: all choices of `Q` give algebras isomorphic
by a rescaling of crossings fixing every `e(s)`) to the geometric choice `Q_geo` of WebCB eq. (Q) = VV §3.3. The rescaling
isomorphism fixes every `e(s)`, hence commutes with `η` (both send `[Te(s)]` to `p^{full}_s`) and with the involution of
`K_0` induced by `⊛` (on either side it is the antilinear map fixing every `[Te(s)]`); as an indecomposable is self-dual iff
its class is fixed by that involution, self-dual indecomposables go to self-dual indecomposables. (ii) *KLR side.* Let
`R = R_ν` be the KLR algebra (`T̃^∅_ν`, no red strand) over `κ̄` with `Q_geo`. VV Thm 4.5 (field of characteristic 0, any): KL's
`𝒜`-linear `γ_𝒜 : _𝒜f → K(R)`, `θ_{i_1}⋯θ_{i_n} ↦ [R1_{(i_1,…,i_n)}]`, maps `{v^d b : b ∈ B(∞), d ∈ ℤ}` onto the set of classes of
indecomposable projectives. Put ~~`ι := β∘σ∘γ_𝒜^{−1}`, with `σ` the anti-automorphism of `f` fixing every `θ_i` and `β` = the bar
involution of `f` or the identity, whichever makes `ι` linear for `q ↦ v^{−1}` (VV's `q` acts by `[M[1]]`, `M[1]_i = M_{i+1}`).~~
**[after R30b, R6]** `ι := σ∘γ_𝒜^{−1}`, with `σ` the (`ℚ(v)`-linear) anti-automorphism of `f` fixing every `θ_i`. *Conventions,
checked in VV's TeX:* VV's `q` acts on `K(R)` by `q[M] = [M[1]]` with `M[r]_i = M_{i+r}` (VV §0, (0.2)), i.e. `M[1] = M⟨−1⟩` in
the project's notation (§1.2); VV's grading of `R` is KL's — dots of degree 2, `σ_i(l)` of degree `a_i(l) = −i_l·i_{l+1}`
(`−2` for equal colours) (VV (2.15), §3.2) — the same as KIHRT's and the project's; `γ_𝒜` is `𝒜`-linear (VV (4.4)), VV's `f`,
`B` being Lusztig's with VV's `q` in the role of Lusztig's `v` (VV §4.4, §4.6). Hence
`γ_𝒜^{−1}[P⟨1⟩] = γ_𝒜^{−1}(q^{−1}_{VV}[P]) = v^{−1}γ_𝒜^{−1}[P]`, i.e. `ι` is linear for `q ↦ v^{−1}` with no bar involution.
(Were VV's `q` Lusztig's `v^{−1}` instead, nothing below would change: the bar involution fixes every element of `B(∞)`.)
`σ` is there because VV's (4.3)–(4.4) send a product `θ_ĩθ_ĩ′` to the induced module `R_{ĩĩ′}` (concatenation of the
sequences, `i_1` first), while the left-multiplication model reads a state `i` as `θ_{i_n}⋯θ_{i_1}` (R30b §3(ii)); as
`σ(B(∞)) = B(∞)`, the image `{v^d b}` of the indecomposables below would be the same without it.
Then `ι[R1_i] = θ_{i_n}⋯θ_{i_1}` (the left-multiplication model, §1.3), and `ι` maps the indecomposables onto `{v^d b}`, because
`σ(B(∞)) = B(∞)` (Lusztig 14.4.3, restated in Fang–He v2 §4: "By [Lusztig, Thm 14.4.3], `σ(B) = B`") and `σ` is `ℚ(v)`-linear.
(iii) *Duality.* The involution of `K(R)` induced by `⊛` is antilinear and fixes every `[R1_i]` (`⋆(1_i) = 1_i`); the bar
involution of `f` is antilinear and fixes every monomial `θ_{i_n}⋯θ_{i_1}`; these monomials span `f` over `ℚ(v)`, so `ι`
intertwines the two. If `ι[P] = v^db` then `ι[P^⊛] = v^{−d}b = ι[P⟨2d⟩]` (`ι[X⟨h⟩] = v^{−h}ι[X]`), so `P^⊛ ≅ P⟨2d⟩`
(indecomposables are determined by their classes), and `P` is self-dual iff `d = 0` (`P ≇ P⟨j⟩` for `j ≠ 0`, E3). Hence **`ι` maps the self-dual indecomposable
`R`-projectives bijectively onto `B(∞)_ν`.** (iv) *Cyclotomic quotient.* `φ := π∘ι_λ : R → T^{(λ)}` (add a vertical red strand
`λ` at the far left, then quotient by the violating ideal) is a surjective homomorphism commuting with the flips: this is
Prop. 30.2(a),(b) with `Mλ_0` replaced by `λ` and no other red strand (the proof uses only the basis theorem and the
dominance of the label). Hence: for an indecomposable `P = Rg` (`g` primitive in `R_0`), `T^{(λ)} ⊗_R P = T^{(λ)}φ(g)` is zero
or indecomposable (`End_0` is a quotient of the local ring `(gRg)_0`); it is self-dual if `P` is (proof of Prop. 30.3(iii),
which does not use injectivity); every indecomposable `T^{(λ)}`-projective is of this form up to shift (idempotents lift
along the surjection `R_0 → T^{(λ)}_0` of finite-dimensional algebras, and a primitive idempotent of `T^{(λ)}_0` is the image
of a primitive one), and a self-dual one is the image of a self-dual `P` unshifted (`(T⊗P⟨k⟩)^⊛ ≅ T⊗P⟨−k⟩`). On classes,
`η∘φ_* = (y ↦ y^-v_λ)∘ι`: both are linear for `q ↦ v^{−1}` and send `[R1_i]` to `F_{i_n}⋯F_{i_1}v_λ = p^{full}_{(λ|i)}`. So the
classes of the self-dual indecomposables of `T^{(λ)}` are the non-zero `b^-v_λ`, `b ∈ B(∞)_ν`, i.e. `B(λ)_{λ−ν}` (Lusztig
14.4.11 as restated in Fang–He, §1.3). ∎

**Lemma 30.7‴ (support of standard modules) [after R30b, R1; proved, given KIHRT Prop. 4.16 and KIHRT's definition of
`S^κ_i` (§5.1 there); the proof is R30b §4.2's, checked line by line by the R30b fixer and written out here].** KIHRT
asserts this statement inside the proofs of its Thm 5.8, Prop. 5.17 and Prop. 5.26 without proving it; Prop. 30.7′ (Steps
1, 2) needs it exactly when `β` is incomparable to the root function of the standard.
*Conventions (KIHRT v3, read).* Right modules; `ab` = `a` on top of `b`, so `P̃^κ_i := e(i,κ)T̃` is spanned by the diagrams
with top `(i,κ)`, and `e(i,κ)T̃e(t)` by those with top `(i,κ)` and bottom `t`; the algebra `T̃ = T̃^{λ′}_ν` has red strands
`1, …, k` (labels dominant, as in Thm 30.7; the dominance is not used in the proof). A black strand of a slice lies in **block** `p` (`0 ≤ p ≤ k`) if exactly `p` red strands are to its
left. Root functions are ordered by dominance of partial sums: `α_s ≤ α_{s′}` iff for every red strand `j` the black weight
left of `j` in `s` is `≤` that in `s′` ("higher = black strands further left"); this is a partial order on root functions.
`U^κ_i ⊆ P̃^κ_i` is the submodule generated by the images of all maps `P̃_{s′} → P̃^κ_i` (left multiplication by elements of
`e(i,κ)T̃e(s′)`) with `α_{s′} > α_{(i,κ)}` **strictly**, and `S^κ_i := P̃^κ_i/U^κ_i`. (KIHRT's definition writes `≥`; the strict
reading is forced — with `≥` the identity map would give `U^κ_i = P̃^κ_i` — and is the one of KIHRT's equivalent description
by right crossings, of its definition of `S_α`, and of R30b §4.1.)
**(a)** If `α_t ≰ α_{(i,κ)}`, then `e(i,κ)T̃e(t) ⊆ U^κ_i`; hence `S^κ_ie(t) = 0`. The same holds for `S^κ_i` as a module over the
cyclotomic quotient `T` (KIHRT's definition, `κ(1) = 0`), and, transported by `⋆` (which fixes every `e(t)`), for the left
standard modules of §5.1: `e(t)·S = 0`.
**(b)** If a module `X` has a finite filtration whose subquotients are quotients of shifts of standards `S^{κ′}_{i′}` with
root functions in a set `𝒜`, then `e_βX ≠ 0` only if `β ≤ α′` for some `α′ ∈ 𝒜`. In particular, for a module `M` over the
factor algebra `A_α` of KIHRT Prop. 5.3 (Step 0 of Prop. 30.7′ below), `e_β𝕊(M) ≠ 0 ⇒ β ≤ α`, and the same for every quotient
of `𝕊(M)`: `M` is a quotient of a free module `F`, `𝕊 = − ⊗ S` is right exact, and `𝕊(A_α) = S_α = ⊕_{α_{(i′,κ′)} = α}S^{κ′}_{i′}`
(the images of maps from higher projectives into a direct sum are the direct sum of the images in the summands).
*Proof.* (a) By KIHRT Prop. 4.16, `e(i,κ)T̃e(t)` has the basis `{ψ_w y^a}`: `w` runs over the label-preserving bijections from
the black strands of `t` to those of `(i,κ)`, `y^a` over the dot monomials (at the bottom), and `ψ_w` is a **chosen** Stendhal
diagram from `t` (bottom) to `(i,κ)` (top) inducing `w`, whose black–black crossings form a reduced word of `w` and in which no
red–black pair crosses twice. Prop. 4.16 holds for **every** such choice, made independently for each `w` (KIHRT: "this
choice is very far from unique"). Since `U^κ_i` is a right submodule, it suffices to choose, for each `w`, a `ψ_w ∈ U^κ_i`.
Fix `w`. Each black strand `b` has a top block `p_top(b)` (in `(i,κ)`) and a bottom block `p_bot(b)` (in `t`).
*Some strand moves to a block on its left going down.* If `p_bot(b) ≥ p_top(b)` for every `b`, then for every red strand `j`
the black strands left of `j` at the bottom are among those left of `j` at the top; weights being sums of simple roots,
the black weight left of `j` is `≤` at the bottom, i.e. `α_t ≤ α_{(i,κ)}`, contrary to the hypothesis.
*Choice of a strand.* Let `p` be the top block of a strand with `p_bot < p_top` (so `p ≥ 1`), and let `b` be the **leftmost**
black strand of top block `p` with `p_bot(b) < p`. Let `c_1, …, c_r` (`r ≥ 0`, left to right) be the black strands of top
block `p` left of `b` at the top, i.e. between red strand `p` and `b`. By the choice of `b`, `p_bot(c_m) ≥ p > p_bot(b)`: at
the bottom every `c_m` is right of red strand `p`, and `b` is left of it. So each of the pairs `(b, c_m)` and `(b, red strand
p)` is in opposite order at the top and at the bottom.
*Choice of `ψ_w`.* Let `s″` be the slice obtained from `(i,κ)` by moving `b` to the left past `c_r, …, c_1` and red strand
`p` (`b` becomes the rightmost black strand of block `p−1`; all other strands keep their order). Let `D_1` be the diagram
from `s″` (bottom) to `(i,κ)` (top) in which, going up, `b` crosses red strand `p` and then `c_1, …, c_r`, and nothing else
crosses. Let `D_2` be any diagram from `t` to `s″`, inducing the matching of strands given by `w`, in which two strands cross
at most once and cross iff their order at `t` and at `s″` differs (e.g. all strands, red ones included, drawn as straight
segments and perturbed into general position; two red strands never cross, their order being the same at `t` and `s″`).
The pairs whose order differs between `s″` and `(i,κ)` are exactly `(b, c_m)` and `(b, red p)`; by the previous paragraph
their order at `s″` is their order at `t`, so they do not cross in `D_2`; every other pair has the same order at `s″` as at
`(i,κ)`. Hence in `ψ_w := D_1D_2` (`D_1` on top) every pair of strands crosses at most once, and a pair crosses iff its order
at `t` and at `(i,κ)` differs. So the black–black crossings are `ℓ(w)` transpositions (one per inverted black pair) with
product `w` — a reduced word — and no red–black pair crosses twice: `ψ_w` is an admissible choice in Prop. 4.16.
*`ψ_w ∈ U^κ_i`.* The black weight left of red strand `p` is larger in `s″` than in `(i,κ)` by `α_{i_b} ≠ 0`, and left of every
other red strand it is the same; so `α_{s″} > α_{(i,κ)}` strictly. `ψ_wy^a = D_1·(D_2y^a)` is the image of `D_2y^a ∈ P̃_{s″}`
under left multiplication by `D_1 ∈ e(i,κ)T̃e(s″)`, a map `P̃_{s″} → P̃^κ_i`; so `ψ_wy^a ∈ U^κ_i`. Hence `e(i,κ)T̃e(t) ⊆ U^κ_i`,
and `S^κ_ie(t) = e(i,κ)T̃e(t)/U^κ_ie(t) = 0`. The cyclotomic statement is the image under `T̃ → T`, the left-module statement
the image under `⋆`.
(b) `X ↦ Xe(t)` is exact, so `Xe(t) ≠ 0` only if `Ye(t) ≠ 0` for some subquotient `Y`, and then `S^{κ′}_{i′}e(t) ≠ 0` for the
standard of which `Y` is a quotient of a shift; by (a), `α_t ≤ α_{(i′,κ′)} ∈ 𝒜`. Take `e_β = Σ_{α_t = β}e(t)`. ∎

**Proposition 30.7′ [proved, given (I1)–(I6) and Lemma 30.7‴; fixer's argument, ~~not refereed~~ [after R30b] refereed in
R30b: proof after minor repairs R1–R4, applied].**
Inputs: **(I1)** mixedness, WebCB Thm 8.7 + Cor. 8.10 (+ Def. 8.1, Lemma 1.13): for self-dual indecomposables `X, Y` of `T`,
and likewise of each `T^{(λ′_j)}`, `Hom(X, Y)_d = 0` for `d < 0` and `= δ_{XY}κ` for `d = 0` — the proof of Thm 8.7 uses WebCB
Prop. 8.6 (= WebwKLR 4.9) and Lemmas 1.15, 1.18, **not Thm 7.4**. **(I2)** WebCB Prop. 5.16: every indecomposable has exactly
one self-dual shift. **(I3)** KIHRT §5 as listed in §2 (all labels dominant) [after R30b: including Cor. 5.24 (+ Lemma
5.29) and Def. 5.4 / Prop. 5.3; the support statement KIHRT only asserts is Lemma 30.7‴]. **(I4)** Lemma 30.7″. **(I5)** Bao–Wang Thm 2.9(1):
for `e ∈ S′` there is a unique Ψ-invariant element of `ℒ′` in `e + v^{−1}ℒ′`, namely `b_e ∈ B^Lus`. **(I6)** `η` intertwines the
involution induced by `⊛` with Lusztig's `Ψ` (antilinear maps agreeing on the spanning set `η[Te(s)] = p^{full}_s`, which
`Ψ` fixes — the argument of Lemma 30.5(a), WebCB Prop. 7.3(3) bar part).
**Statement.** For every self-dual indecomposable graded projective `T`-module `P` there is `e ∈ S′` with
`η[P] ∈ e + v^{−1}ℤ_{≥0}[v^{−1}]·S′`; hence `η[P] = b_e ∈ B^Lus`, and `P ↦ η[P]` is a bijection from the self-dual indecomposables
(up to isomorphism) onto `B^Lus`. This is Thm 30.7(2); ~~no bilinear form,~~ no Thm 7.4, no Thm 1.9 / Prop. 1.10 is used.
**[after R30b, R4]** *Bilinear forms:* none is used beyond the one inside the proof of KIHRT Prop. 5.26 (full faithfulness
of `𝕊`, used in Steps 1, 2, 2′). That proof computes `dim_q End(S_α) = ⟨[S_α],[S_α]⟩` through KIHRT's Euler-form
identification (Lemma 4.36, `⟨v,w⟩ = ⟨Θ^{(ℓ)}v,w⟩_{Sha}`) and its multiplicativity on pure tensors of matching weights
("upper-triangularity of `Θ^{(2)}`" there), which uses only `Θ ∈ 1⊗1 + (weight-changing terms)` — true for `Θ` and `Θ̄`
alike. So the `Θ`-versus-`Θ̄` question that §5.2 raises against R30's route does not affect Prop. 30.7′.
*Proof.* **Step 0 (factor algebras).** For a root function `α` (KIHRT §5.1; finitely many occur, partially ordered by the
dominance order of partial sums) let `A_α := T^{(λ′_1)}_{μ_1} ⊗ ⋯ ⊗ T^{(λ′_k)}_{μ_k}` (`μ_j = λ′_j − α(j)`; `α(0) = 0` in the
cyclotomic algebra). For self-dual indecomposables `Q_j` of the factors, `⊠_jQ_j` is indecomposable with
`End(⊠Q_j)_0 = ⊗_j End(Q_j)_0 = κ` (by (I1) for the factors no negative-degree endomorphisms can combine), and every indecomposable
projective `A_α`-module is some `(⊠Q_j)⟨m⟩` (a summand of some `⊠_jT^{(λ′_j)}e(I_j)⟨m⟩`, which is a sum of such by (I2) and
Krull–Schmidt). Classes: `M ↦ η[𝕊(M)]` and `M ↦ ⊗_jη_j[M_j]` are additive and `ℤ[q^{±1}]`-linear on projectives and agree on
the spanning set `⊠_jT^{(λ′_j)}e(I_j)` (KIHRT Prop. 5.6: `𝕊` of it is `S^κ_i`, of class `s^κ_i`; KIHRT Lemma 4.37 for each
factor), hence **`η[𝕊(⊠Q_j)] = ⊗_jη_j[Q_j] ∈ S′`** for self-dual `Q_j`, by (I4). **[after R30b, R2]** Here `η[𝕊(M)]` (`M`
projective) is defined because `𝕊(M)` is a summand of a finite sum of shifted standards `S^κ_i` and every standard has a
finite projective resolution (**KIHRT Cor. 5.24**, whose proof glues resolutions by Lemma 5.29); classes of modules with
finite projective resolutions lie in the split `K_0` (alternating sums of the terms) and are additive along short exact
sequences of such modules (horseshoe lemma). The same justifies the sums of classes along standard filtrations in Steps 1
and 4. (KIHRT states the consequence after Cor. 5.24: "any module with a standard filtration has a well-defined class in
`K_0`".)
**Step 1 (trace filtration).** Fix a linear order `α_1, …, α_r` of the root functions with `α_a > α_b ⇒ a < b`, put
`Λ_j := {α_1, …, α_j}` (an upper set) and, for a f.g. projective `X`, `F_j(X) := Te_{Λ_j}X` (sum of the images of all maps
from `Te(s)⟨m⟩` with `α_s ∈ Λ_j`). `F_•` is functorial and additive. *Claim:* `F_j(X)/F_{j−1}(X) ≅ 𝕊(M_j)` for a f.g.
projective `A_{α_j}`-module `M_j`. For a state projective `X = P^κ_i` (KIHRT notation, transported by `⋆`) ~~order `Φ` (KIHRT
Prop. 5.21) linearly, refining its preorder, with all `φ` with `α_φ ∈ Λ_j` first; by Prop. 5.21 and its proof (the map
`x_φ·` kills `U^{κ_φ}` modulo the earlier terms; dimension identity of Lemma 5.19) the chain of partial sums of the `x_φT`
has successive quotients `S^{κ_φ}_{i_φ}⟨deg x_φ⟩`~~:
*Step 1(a) [after R30b, R3]: the chain with standard subquotients.* KIHRT (subsection "Standard stratification", before Lemma
5.19) indexes by `Φ` the permutations `φ` of the top terminals of `(i,κ)` that move no black strand into a block on its
right (going down), are minimal coset representatives for the permutations within the blocks at the bottom, and have
non-violating bottom `(i_φ, κ_φ)`; `Φ` is preordered by the bottoms; `x_φ` is a diagram of a chosen reduced word of `φ`;
`P_{>φ} := Σ_{φ′>φ}x_{φ′}T`, `P_{≥φ} := P_{>φ} + x_φT`. **KIHRT Prop. 5.21:** `P_{≥φ}/P_{>φ} ≅ S^{κ_φ}_{i_φ}⟨deg x_φ⟩` — the shift (KIHRT's `(−deg x_φ)`,
omitted in its statement, visible in Lemma 5.19's `q^{−deg x_φ}`) because `x_φ·` raises degrees by `deg x_φ`; it has no sign
(black crossings have degree −2), and no sign is used below. This is not yet a chain. Order `Φ` linearly as
`φ_1, …, φ_m` so that `α_{φ_a} = α_c`, `α_{φ_b} = α_d`, `c < d` imply `a < b` (ties broken arbitrarily). This refines the
preorder (`φ′ > φ` ⇒ `α_{φ′} > α_φ` ⇒ `φ′` comes first), and `{φ : α_φ ∈ Λ_j}` is an initial segment for every `j`. Put
`C_a := Σ_{b≤a}x_{φ_b}T`; `C_0 = 0`, and `C_m = X` (`id ∈ Φ`, `x_id = e(i,κ)`; if `(i,κ)` is violating, `X = 0` in `T`). Since every `φ′ > φ_a` comes before `φ_a`,
`P_{>φ_a} ⊆ C_{a−1}` and `C_a = C_{a−1} + P_{≥φ_a}`; so `C_a/C_{a−1} ≅ P_{≥φ_a}/(P_{≥φ_a} ∩ C_{a−1})` is a quotient of
`P_{≥φ_a}/P_{>φ_a} ≅ S^{κ_{φ_a}}_{i_{φ_a}}⟨deg x_{φ_a}⟩`. Hence, coefficientwise,
`dim_q X = Σ_a dim_q(C_a/C_{a−1}) ≤ Σ_φ q^{deg x_φ}dim_q S^{κ_φ}_{i_φ}`. The right side is `dim_q X`: KIHRT Lemma 5.19
(`v^κ_i = Σ_φ q_W^{−deg x_φ}s^{κ_φ}_{i_φ}`), Prop. 5.6 (`η[S^{κ_φ}_{i_φ}] = s^{κ_φ}_{i_φ}`, the class defined by Cor. 5.24, Step 0)
and injectivity of `η` give `[X] = Σ_φ[S^{κ_φ}_{i_φ}⟨deg x_φ⟩]` in `K_0(T)`, and for a module `Y` with a finite projective
resolution `dim_q Y = Σ_s dim_q Ye(s) = Σ_s dim_q Hom(e(s)T, Y)` depends only on `[Y]` (`Hom(e(s)T, −)` is exact). Equal totals
with non-negative coefficients force equality termwise: **every chain quotient `C_a/C_{a−1}` is `≅ S^{κ_{φ_a}}_{i_{φ_a}}⟨deg x_{φ_a}⟩`**
(the surjection from `P_{≥φ_a}/P_{>φ_a}` is an isomorphism). This is the dimension count of KIHRT's proof of Prop. 5.21,
applied to a chain. (KIHRT's proof of Prop. 5.21 states its key inclusion `x_φ·U^{κ_φ}_{i_φ} ⊆ P_{>φ}` in one sentence without
further argument; it is used here, as in R30b, as part of the cited Prop. 5.21 — see §10.)
*Step 1(b): the trace filtration.*
So `G_j := Σ_{α_φ ∈ Λ_j}x_φT` (a partial sum `C_a`, by the choice of the order) `⊆ F_j(X)` (`x_φT` is the image of `x_φ·` from the
state projective of `(i_φ,κ_φ)`, `α_φ ∈ Λ_j`), and `X/G_j` is filtered by the
`S^{κ_φ}⟨deg x_φ⟩` with `α_φ ∉ Λ_j`, which are killed by `e_β` for `β ∈ Λ_j` (~~KIHRT: `e_βS^{κ_φ} ≠ 0 ⇒ β ≤ α_φ`; `Λ_j` is an upper set~~
**[after R30b, R1] Lemma 30.7‴(a),(b)**: `β ∈ Λ_j`, `α_φ ∉ Λ_j` and `Λ_j` an upper set give `β ≰ α_φ` — including `β`
incomparable to `α_φ`); so `Xe_β ⊆ G_j` for `β ∈ Λ_j`, i.e. `F_j(X) ⊆ G_j` (in KIHRT's right-module form `F_j(X) = Xe_{Λ_j}T`);
hence `F_j(X) = G_j` and `F_j/F_{j−1}` is filtered by the `S^{κ_φ}⟨·⟩` with `α_φ = α_j`, between which there are no
extensions (KIHRT Prop. 5.26), so it is `⊕S^{κ_φ}⟨·⟩ = 𝕊(free A_{α_j}-module)`. For a summand `X′` of `X`, `F_j(X′)/F_{j−1}(X′)`
is a summand of `𝕊(M)`, hence `𝕊(M′)` for a summand `M′` of `M` (`𝕊` additive and fully faithful, Prop. 5.26: idempotents of
`End 𝕊(M) = End M` split on both sides). Every f.g. projective is a sum of such summands. Moreover, for `X = P^κ_i` with
`α_{i,κ} = α_j`, `X/F_{j−1}(X) = S^κ_i` (the only `φ` with `α_φ = α_{i,κ}` is the identity; [after R30b] every other `φ` moves
a black strand into a block on its left, so `α_φ > α_j` and `α_φ ∈ Λ_{j−1}`).
**Step 2 (the top quotient is an unshifted standard).** Let `P` be self-dual indecomposable, `L` its head (the image of the
degree-0 generator). `L^⊛ ≅ L`: `Hom(P, L^⊛) ≅ Hom(P^⊛, L)^* = Hom(P, L)^*` (WebCB eq. (star)) is non-zero and concentrated in
degree 0. By KIHRT Thm 5.8, `L = h(L_1,…,L_k)` for simple factor modules `L_j`, with root function `α = α_{j_0}`, and `e_βL ≠ 0`
only for `β ≤ α` (`L` is a quotient of `𝕊(⊠L_j)`, a quotient of a standard of root function `α`; [after R30b, R1] Lemma
30.7‴(b)). So `F_{j_0}(P) = P` (`P` is
generated by `e_αP ⊄ rad P`) and `K := F_{j_0−1}(P) ≠ P` (else `L` would be generated by `e_{Λ_{j_0−1}}L = 0`, every `β` before `α`
in the order being either `> α` or incomparable, so `β ≰ α` [after R30b: Lemma 30.7‴(b) again]). Thus `P ↠ Δ := P/K ≅ 𝕊(M)` (Step 1), `M ≠ 0`; `Δ` has simple head `L`, so is
indecomposable, so `M = (⊠Q_j)⟨m⟩` with `Q_j` self-dual (Step 0, full faithfulness). `𝕊` is exact (Prop. 5.7), so `h(hd Q_j)⟨m⟩`
is a simple quotient of `Δ`, i.e. `L ≅ h(hd Q_j)⟨m⟩`, and `e_αh(hd Q_j) ≅ ⊠_j hd(Q_j)` as graded spaces (proof of Thm 5.8). Each
`hd(Q_j)` is self-dual (as for `L`), so `dim_q ⊠hd(Q_j)` is palindromic; `dim_q e_αL` is palindromic (`L ≅ L^⊛`, `⋆(e_α) = e_α`);
and `dim_q e_αL = q^m dim_q(⊠hd Q_j)`. A non-zero palindromic Laurent polynomial times `q^m` is palindromic only for `m = 0`.
**So `Δ ≅ 𝕊(⊠Q_j)` unshifted, and `K` has a finite filtration with subquotients `𝕊(⊠Q′_j)⟨k′⟩`, `Q′_j` self-dual** (Steps 0–1).
**Step 2′ (every such standard is a top).** Each `𝕊(⊠Q′_j)` with self-dual `Q′_j` is an indecomposable summand of a standard
`S^{κ′}_{i′} = P^{κ′}_{i′}/F_{j−1}(P^{κ′}_{i′}) = ⊕_{X} X/F_{j−1}(X)` (sum over the indecomposable summands `X` of `P^{κ′}_{i′}`;
Step 1, last sentence); a non-zero `X/F_{j−1}(X)` is `Δ(X)` for an `X` whose head has root function `α_j` (the argument of
Step 2). By Krull–Schmidt `𝕊(⊠Q′_j) ≅ Δ(P_{c′})⟨m′⟩` for a self-dual `P_{c′}`, and by Step 2 `Δ(P_{c′}) ≅ 𝕊(⊠Q″_j)` with self-dual
`Q″_j`; full faithfulness gives `⊠Q′_j ≅ (⊠Q″_j)⟨m′⟩`, both self-dual, so `m′ = 0`. **So every `𝕊(⊠Q′_j)` is a quotient of a
self-dual `P_{c′}` by a map of degree 0.**
**Step 3 (positive shifts).** Let `G := ⊕_cP_c` over the self-dual indecomposables, `B := End_T(G)^{op}` and `Φ := Hom_T(G, −)`
(graded Morita equivalence, exact, compatible with shifts). By (I1), `Φ(P_c) = ⊕_d Hom(P_d, P_c)` vanishes in negative degrees
and its degree-0 part is `κ·id`. `Φ(K) ⊊ Φ(P)` cannot contain `id_P`, so `Φ(K)` lives in degrees `≥ 1`. By Step 2′,
`Φ(𝕊(⊠Q′_j))` is a non-zero quotient of some `Φ(P_{c′})`, hence non-zero in degree 0; so a subquotient `𝕊(⊠Q′_j)⟨k′⟩` of `K`
has `Φ(·)` non-zero in degree `k′`, and **`k′ ≥ 1`**.
**Step 4 (the class).** By Steps 0, 2, 3 (and additivity of `η` along the finite filtration of `P` by `Δ` and the
`𝕊(⊠Q′_j)⟨k′⟩`, all of which have finite projective resolutions: KIHRT Cor. 5.24 (+ Lemma 5.29), Step 0 [after R30b, R2]):
`η[P] = η[Δ] + Σ η[𝕊(⊠Q′_j)⟨k′⟩] = e + Σ v^{−k′}e′` with `e, e′ ∈ S′`, `k′ ≥ 1`, i.e.
`η[P] ∈ e + v^{−1}ℤ_{≥0}[v^{−1}]S′ ⊂ ℒ′`. `η[P]` is Ψ-invariant ((I6), `P ≅ P^⊛`). By (I5), `η[P] = b_e`.
**Step 5 (bijection).** Distinct self-dual indecomposables have distinct classes (the split `K_0` is free on the
indecomposables up to shift, E3), and their number is `rank K_0 = |S′| = |B^Lus|` ((I2); KIHRT Thm 4.38). So
`P ↦ η[P]` is a bijection onto `B^Lus`. ∎

*By-products (not used).* Step 4 re-proves Bao–Wang Thm 2.12(3) / WebCB Cor. 8.8: the coefficients of Lusztig's canonical
basis on pure tensors are in `ℤ_{≥0}[v^{−1}]`; checked in three cyclotomic cases by `checks/30_posit.py` (§9′).
*What the argument replaces.* It is WebCB's sketched paragraph after Thm 8.7 ("(II′) corresponds to the fact that only
positive grading shifts of standards occur"), made into a proof: the positivity of the shifts is Steps 2–3 (mixedness plus
the self-duality of the heads), and the identification of the factor classes is Lemma 30.7″ (VV 4.5).

### 5.2 [after R30] The sketch in WebCB Thm 7.4, Bao–Wang 2.12(1), and R30's suggested bypass

*Where WebCB's proof of Thm 7.4 (case (3)) is a sketch* (WebCB v5 TeX, read again for this revision). It has two parts.
(i) *Almost orthogonality* of Lusztig's basis for the orthodox form ("proven for cases (1-2) in [26.3.1], and the same
argument extends easily to (3)"). This is genuinely easy, given the form part of WebCB Prop. 7.3(3) (the orthodox Euler
form is `⟨x, y⟩ = (Ψx, y)` with `( , )` the product of Lusztig's forms `( , )_{0,λ_j}`): for `b_e = e + Σ c_{e′}e′`,
`c_{e′} ∈ v^{−1}ℤ[v^{−1}]` (Bao–Wang 2.9(2)), `⟨b_e, b_f⟩ = (Ψb_e, b_f) = (b_e, b_f) = (e, f) + v^{−1}ℤ[[v^{−1}]]`, and pure tensors
are almost orthonormal for the product of the factor forms because each `B(λ_j)` is (Lusztig 26.3.1 for `( , )_{0,λ}`; not
read). (ii) *Condition (II)*, unitriangularity of Lusztig's basis against Webster's **stringy** standard basis: "This is
explicit in the case for a basis vector in `U^+` by [14.3.2(c) & 14.4.2], and easily carries over to the more general cases
(1-3)", followed by an induction whose key inclusion ("the use of lexicographic ordering implies that …") is asserted
without proof. **(ii) is the substantive sketch** (R30 §4); the original §0 caveat named only (i).
*Bao–Wang Thm 2.12(1)* states exactly Thm 30.7(2) for symmetric type and dominant labels; its proof is the sentence
"combining [We12] Propositions 7.6, 7.7, Theorem 8.8 … with our Theorem 2.9" (read). All categorical content is WebCB's, and
the step BW's uniqueness theorem needs (orthodox ≡ pure tensor mod `v^{−1}`) is in WebCB only as the (II′) paragraph after
Thm 8.7, itself a sketch. So 2.12(1) is a second published statement, not an independent proof. Prop. 30.7′ proves that
step (Steps 2–4).
*R30's suggested bypass* (R30 §4: WebCB Thm 1.9 + Prop. 7.7 + VV 4.5). I checked it and did not use it as stated:
(a) Thm 1.9's argument needs Lusztig's basis to be almost orthonormal **for the Euler form**, i.e. part (i) above, hence
the form part of WebCB Prop. 7.3(3) (cited there as "[Webmerged 2.30]", a number that is not the form statement in KIHRT
v3; the form statement in v3 is Prop. 4.33 + Thm 4.38, `⟨v, w⟩ = ⟨Θ^{(ℓ)}v, w⟩_{Sha}`, and whether its `Θ^{(ℓ)}` is Lusztig's `Θ` or
`Θ̄` is not settled by the text: KIHRT calls it Lusztig's, while its τ-Hermitian computation needs `ΘΔ(u) = Δ̄(u)Θ`, which is
Lusztig's `Θ̄`) and Lusztig's almost-orthonormality of `B(λ)` (book not read); (b) the sign then needs WebCB Prop. 7.7,
whose proof ("by Corollary 6.8") is the standard filtration of Step 1. Prop. 30.7′ uses the standard filtration with its
*degrees* (Steps 2–3) and Bao–Wang's uniqueness instead of Thm 1.9, and so needs no form [after R30b, R4: no form beyond
the Euler-form identification inside the proof of KIHRT Prop. 5.26, which is insensitive to `Θ` vs `Θ̄` — so the question
in (a) above does not touch Prop. 30.7′; see its statement]. If the form identification is
accepted, R30's route also works: Thm 1.9's proof uses only (I) and (III) (checked), and the sign is fixed by Prop. 7.7
together with Lemma 30.7″ (the coefficient of `b_e` at `e` is `+1`).

### 5.3 [after R30, E1] Dependency map: which statements use Thm 30.7(2) (WebCB Thm 7.4, or now Prop. 30.7′)

Checked against the proofs in §§3–7 (not copied from R30; R30's map agrees except where noted).
| statement | uses Thm 30.7(2)? | why |
|---|---|---|
| Prop. 30.2, 30.3, Lemma 30.4, 30.5, Prop. 30.6 | no | categorical and quantum steps; Prop. 30.6 uses Bao–Wang 2.9 for `V_M` only |
| Thm 30.1(a), (b) | no | (a) = Prop. 30.6; (b) uses Prop. 30.3(i), KIHRT 4.38, Lemma 30.4 |
| **Thm 30.1(c)** | **yes** | the identification of `η_M[rP]` (self-dual shift) with `B^Lus_M` |
| Thm 30.1(d) as first stated | through (c) only | indexed by `b ∈ B_μ` |
| **Thm 30.1(d′)** | no | self-dual shift via (I2) and `r`; positivity via Prop. 30.3(ii) + Thm 30.7(3) (mixedness) |
| Cor. 30.8 (a), (b), (c) | no | (a) = (d′); (b) needs only `P′_T` self-dual; (c) needs only `⊛` fixing each `P′_T` |
| Lemma 30.9 | no | quantum group only |
| Cor. 30.10 (a), (b), (d) | no | (a): the `k`-argument uses Ψ-invariance of `κ[P′_T]` (from (d′)), Lemma 30.9, 27 Thm 27.1(I)(b); (b): Cor. 30.8(a) + 25 Cor. 25.7 (CY) + 24.19's argument; (d): 25 Thm 25.6 + (d′) + Cor. 30.8(b) |
| the identity `κ[L] = Σ_T E_T(−q)κ[P′_T] = (−q)^N x` | no | (a)/(b) and 27 Thm 27.1(I)(b) |
| **Cor. 30.10 (c), (e)** | **yes** | "`[b_T](x)` is a coefficient in Lusztig's canonical basis" = the identity above + Thm 30.1(c) |
| **Cor. 30.11(a)**: bijection types ↔ `B_0` | **yes** | Thm 30.1(c); *the count* `#types = Σ_{λ,λ′}P(λ+λ′)` = rank `K_0` does **not** (Thm 30.1(b)) |
| Cor. 30.11(b) (independence of field and parameters) | as proved here, yes (via (c)); **not needed**: WebCB Thm 7.8 + Lemma 8.9 give it for the cyclotomic orthodox bases, and `r` transfers it | R30 lists (b) as independent; true with this alternative proof |
| **Cor. 30.11(c)**, Remark (iii) | **yes** | "`b_T` computable from Lusztig's definition"; whole states ⟺ `m_s ∈ B_0` |
| Remarks (i), (ii) ((F4) not needed) | no | Cor. 30.10(b) |
**With Prop. 30.7′, no statement of this file depends on WebCB Thm 7.4**; the "yes" rows then depend on Prop. 30.7′'s inputs
(VV Thm 4.5, WebCB Cor. 8.10, KIHRT §5, Bao–Wang 2.9) and on Prop. 30.7′ itself being right (~~not refereed~~ [after R30b]
refereed in R30b: proof after minor repairs, applied; R30b §5 checked every row of this map and found it correct; the
citations it flagged in the proofs of Cor. 30.8, 30.10 (R5) are repaired in §7).

## 6. Proof of Theorem 30.1

Fix `M` with `M m_0 > n(n−1)` and `Mλ_0^i ≥ ν_i` for all `i` (e.g. `λ_0 = ρ`, `M = n(n−1) + 1`; any larger `M` works as well).
Let `r := r_M` and `η_M : K_0(T^{(M)}) ≅ V^ℤ_M` (Thm 30.7 / KIHRT Thm 4.38), and put
  **`κ := q_M^{−1} ∘ η_M ∘ r^* : K_0(T̃^λ_ν) → 𝕍^ℤ_μ`.**
(b) `r^*` is an isomorphism (Prop. 30.3(i)), `η_M` is an isomorphism onto `V^ℤ_M` (in the weight space `Mλ_0 + μ`), and `q_M^{−1}`
maps `V^ℤ_M` onto `𝕍^ℤ_μ` (Lemma 30.4). `r(T̃e(s)) = T^{(M)}e(s′)` and `η_M[T^{(M)}e(s′)] = p^{full}_{s′} = q_M(m^{full}_s)`; with divided
powers `r(T̃g_s) = T^{(M)}g_{s′}` (`φ_M(g_s) = g_{s′}`) and `κ[T̃g_s⟨N_s⟩] = m_s`. So `κ[T̃e(s)] = m^{full}_s`. Uniqueness and independence
of `M`: the `[T̃g_s⟨k⟩]` span `K_0(T̃)` over `ℤ[q^{±1}]` (their `r^*`-images span `K_0(T^{(M)})`, KIHRT Lemma 4.37, and `r^*` is an
isomorphism), and a `ℤ[q^{±1}]`-linear map is determined on a spanning set. 27 §5.1′ uses the map with exactly these values
(`[Ae_s] = Π[a]!·m_s`, `[P′_s] = m_s`), so it is `κ`.
(c) [after R30: this is the only part of Thm 30.1 that uses Thm 30.7(2) — via WebCB Thm 7.4, or via Prop. 30.7′ (§5.1),
which this file now uses.] Let `P` be indecomposable. `rP` is indecomposable (Prop. 30.3(i)); by Thm 30.7(1)–(2) there is a unique `k` with
`η_M[rP⟨k⟩] = η_M[(rP)⟨k⟩] ∈ B^{Lus}_M`; by Prop. 30.6(b), `κ[P⟨k⟩] = q_M^{−1}η_M[r(P⟨k⟩)] ∈ B_μ`. Elements of `B_μ` are Ψ-invariant, and
`Ψ(q^jb) = q^{−j}b ≠ q^jb` for `j ≠ 0`, so `k` is the unique shift with Ψ-invariant class. Bijectivity: `P ↦ rP` is a bijection on
indecomposables up to shift (Prop. 30.3(i)), self-dual indecomposables of `T^{(M)}` ↦ `B^{Lus}_M` is a bijection (Thm 30.7(2); distinct
indecomposables have distinct classes in the split `K_0`), and `q_M^{−1}` : `B^{Lus}_M → B_μ` is a bijection (Prop. 30.6(b)).
(a) is Prop. 30.6.
(d) Let `P′_b, P′_{b′}` be as in (c), so `r P′_b` and `r P′_{b′}` are the self-dual indecomposables of `T^{(M′)}` with classes `q_{M′}(b),
q_{M′}(b′)`, for every admissible `M′`. Choose `M′ ≥ M` so large that `φ_{M′}` is injective in all degrees `≤ D`, where `D` bounds the
finitely many degrees in which `Hom(P′_b, P′_{b′})_{≤0}` can be non-zero (graded pieces of `g T̃ g′` vanish below `−n(n−1)`, so the
degrees `d ≤ 0` correspond to finitely many internal degrees). Prop. 30.3(ii) and Thm 30.7(3) give `Hom(P′_b, P′_{b′})_d =
Hom(rP′_b, rP′_{b′})_d`, which is `0` for `d < 0` and `δκ` for `d = 0`. Self-duality: `r((P′_b)^⊛) ≅ (rP′_b)^⊛ ≅ rP′_b` (Prop. 30.3(iii)),
and `r` is injective on isomorphism classes, so `(P′_b)^⊛ ≅ P′_b`. `End(P′_b)_0 = κ` gives absolute indecomposability. ∎
(d′) [after R30, E8; no use of (c) or of Thm 30.7(2)] Let `P` be indecomposable, `M` as above. `rP` is indecomposable and has
exactly one self-dual shift `(rP)⟨k⟩` (Thm 30.7(1) = WebCB Prop. 5.16). Then `r(P⟨k⟩^⊛) ≅ (r(P⟨k⟩))^⊛ ≅ r(P⟨k⟩)` (Prop.
30.3(iii)), and `r` is injective on isomorphism classes (Prop. 30.3(i)), so `P′ := P⟨k⟩` is self-dual; it is the only self-dual
shift, since `P⟨k⟩ ≅ P⟨k′⟩` forces `k = k′` (E3). *Ψ-invariance ⟺ self-duality:* the involution of `K_0(T̃)` induced by `⊛`
is antilinear and fixes every `[T̃e(s)]` (`⋆(e(s)) = e(s)`), and `Ψ` is antilinear and fixes every `κ[T̃e(s)] = m^{full}_s`
(Def. 30.0); the `[T̃e(s)]` span `K_0(T̃)` over `ℚ(q)`, so `κ∘⊛ = Ψ∘κ`; hence `Ψκ[X] = κ[X]` iff `[X^⊛] = [X]` iff `X^⊛ ≅ X` for
indecomposable `X`. *Positivity:* for self-dual `P′, P″`, `rP′, rP″` are the self-dual indecomposables of `T^{(M′)}` of their
orbits, for every admissible `M′`; choose `M′` as in the proof of (d); Prop. 30.3(ii) and Thm 30.7(3) (mixedness, WebCB Cor.
8.10 — no Thm 7.4) give `Hom(P′, P″)_d = Hom(rP′, rP″)_d = 0` for `d < 0` and `= δκ` for `d = 0`. ∎ (Alternatively WebCB
Prop. 8.6 + Lemma 1.18 give mixedness of `T̃^λ_μ` itself — inside the proof of WebCB Thm 8.7; R30 §4.)

## 7. Consequences

**Corollary 30.8 (positivity and self-duality in the canonical normalisation) [proved, from Thm 30.1].** In the setting of
Thm 30.1, with `P′_T` the ~~indecomposables normalised by `κ[P′_T] ∈ B_μ`~~ **[after R30b, R5]** `⊛`-self-dual indecomposables
(one in each shift orbit, Thm 30.1(d′); by Thm 30.1(c) they are the ones with `κ[P′_T] ∈ B_μ`, which is not used here)
[after R30: ~~i.e. `⊛`-self-dual, Thm 30.1(d′);~~ the
corollary uses only this normalisation, not (c), hence not Thm 30.7(2) — §5.3]:
(a) the basic algebra `B := End(⊕_T P′_T)^{op}` is non-negatively graded with `B_0 = Π_T κ`; `dim_q Hom(P′_T, P′_U) ∈ δ_{TU} + qℕ[[q]]`
(this is 26's (F1), now a theorem for every family of indecomposables in this normalisation);
(b) every simple `L_T` (head of `P′_T`, in degree 0) is `⊛`-self-dual: `L_T^⊛ ≅ L_T` — property (S) of 24 §3.1, with all `k_T = 0`;
(c) the arrows of `B` are symmetric (`B_1(T,U) ≅ B_1(U,T)` via `⊛`), so by 24 Lemma 24.3 Webster's geometric positive
normalisation (24 Thm 24.2) differs from this one by a constant on each connected component of the arrow quiver.
*Proof.* (a) is Thm 30.1~~(d)~~(d′) [after R30b, R5]. (b) For f.g. graded projective `P` and finite-dimensional `X`, `Hom(P^⊛, X) ≅ Hom(P, X^⊛)^*` (WebCB eq.
(star); for `P = Ag`: both sides are `(γ(g)X)`, resp. `(gX^⊛)^*`, in matching degrees). With `P = P′_U⟨j⟩` (so `P^⊛ = P′_U⟨−j⟩`) and
`X = L_T^⊛`: `Hom(P′_U⟨−j⟩, L_T^⊛) ≅ Hom(P′_U⟨j⟩, L_T)^* = δ_{UT}δ_{j0}κ`, so the simple module `L_T^⊛` is `L_T`. (c) `⊛` is a
contravariant equivalence fixing each `P′_T`. ∎

**Lemma 30.9 (the invariant vector is bar-invariant) [proved, given Lemma 30.5(c) and Lusztig's `Ψ_{V⊗V*}(E_iy) = E_iΨ(y)`
(24.1.2, restated Fang–He §1.8)].** For a minuscule pair, `x := 1 ⊗ x_M`, `x_M := Σ_λ (−v)^{ht(ω−λ)} v_λ ⊗ v′_{−λ}` (27 §5.1′; the
invariant vector of `V(ω)⊗V(ω*)`, normalised by 1 at `v_ω ⊗ v′_{−ω}`), satisfies `Ψ(x) = x`.
*Proof.* `Ψ_{V⊗V*}` commutes with every `E_i`, so it preserves the line of weight-0 vectors killed by all `E_i`
(one-dimensional, `V(ω*) ≅ V(ω)^*`): `Ψ_{V⊗V*}(x_M) = c·x_M`. In `Θ(\bar x_M)`, the terms `Θ_ν` with `ν > 0` lower the weight of the
first factor, so they cannot produce `v_ω ⊗ ·` (`ω` is the highest weight); the coefficient of `v_ω ⊗ v′_{−ω}` is `\bar 1 = 1`, so `c = 1`.
Then by Lemma 30.5(c), `Ψ(1 ⊗ x_M) = Θ(1 ⊗ x_M) = 1 ⊗ x_M`, since `U^+_ν` kills `x_M` for `ν > 0`. ∎
(Computed in all seven cases of 27 §10: every coefficient `(−q)^N[b_T](x)` is palindromic about `q^N`, which is `Ψ(x) = x`.)

**Corollary 30.10 (the terms of the minimal resolution of the cup) [proved, from Thm 30.1, Cor. 30.8, Lemma 30.9, 25 Thm 25.6
and Cor. 25.7 (CY), the argument of 24 Prop. 24.19, and 27 Thm 27.1(I)(b)].**
*Hypotheses:* `g` simply-laced (finite type), `ω` minuscule, `ω* = −w_0ω`, `N = dim G/P_ω`; `κ` a field of characteristic 0; `A` the
project's algebra at any point of non-zero parameters (≅ `T̃^{(ω,ω*)}_{ω+ω*}`); `L` the cup, graded as in 27 §5.1′ (a quotient of
`Ae_{s_c}` with `e_{s_c}` in degree 0; ~~26 (F3)~~ [after R29, P-30.1: KIHRT Lemma 7.3 (`L` a quotient of `Ae_{s_c}`); 26's old (F3)
"`g_c = e_{s_c}`" fails at D_6 ω_6, E_6 ω_1, sl_8 ω_4 and is not used]); `P′_T` the ~~indecomposable graded projectives normalised by `κ[P′_T] = b_T ∈ B_0`
(equivalently `⊛`-self-dual)~~ **[after R30b, R5]** `⊛`-self-dual indecomposable graded projectives (Thm 30.1(d′)),
`b_T := κ[P′_T]` (Ψ-invariant by (d′); by Thm 30.1(c), `b_T ∈ B_0`), `L_T` the head of `P′_T` in degree 0; `x` as in Lemma 30.9, `q = v^{−1}`. [after R30: (a), (b),
(d) and the identity `Σ_T E_T(−q)κ[P′_T] = (−q)^N x` use only the self-dual normalisation (Thm 30.1(d′)); "`b_T ∈ B_0`", i.e.
Thm 30.1(c), enters only (c) and (e) — §5.3.]
*Conclusions:*
(a) `L` is the head of its projective cover `P′_c` **in degree 0**, and `L^⊛ ≅ L` ~~(so 25's normalisation `k = 0` — "computed, not
proved" in 25 §2.6 — is proved)~~; **[after R30, E2]** precisely: `L`, graded so that `e_{s_c}L` sits in degree 0 (27 §5.1′, ~~the
head of `Ae_{s_c}`~~ [after R29, P-30.1: `e_{s_c}L` is one-dimensional; `L` is the head of the summand `P′_c` of `Ae_{s_c}`, which at
D_6 ω_6, E_6 ω_1, sl_8 ω_4 has a second summand — R29 §3.1; the proof below never uses the head of `Ae_{s_c}`]), is the head of the self-dual `P′_c` unshifted and is `⊛`-self-dual. This proves the first half of 25 §2.6's
"computed" normalisation (the cup-state part of `L` in degree 0 makes `L` self-dual), for every minuscule pair. It is 25's
"`k = 0`" *in Webster's geometric positive normalisation* (25 §2.6 places `L` in degree 0 of 24 Thm 24.2's normalisation)
only if, at the cup's type, Webster's offset equals the self-dual one; by Cor. 30.8(c) the two differ by a constant on each
connected component of the arrow quiver, and that constant is not determined here — it is 0 given (F4) (computed in the
seven cases of 26) or given WebCB Prop. 8.6 together with Verdier self-duality of the relevant IC sheaves ("expected, not
proved", 24 §3.1). Nothing in 26, 27 or here needs that identification: every statement is made in the self-dual
(canonical) normalisation;
(b) the minimal graded projective resolution is linear in this normalisation: `P_h ≅ ⊕_T P′_T⟨h⟩^{m_T(h)}`, `m_T(h) = dim
Ext^h(L, L_T⟨h⟩)`, with `P_0 = P′_c`, `P_{2N} = P′_c⟨2N⟩`;
(c) **`Σ_h m_T(h)(−q)^h = (−q)^N · [b_T](x)` = the coefficient of `b_T` in `Σ_{λ ∈ wt V(ω)} (−q)^{ht(λ−w_0ω)} 1 ⊗ v_λ ⊗ v′_{−λ}`** — 27's
round-1 formula, now a theorem for every minuscule pair;
(d) `m_T(h) = m_T(2N−h)` for all `T, h` (palindromic Ext polynomials, 26 Prop. 26.13 in general);
(e) per envelope: `E_T(t) = Σ_J t^{|J|}d_{J,T}(t)` with `d_{J,T}(−q) = [b_T](1⊗v_{λ_J}⊗v′_{−λ_J})`, the inverse tensor-product
Kazhdan–Lusztig polynomials of `𝕍_0` (identity; the readings of `d_{J,T}` as Ext of standards / hyperbolic stalks remain as in
27 Observation 27.1″).
So the terms of the minimal resolution — for all minuscule pairs, thresholds included — are given by a computation in the
quantum group alone: Lusztig's canonical basis of `𝕍_0` and the expansion of the invariant vector in it; no KLRW computation.
*Proof.* Let `P′_c` be the self-dual-normalised projective cover of the cup and `L_c` its head in degree 0; then `L = L_c⟨k⟩` for
some `k`.
Linearity for `L_c`: in the positive normalisation of Cor. 30.8(a), the minimal resolution of a simple in degree 0 has its
`h`-th term generated in degrees `≥ h` (minimality: the differential has components in `B_{≥1}`). 25 Cor. 25.7 gives (CY):
`dim Ext^h(L, Y) = dim Ext^{2N−h}(Y, L⟨2N⟩)` for finite-dimensional `Y`; both sides shift together, so (CY) holds for `L_c`. The
argument of 24 Prop. 24.19 — which uses only positivity of the normalisation (twice) and these dimension equalities, as R24b
§2.1 checked — then gives `j = h` whenever `Ext^h(L_c, L_T⟨j⟩) ≠ 0`: `P_h(L_c) = ⊕_T P′_T⟨h⟩^{m_T(h)}`. The end terms are 25 Cor.
25.7's. Palindromicity: by 25 Thm 25.6 (shift-equivariant in `L`; the shift `2N` is intrinsic, `Ext^{2N}(L, L⟨2N⟩) ≠ 0`),
`Hom(P_•(L_c), A)^⋆` is the minimal resolution of `L_c^⊛⟨−2N⟩`, placed in homological
degrees `2N − h`; its terms are `⊕ (P′_T)^⊛⟨−h⟩^{m_T(h)} = ⊕ P′_T⟨−h⟩^{m_T(h)}` (Thm 30.1~~(d)~~(d′) [after R30b, R5]); with `L_c^⊛ ≅ L_c` (Cor. 30.8(b)) and
uniqueness of minimal resolutions, `m_T(h) = m_T(2N−h)`. Euler characteristic in `K_0`: `[L_c] = Σ_T E_T(−q)[P′_T]`,
`E_T(t) := Σ_h m_T(h)t^h`, hence `κ[L_c] = Σ_T E_T(−q)b_T` and, by palindromicity, `Ψ(κ[L_c]) = q^{−2N}κ[L_c]`.
On the other hand 27 Thm 27.1(I)(b) (whose map is `κ`, §6(b), and whose Euler-form transfer is Prop. 30.3(ii)) gives
`κ[L] = (−q)^N x`, so by Lemma 30.9 `Ψ(κ[L]) = (−q^{−1})^N x = q^{−2N}κ[L]`. Since `κ[L] = q^kκ[L_c]` and `Ψ` is antilinear,
`Ψ(κ[L]) = q^{−k}q^{−2N}κ[L_c] = q^{−2k}q^{−2N}κ[L]`; so `k = 0`. This is (a); then (b), (d) are the statements for `L_c = L`, (c)
is `Σ_T E_T(−q)b_T = (−q)^N x` read coefficientwise, and (e) is (c) with `x = Σ_λ (−v)^{ht(ω−λ)}P_λ` (27 §5.1′). ∎
*[after R30, E6] What 27 Thm 27.1(I)(b) needs about `T̃`, and where it now comes from.* 27's Step 2 (27 §5.1′) shows
`⟨m_s, x_c⟩ = ⟨m_s, [L]⟩` for every state `s` and concludes `[L] = x_c` by non-degeneracy. It uses three facts about the
non-cyclotomic algebra, which 27 took from KIHRT Prop. 4.39 (whose key claim, "`r_N` full and faithful in degree `d`", is
stated there without proof): (α) the Euler form of `T̃` on f.g. projectives is the coefficientwise limit of the Euler forms
of the cyclotomic `T^{(M)}`: for each `d`, `dim Hom(P, Q)_d = dim Hom(r_MP, r_MQ)_d` once `φ_M` is injective in the finitely many
relevant degrees — **Prop. 30.3(ii) with Prop. 30.2(c)**; combined with KIHRT Lemma 4.36 (cyclotomic Euler form = KIHRT's form
on `V_M`) and `q_M(m_s) = p_{s′}` (Lemma 30.4), this is the limit formula 27 uses, on the classes `m_s = κ[T̃g_s⟨N_s⟩]`;
(β) the map in which 27 computes is `κ` (§6(b)); (γ) non-degeneracy of the Euler form of `T̃` on `K_0(T̃)`: by Thm 30.1(b) the
classes of the self-dual indecomposables form a `ℤ[q^{±1}]`-basis, and by **Thm 30.1(d′)** their Gram matrix lies in
`I + qℤ[[q]]`, hence is invertible over `ℤ((q))`. `[L]` lies in `K_0` because `L` has a finite projective resolution (25 Prop.
25.5). None of (α)–(γ) uses Thm 30.7(2).
*[after R29, P-30.1, optional remark (R29 §3.3); uses (c), hence Thm 30.1(c)] The cover's class.* In `(−q)^Nx = Σ_λ
(−q)^{ht(λ−w_0ω)} 1 ⊗ v_λ ⊗ v′_{−λ}` exactly one pure tensor has a coefficient with non-zero constant term, `1 ⊗ v_{w_0ω} ⊗ v′_{ω*}`
(`λ = w_0ω`). By (c), `(−q)^Nx = Σ_T E_T(−q)b_T` with `E_T(0) = m_T(0) = δ_{Tc}` (`P_0 = P′_c`), and `b_T ∈ e_T + qℤ[q]S` (`q = v^{−1}`);
comparing constant terms coefficient by coefficient gives `e_c = 1 ⊗ v_{w_0ω} ⊗ v′_{ω*}`: **the class of the cover is the
canonical basis element with Lusztig label `1 ⊗ v_{w_0ω} ⊗ v′_{ω*}`.** It equals `m_{s_c}` iff `s_c` is whole (Remark (iii)
below); at D_6 ω_6, E_6 ω_1, sl_8 ω_4 it does not (`[q^0]G_{s_cs_c} = 2`; at D_6 ω_6 `m_{s_c} = b_{32805} + b_{17033}`, 29 §4.9).

**Corollary 30.11 (the types) [proved, from Thm 30.1].** For every minuscule pair: (a) the types (indecomposable graded
projectives of the weight-0 block up to shift) are in canonical bijection with `B_0`, hence with
`S = {b ⊗ v_λ ⊗ v′_{λ′} : b ∈ B(∞)_{λ+λ′}}` via `T ↦` the leading pure tensor of `b_T` (the unique `e ∈ S` with `b_T − e ∈ v^{−1}ℒ`); in
particular `#types = Σ_{λ,λ′} P(λ+λ′)`; (b) the set of types and the classes `[P′_T]` do not depend on the field of characteristic 0
or on the non-zero parameters; (c) **"the indecomposable projectives are known": `P′_T` is the unique indecomposable summand (up
to shift) of the projectives `Ae_s` whose class is `b_T`**, and `b_T` is computable from Lusztig's definition alone.
[after R30, §5.3] The count in (a) is rank `K_0(T̃) = dim 𝕍_0` (Thm 30.1(b)) and does not use Thm 30.7(2); the bijection with
`B_0`, and (c), do. (b) as derived here goes through (c); without it: the classes of the self-dual indecomposables of each
`T^{(M)}` do not depend on the field of characteristic 0 (WebCB Thm 7.8) or on `Q` (Lemma 8.9, after passing to `κ̄`), and `r`
transfers this to `T̃` (Thm 30.1(d′) and `κ = q_M^{−1}η_Mr^*`).

*Remarks on fronts 26 and 27 (consequences, not used above).* (i) 26 Thm 26.12(a)–(c) used (F1) (computed positivity) and,
for (b), the connectivity (F4) of the arrow quiver (computed). For any complete family of indecomposables in the canonical
normalisation, (F1) is now Cor. 30.8(a) and (b) holds **without (F4)** (Cor. 30.10(b)); for 26's whole-state families
(`[P′_s] = m_s`, Ψ-invariant) the balanced normalisation is the canonical one. (ii) 27 Thm 27.1(I)(a) as written also used
(F4); Cor. 30.10 removes it. [after R30: (i), (ii) use only Cor. 30.8(a) and Cor. 30.10(b), not Thm 30.7(2); for 26's
complements: a class `m_s − Σc_Tb_T` that is Ψ-invariant is the class of a self-dual indecomposable, so 26's families are in
the self-dual normalisation throughout.] (iii) 27 §9 ("whole states = tight monomials", "complements = non-monomial elements") follows
in general: `m_s` is the class of `Ag_s⟨N_s⟩`; it is in `B_0` iff that projective is indecomposable (Thm 30.1(c): classes of indecomposables form a basis, and a
decomposition would write `m_s` as a sum of ≥ 2 terms `q^k b`), i.e. iff `Ag_s` is indecomposable (26's whole states, 26 §1.2).

## 8. The route of 27 §11.2, step by step

| step | status before | status now |
|---|---|---|
| (1) `r_N` full, faithful in bounded degree | [lit, read] — but KIHRT asserts it without proof | **proved** (Prop. 30.2), explicit bound `d < 2(Mm_0 − n(n−1))`; `r_M` is extension of scalars along a surjective algebra map |
| (2) `r_N P′_T` indecomposable, pairwise non-isomorphic, self-dual | indecomposability via positivity; duality unchecked | **proved** (Prop. 30.3): needs only injectivity in degree 0 (no positivity); duality compatibility proved (30.3(iii)) but **not needed** — the normalisation is characterised by Ψ-invariance of the class |
| (3) WebCB Thm 8.7 | [lit, R27] | **read**; the needed form is Cor. 8.10 + Thm 7.4 + Prop. 1.10 + Prop. 7.3 (Thm 8.7 alone says "canonical in Webster's sense"); ~~independently~~ restated by Bao–Wang Thm 2.12(1). Order of red strands arbitrary, labels dominant: covered. **[after R30]** Thm 7.4's proof is a sketch at condition (II) (§5.2); **Prop. 30.7′ replaces Thm 7.4 + Prop. 1.10 + the form part of Prop. 7.3** by VV Thm 4.5, KIHRT §5 and Bao–Wang 2.9 (fixer's argument, ~~not refereed~~ [after R30b] refereed in R30b: proof after minor repairs R1–R4, applied; with Lemma 30.7‴ for the support statement KIHRT only asserts) |
| (4) quantum side | not written | **proved** (Lemmas 30.4–30.5, Prop. 30.6); simpler than a stability theorem: `q_M` maps the standard basis to the standard basis and `Ψ` to `Ψ_M` exactly, once `Mλ_0^i ≥ ν_i` |
| (5) conventions | unchecked | **checked** (§1.2, §1.5, §5); KIHRT's right-action display is not used (Remark 30.6′) |
| uniformity in `N` | open | one `M` for the whole weight space (finitely many states); `M > n(n−1)/m_0` and `Mλ_0^i ≥ ν_i` |
| positivity for `T̃` | via 1611.06541 (Thm 24.2, geometric normalisation) | also in the canonical normalisation, from the cyclotomic quotients (Cor. 30.8); WebCB's proof of Thm 8.7 (Prop. 8.6 + Lemma 1.18) also contains it for `T̃^λ` itself, but only inside a proof |

## 9. Sanity check (S1) [computed]

`checks/30_qN_dims.py` (plain python, 14 s; log `checks/30_logs/qN_dims.log`): for `λ_0 = ρ`, compares
`dim (V(Mρ) ⊗ V(ω) ⊗ V(ω*))_{Mρ} = Σ_{λ,λ′} dim V(Mρ)_{Mρ−(λ+λ′)}` (Kostant's multiplicity formula) with `dim 𝕍_0 = Σ P(λ+λ′)`.

| case | `ν` | dim 𝕍_0 | M = 1 | M = 2 | M = 3 | M = 4 |
|---|---|---|---|---|---|---|
| sl_4 ω_2 | (1,2,1) | 34 | 33 | **34** | 34 | 34 |
| D_4 ω_1 | (2,2,1,1) | 124 | 115 | **124** | 124 | 124 |
| sl_5 ω_2 | (1,2,2,1) | 143 | 133 | **143** | 143 | 143 |
| sl_6 ω_2 | (1,2,2,2,1) | 561 | 497 | **561** | 561 | 561 |
| D_5 ω_1 | (2,2,2,1,1) | 449 | 395 | **449** | 449 | 449 |
| sl_6 ω_3 | (1,2,3,2,1) | 1120 | 943 | 1116 | **1120** | 1120 |
| D_5 ω_5 | (1,2,3,2,2) | 1630 | 1277 | 1622 | **1630** | 1630 |

Prediction of Lemma 30.4 (bijective for `M ≥ max ν_i`) holds; the threshold is sharp in all seven cases; the counts equal the
numbers of types found by 26/27. (This checks only the quantum injectivity threshold and the type count. The claim was written in the script's docstring
before its first run.)

## 9′. [after R30] Consistency check of Prop. 30.7′'s by-product (`checks/30_posit.py`) [computed]

Prop. 30.7′, Step 4, gives: every element of Lusztig's canonical basis of a tensor product of simple modules with dominant
labels has coefficients in `ℤ_{≥0}[v^{−1}]` on the pure tensors, coefficient 1 at its leading pure tensor (also WebCB Cor.
8.8 / Bao–Wang 2.12(3), and in type A Lusztig's positivity — so this tests conventions: coproduct, `q` vs `v`, direction of
the lattice — not the new argument). `checks/30_posit.py` (plain python3; imports R30's `R30_cyclo.py` read-only, whose `Ψ`
is computed from Lusztig's characterising properties) checks this on R30's cyclotomic models `W = T ⊗ V(ω) ⊗ V(ω*)` (all
factors minuscule). Control (N): the inverse expansion (pure tensors in the canonical basis) must show negative coefficients.
Prediction (in the docstring before the first run): (P) holds and (N) detects signs in both cases below.

| case (log `checks/30_logs/`) | dim weight space | Ψ(b)=b failures | coefficients checked | negative | off-diagonal exponent ≥ 0 | (N): negative / total |
|---|---|---|---|---|---|---|
| sl_4 ω_2, BIG = (1,2,1) (`posit_A3_w2_big121.log`) | 83 | 0 | 1524 | 0 | 0 | 360 / 713 |
| sl_4 ω_2, BIG = (2,2,2) (`posit_A3_w2_big222.log`) | 168 | 0 | 5355 | 0 | 0 | 820 / 1633 |
| sl_5 ω_2, BIG = (1,2,2,1) (`posit_A4_w2_big1221.log`, 26 s) | 862 | 0 | 80 938 | 0 | 0 | 11 800 / 23 561 |

## 10. Status

**Proved (modulo the cited literature of §2):**
* Prop. 30.2 (`φ_M` iso onto `e_MT̃e_M`, surjective onto `T^{(M)}`, injective in degrees `< 2(Mm_0 − n(n−1))`) — from KIHRT
  Prop. 4.16 and Defs 4.3–4.7 only.
* Prop. 30.3 (bijection of indecomposables, Hom comparison, duality) — general algebra.
* Lemma 30.4 (`q_M` bijective, standard basis ↔ standard basis) — given Lusztig 14.4.11 and the presentation of `V(λ)`
  (restated in Fang–He).
* Lemma 30.5, Prop. 30.6 (definition, existence, uniqueness of `B_μ`; independence of `M` and of the bracketing; 27 §10.1's
  object is `B_0`) — given WebCB Prop. 7.3, KIHRT 4.37–4.38, Lusztig 4.1.2 / 27.3.1 / 27.3.6 and Bao–Wang Thm 2.9 (restated
  or read).
* **Theorem 30.1** — given in addition Thm 30.7 (WebCB Cor. 8.10 + Thm 7.4 + Prop. 1.10 + Props 5.16, 7.3; KIHRT Thm 4.38;
  Bao–Wang Thm 2.12(1)). **Conjecture 27.1(II) is proved.** **[after R30]** Refereed in R30: a theorem modulo the cited
  literature, minor repairs (applied in this revision). (a), (b), (d′) do not use Thm 30.7(2); (c) does — via WebCB Thm 7.4
  (published; proof sketched at condition (II), §5.2) **or via Prop. 30.7′** (§5.1; inputs VV Thm 4.5, WebCB Cor. 8.10 and
  Props 5.16, 7.3 (bar part), KIHRT Thm 4.38 and §5, Bao–Wang 2.9, Lusztig 14.4.3, 14.4.11 as restated — all read; fixer's
  argument, checked line by line, ~~**not refereed**~~ [after R30b] **refereed in R30b: proof after minor repairs R1–R4,
  applied**). Dependency map: §5.3 (R30b: correct).
* **[after R30b] What Theorem 30.1(c) now rests on** (R30b §8; Prop. 30.7′ replaces WebCB Thm 7.4 + Prop. 1.10 + the form
  part of Prop. 7.3 — **Thm 30.1(c) no longer rests on WebCB Thm 7.4**):
  * KIHRT Prop. 4.16 (basis), Lemma 4.37, Thm 4.38 (graded `η`);
  * KIHRT §5: Def. 5.4, Props 5.3, 5.6, 5.7, Thm 5.8, Lemma 5.19, Prop. 5.21, Cor. 5.24 (+ Lemma 5.29), Prop. 5.26 — the
    support statement `e_βS ≠ 0 ⇒ β ≤ α_S`, which KIHRT only asserts, is now Lemma 30.7‴ (proved here);
  * WebCB Cor. 8.10 ← Thm 8.7 ← Lemmas 1.13, 1.15, 1.18 and Prop. 8.6 (= WebwKLR: Ext-algebra of semisimple perverse
    sheaves, formality/purity — **geometry**); Thm 7.8 (← Cor. 5.11, Lemma 5.10); Lemma 8.9;
  * WebCB Prop. 5.16 (unique self-dual shift); Lemma 1.3, eq. (star);
  * WebCB Prop. 7.3(3), bar part (for (I6)); Lusztig 4.1.2, 24.1.2 (shape of `Θ`), as restated;
  * VV Thm 4.5 (through Lemma 30.7″; **geometry**: VV §§1–3, Thm 3.6, Lemma 4.8);
  * Lusztig 14.4.3 (`σ(B) = B`), 14.4.11, 3.5 (presentation of `V(λ)`), as restated in Fang–He;
  * Bao–Wang Thm 2.9 (= Lusztig 27.3.2 iterated, 27.3.6);
  * Props 30.2–30.6 and the rest of Thm 30.1's proof (refereed in R30).
  Every item is a published theorem or proved in this file.
* **[after R30]** Lemma 30.7″ (one red strand: self-dual indecomposables ↦ `B(λ)`) and **Proposition 30.7′** (Thm 30.7(2)
  without WebCB Thm 7.4) — proved given the inputs just listed; ~~not refereed~~ [after R30b] refereed in R30b: Lemma 30.7″ a
  proof (hedge in (ii) removed, R6), Prop. 30.7′ a proof after minor repairs R1–R4 (applied).
* **[after R30b]** **Lemma 30.7‴** (support of standard modules: `S^κ_ie(t) = 0` unless `α_t ≤ α_{(i,κ)}`) — proved from
  KIHRT Prop. 4.16 alone (R30b §4.2's argument, checked line by line by the R30b fixer; not yet read by a second referee).
* Cor. 30.8, Lemma 30.9, Cor. 30.10, Cor. 30.11 — given in addition 25 Thm 25.6, Cor. 25.7, 24 Prop. 24.19's argument, 27
  Thm 27.1(I)(b). [after R30] Cor. 30.8, Lemma 30.9, Cor. 30.10(a),(b),(d) and the count in Cor. 30.11(a) do not use
  Thm 30.7(2); Cor. 30.10(a) is stated for the grading it proves (E2).

**Not read in the source:** Lusztig's book (3.1.4, 3.5, 4.1.2, 14.4.6, 14.4.11, 24.1.2, 27.3.1–27.3.6) — used as restated, with
Lusztig's numbering, in Fang–He §1 and Bao–Wang §2 (read). WebCB's proof of Thm 7.4 for case (3) is a sketch in the source
[after R30: at two places, the substantive one being condition (II) against the stringy standard basis, §5.2];
Bao–Wang Thm 2.12(1) is a second published statement of the conclusion used [after R30: with a one-sentence proof resting
on WebCB — not an independent proof]. [after R30] Inside the inputs of Prop. 30.7′: the geometry of VV (§§1–3, Thm 3.6,
Lemma 4.8) and of WebCB Thm 8.7 (Prop. 8.6 = WebwKLR 4.9) not checked; CPS-style standard stratification is not used as a
black box — Step 1 derives what is needed from KIHRT Prop. 5.21 and 5.26 [after R30b: and Lemma 30.7‴; Step 1(a) writes
out the chain]. **[after R30b]** Two one-line assertions inside KIHRT's §5 proofs: the support statement (now proved,
Lemma 30.7‴) and, in the proof of Prop. 5.21, the inclusion `x_φ·U^{κ_φ}_{i_φ} ⊆ P_{>φ}` (stated without argument; used
through Prop. 5.21 by Step 1(a) as cited, **not re-proved** here or in R30b).

**Computed:** §9 (S1). Earlier computations now become checks of a theorem: 27 §10 (seven cases, 26's classes = `B_0`), 27
§10.4–10.6 (Ext = coefficients of `x`), R27 (`Θ`-form of `Ψ` fixes `m_s`). **[after R30, repair 7]** Checked independently by
R30 in the cyclotomic model (sl_4 ω_2, sl_5 ω_2): `checks/R30_cyclo.py` (logs `checks/R30_logs/cyclo_*`) — 27's basis and the
types of 26's stored resolutions map under `q_M` onto Lusztig's canonical basis of the cyclotomic `V(Mλ_0)⊗V(ω)⊗V(ω*)`, Ext
polynomials = coefficients of the invariant vector type by type; four negative controls fail as they must. **[after R30]**
§9′ (`checks/30_posit.py`): the positivity by-product of Prop. 30.7′ in three cyclotomic cases, with a sign control.

**What this does not give:** which coefficients `[b_T](x)` are non-zero (i.e. which types occur in the resolution), closed
forms for them, or the thresholds' numbers without a canonical-basis computation (27 §0 "Thresholds": still as costly as
computing `B_0`); the readings of `d_{J,T}` as Ext of standard modules / hyperbolic stalks (27 Observation 27.1″).

**Failed attempts:** none. (Avoided: KIHRT's display of the right action, Remark 30.6′; a route through almost-orthonormality
of `B_0` for the Euler form of `T̃` — not needed.) [after R30] Not taken: R30's literal bypass via WebCB Thm 1.9, because it
needs the identification of the Euler form with Lusztig's form (WebCB Prop. 7.3(3), form part; KIHRT's quasi-R-matrix
convention unsettled in the text) and Lusztig's almost orthonormality of `B(λ)` (book not read) — §5.2.

**[after R30] What was not checked in the R30 fix:** the geometric inputs named above; Lusztig's book; the published
(journal) numbering of WebCB, KIHRT and VV (arXiv TeX numbers used throughout); any computation of the categorical side of
Prop. 30.7′ (standard filtrations, heads) — only its quantum by-product (§9′); no referee has read §5.1. [after R30b:
R30b has read §5.1; R30b's own test `checks/R30b_posit.py` (type D_4, a non-minuscule factor) again checks only the
quantum-side conclusion.]

**[after R30b] Not checked by anyone in the project:** the geometry inside the two cited geometric theorems — VV Thm 4.5
(§§1–3, Thm 3.6, Lemma 4.8 there) and WebCB Prop. 8.6 = WebwKLR (proof of its Thm 4.5: equivariant Borel–Moore homology,
formality, purity); Lusztig's book (used only as restated in Fang–He, Bao–Wang); the categorical side of Prop. 30.7′
numerically (no standard filtration, trace filtration or head has been computed); KIHRT Prop. 5.5's proof (skimmed only by
R30b) and the inclusion in KIHRT's proof of Prop. 5.21 named above; the journal numbering of the sources (arXiv TeX numbers
throughout).
