# R30b — Referee report on the new material of `30_canonical_basis_proof.md` (Lemma 30.7″, Prop. 30.7′, §5.3, Part C notes)

## RESUME NOTES (keep at the top; saved after every finished point)

* 2026-11-30 ~23:15 start (referee R30b). Read 30 in full (REVISION NOTES, §§0–10), R30 in full.
* ~23:20 sources fetched fresh into my scratch dir `…/scratchpad/R30b_src/` (arXiv e-prints): WebCB 1209.0051v5
  (`CB.tex`), KIHRT 1309.3796v3 (`merged-arXiv.tex`), VV 0901.3992 (`rt19subm2.tex`), Bao–Wang 1403.0039
  (`tensorprodCB.tex`), Fang–He 2510.12154v2, and WebwKLR 1209.2463 (latest e-print, 2017 source) for the circularity
  check. Own theorem counter (`…/scratchpad/R30b_tools/thmcount.py`, `\excise` removed, comments stripped).
* ~23:55 points 1–4 analysed (sections 1–6 below written). Verdicts: Lemma 30.7″ proof (cosmetic repair); Prop. 30.7′
  proof after minor repairs (no gap found); §5.3 correct (one cross-reference repair); Part C notes accurate.
* ~00:15 optional numerical test done: `checks/R30b_posit.py` (D_4, a non-minuscule factor), 3 runs, all pass, control
  detects signs; logs `checks/R30b_logs/posit_D4_big*.log` (§7). Sections 7–11 written. **Report complete; nothing of
  mine is running.**

---

## 0. Verdicts

| item | verdict |
|---|---|
| **Prop. 30.7′** (Thm 30.7(2) without WebCB Thm 7.4) | **proof after minor repairs** (R1–R4 below; none changes the argument). No gap found. Every step checked against the TeX of KIHRT §5 and WebCB §§1, 5, 7, 8. The one input the fixer attributes to KIHRT that KIHRT only *asserts* (support of standards: `e_βS ≠ 0 ⇒ β ≤ α_S`) is true, with a short proof given here (§4.2) |
| **Lemma 30.7″** (one red strand) | **proof** (modulo VV Thm 4.5 and Lusztig 14.4.3, 14.4.11 as restated in Fang–He); one cosmetic hedge (R6) can be removed: VV's conventions settle it |
| Claim "(I1) mixedness (WebCB Cor. 8.10) does not use Thm 7.4" | **true** (traced in the source, §2): Cor. 8.10 ← Thm 7.8, Lemma 8.9, Thm 8.7 ← Lemmas 1.13, 1.15, 1.18, Prop. 8.6 (= WebwKLR). Thm 7.4 enters WebCB only to identify the orthodox basis with *Lusztig's* basis (sentence after Def. 8.1; Thm 0.1's remark). No circularity: WebwKLR cites WebCB only in remarks |
| Dependency map §5.3, Thm 30.1(d′) | **correct**; (d′) does not use (c). One cross-reference repair (R5: Cor. 30.8 and Cor. 30.10's proofs cite (d) where (d′) is meant) |
| Part C notes in 26, 27 | **accurate** — they claim only what 30 (with (d′), Cor. 30.8, 30.10(b),(d)) gives without Thm 7.4. "sl_7 ω_3 terms no longer need (S)": **yes**; "(F4) no longer needed for 26.12(b)": **yes**. One wording nit (N1) |
| Thm 30.1(c) now rests on | §8: KIHRT §§4–5, WebCB Cor. 8.10 / Prop. 5.16 / Prop. 7.3 (bar part), WebwKLR (geometry), VV Thm 4.5 (geometry), Lusztig 14.4.3, 14.4.11, 27.3.2 (= Bao–Wang 2.9). **No longer on WebCB Thm 7.4** |

---

## 1. Sources and theorem numbers

All read in the arXiv TeX (fetched fresh, generic arXiv URLs only). Numbers recomputed with my own counter
(theorem-like environments sharing the section counter; WebCB with `\excise{…}` removed; KIHRT also against its
`merged.aux` shipped in WebCB's tarball).

| source | numbers used by the fixer | recomputed |
|---|---|---|
| WebCB v5 (`CB.tex`) | Def. 1.11, Lemmas 1.3, 1.13, 1.15, 1.18; Prop. 5.16; Prop. 7.3; Thm 7.4; Thm 7.8; Thm 8.5; Prop. 8.6; Thm 8.7; Lemma 8.9; Cor. 8.10; eq. (star) | all **correct** (1.11 mixed, 1.13 mixed-canonical, 1.15 full-essential, 1.18 J-mixed, 5.16 self-dual shift, 7.3 orthodox bar/form, 7.4 thm:lusztig, 7.8 overfield, 8.5 dom, 8.6 wKLR, 8.7 tensor, 8.9 any-Q, 8.10 Udot) |
| KIHRT v3 (`merged-arXiv.tex`) | Def. of `𝕊` (Def. 5.4), Props 5.3, 5.6, 5.7, Thm 5.8, Lemma 5.19, Prop. 5.21, Prop. 5.26, Lemma 4.37, Thm 4.38 | all **correct** (also = `merged.aux`) |
| VV (amstex, explicit numbers) | §0, §4.1–4.4, Thm 4.5, proof §4.7 | **correct** (Thm 4.5 = "`γ_𝒜` takes `B_ℤ` to the ℤ-basis of `K(R)` of indecomposable projectives") |
| Bao–Wang | Thm 2.9(1) | **correct** (2.7 = two factors, 2.9 = iterated, 2.12 = categorical statement) |
| Fang–He v2 | §1.4 (`V(λ)`), §1.6 (14.4.11), §4.3 (`σ(B) = B`, "By [Lusztig, Thm 14.4.3]") | **correct** |
| WebwKLR (cited inside WebCB Prop. 8.6 as "[WebwKLR 4.9]") | — | in the latest arXiv source of 1209.2463 the statement is **Thm 3.5** (`T̃^λ` = reduced quotient of a weighted KLR algebra) + **Thm 4.5** (Ext-algebra, intertwines Verdier duality) + **Cor. 4.7** (graded Morita equivalent to a non-negatively graded algebra); its 4.9 is an unrelated lemma (sourcing nit R7) |

---

## 2. Does WebCB Cor. 8.10 (mixedness) use Thm 7.4? — No (traced in the source)

* **What (I1) needs.** For self-dual indecomposables `X, Y` of `T = T^{λ′}`: `Hom(X,Y)_d = 0` for `d < 0`, `= δκ` for `d = 0`.
  This is WebCB's "mixed" (Def. 1.11) with weight 0 on self-dual objects, equivalently "the orthodox basis is canonical"
  in the sense of Def. 8.1 = almost orthonormality for the Euler form (Lemma 1.13; both directions are one line since
  `⟨[X],[Y]⟩ = Σ_i q_W^{−i} dim Hom(X, Y(i))` has non-negative coefficients). Degree conventions match: WebCB's
  `Hom(M, N(i))` = maps raising degree by `i` (`N(i)_n = N_{n+i}`, Lemma 1.3) = 30's `Hom(M,N)_i`.
* **Proof chain in WebCB v5.** Cor. 8.10 (for `V_λ`): Thm 7.8 (pass to `κ̄`; its proof uses Cor. 5.11, Lemma 5.10 —
  §5) + Lemma 8.9 (rescaling to `Q` of eq. (Q)) + **Thm 8.7**. Thm 8.7's proof: Lemma 1.15 (full, essentially surjective,
  shift- and duality-compatible functor from a mixed category), Lemma 1.18 (sums of shifts of simple perverse sheaves form
  a mixed category), Prop. 8.6 (`T̃^λ_μ` ≅ Ext-algebra of such an object, duality ↔ Verdier duality), Lemma 1.13. **No
  reference to §7 at all.** Thm 7.4 enters WebCB only in the sentence after Def. 8.1 ("By Theorem 7.4, this is also the
  same as requiring the orthodox bases to match Lusztig's basis") and in the remark after Thm 0.1 — i.e. exactly at the
  identification with Lusztig's basis, which Prop. 30.7′ replaces.
* **Passing mixedness from `(κ̄, Q_geo)` to `(κ, Q)`.** Thm 7.8 is stated for orthodox *bases*; mixedness transfers
  because Hom dimensions are invariant under field extension and self-dual indecomposables stay indecomposable and
  self-dual (Cor. 5.11). Lemma 8.9's rescaling isomorphism fixes every `e(s)`; it need not commute with the flip, but it
  maps self-dual indecomposables to self-dual indecomposables (the induced map on `K_0` intertwines the two antilinear
  involutions, each being the unique one fixing all `[Te(s)]` — the fixer's argument in Lemma 30.7″(i), which is right).
* **Circularity check (WebwKLR).** In the latest e-print of 1209.2463, WebCB is cited only in the introduction ("key step
  in matching … with canonical bases", line ~488) and in a remark about characteristic `p` (line ~2712). Thm 4.5 /
  Cor. 4.7 there rest on equivariant Borel–Moore homology, formality (Lunts), purity — not on WebCB. **No circularity.**
* **Also checked:** Prop. 5.16 (I2) is proved in §5 from Lemma 5.10 / Prop. 5.12 (stringy sequences); no §7 input.

## 3. Lemma 30.7″ (one red strand) — proof

Checked line by line.
* **(i) Field and `Q`.** Correct (see §2 for why the `K_0` argument handles a rescaling that need not commute with `⋆`).
* **(ii) VV.** VV §0: `k` a field of characteristic 0; `K(R)` = split Grothendieck group of f.g. graded projective
  **left** modules; `q[M] = [M[1]]` with `M[r]_i = M_{i+r}` (degrees lowered, = WebCB's `(1)`); §3.2: `σ_i(l)` has degree
  `a_i(l) = −i_l·i_{l+1}` (`−2` for equal colours), dots degree 2 — KL's grading, = KIHRT's. (4.4):
  `γ_𝒜(θ_{i_1}^{(a_1)}⋯θ_{i_k}^{(a_k)}) = [R_{\tilde i}]`, with (4.1) the left-to-right concatenation. Thm 4.5: `γ_𝒜` maps
  `{q^d b}` onto the classes of indecomposable projectives. So VV's `q` is `q_W = v`, the project's `q` (degrees raised)
  is `v^{−1}`, and **`β = id`**; the fixer's hedge "`β` = bar or identity, whichever …" is unnecessary (harmless: the
  argument is valid for either choice, since `σ(B) = B`, `\bar b = b`, monomials are bar-invariant). `σ` **is** needed:
  VV's `1_{(i_1,…,i_n)}` has `i_1` leftmost, whose class in the project's left-multiplication model is `θ_{i_n}⋯θ_{i_1}`.
  `σ(B) = B`: Fang–He §4.3, "By [Lusztig, Theorem 14.4.3], `σ(B) = B`" (read).
* **(iii) Duality.** Correct: `ι` intertwines the `⊛`-involution with bar (both antilinear, agree on the spanning
  monomials); `ι[P] = v^d b ⇒ P^⊛ ≅ P⟨2d⟩`; self-dual ⟺ `d = 0` (E3).
* **(iv) Cyclotomic quotient.** `φ = π∘ι_λ : R → T^{(λ)}` surjective (Prop. 30.2(a),(b) with one red strand; dominance not
  even needed for (b)); `End_0(Tφ(g)) = φ((gRg)_0)` local or 0; primitive idempotents of `T_0` are (up to conjugacy) images
  of primitive idempotents of `R_0` (decompose `1` in `R_0`; images are 0 or primitive); self-dual images come from
  unshifted self-dual `P`. `η∘φ_* = (y ↦ y^-v_λ)∘ι` on the spanning set `[R1_i] ↦ F_{i_n}⋯F_{i_1}v_λ`. `T⊗P = 0 ⟺ b^-v_λ = 0`
  (split `K_0` is free on indecomposables). Set equality with `B(λ)_{λ−ν}` by 14.4.11 (Fang–He §1.6, (14.4.11) in §3.2). ✓
* **Taken from VV without re-proof:** the geometric construction (§§1–3, Thm 3.6 `R ≅ ^δZ`) and Lemma 4.8 (I did not
  check them). VV's proof writes the multiplicity spaces `M_{L′}` as `ℂ`-vector spaces although §0 fixes an arbitrary
  field of characteristic 0; Lemma 30.7″ only needs VV for one algebraically closed field of characteristic 0 plus Thm 7.8,
  so this is immaterial (note N2).

**Verdict: proof** (given VV Thm 4.5, Lusztig 14.4.3, 14.4.11, WebCB Thm 7.8, Lemma 8.9).

## 4. Prop. 30.7′ — proof after minor repairs

### 4.1 What KIHRT §5 actually gives (read in v3 TeX)

* Root functions and their order: `(i,κ) ≤ (i′,κ′)` iff the cumulative black weight left of every red strand is `≤`;
  "higher = black strands further left". `S^κ_i = P̃^κ_i/U^κ_i`, `U` = images of maps from strictly higher `P̃`'s
  (equivalently: diagrams with a right crossing above all left crossings). Right modules; transport by `⋆` is harmless.
* Prop. 5.3 / Prop. 5.26: `End(S_α) ≅ R_{α(0)} ⊗ T^{λ_1}_{μ_1} ⊗ ⋯ ⊗ T^{λ_ℓ}_{μ_ℓ}`; `𝕊` fully faithful; `Ext^{>0}` vanishes
  between standards of one root function. Prop. 5.6: `η[S^κ_i] = s^κ_i = F_{i_{κ(2)}}⋯F_{i_1}p_1 ⊗ ⋯ ⊗ F_{i_n}⋯F_{i_{κ(ℓ)+1}}p_ℓ`
  — the pure tensor of the factors' state vectors, **factors in the order of the red strands**, each read left to right
  (the project's rule). Prop. 5.7: `𝕊` exact. Thm 5.8: simples = `cosoc 𝕊(⊠L_j)`, and (proof) `𝕊(⊠L_j)e_α ≅ ⊠L_j ≅ Le_α`.
* Lemma 5.19 + Prop. 5.21: `P^κ_i` has subquotients `P_{≥φ}/P_{>φ} ≅ S^{κ_φ}_{i_φ}` (shift `deg x_φ`, omitted in KIHRT's
  statement but visible in Lemma 5.19's `q^{−deg x_φ}`), `φ ∈ Φ`; every `φ ≠ id` moves some black strand to a block on its
  left, so `α_φ > α_{i,κ}` for `φ ≠ id`. **The shifts `deg x_φ` have no sign** (black crossings have degree −2); the
  positivity in Prop. 30.7′ is *not* read off from KIHRT — it is derived (Steps 2–3). Good: this is the right division
  of labour.
* Cor. 5.24 (+ Lemma 5.29): every standard has a finite projective resolution, so modules with a standard filtration
  have classes in `K_0` and `η` is additive along standard filtrations. **The fixer does not cite this** (R2).

### 4.2 Step by step

* **Step 0.** Correct. `Hom_{A⊗B}(P⊠Q, P′⊠Q′) = Hom(P,P′)⊗Hom(Q,Q′)` for f.g. projectives; with (I1) for the one-strand
  factors, `End(⊠Q_j)` is non-negatively graded with degree-0 part `κ`, so `⊠Q_j` is (absolutely) indecomposable; Krull–
  Schmidt gives all indecomposable projective `A_α`-modules. `𝕊(⊠_j A_je(I_j)) = e(i,κ)S_α = S^κ_i`; the two `ℤ[q^{±1}]`-
  linear maps agree on a `ℚ(q)`-spanning set of `K_0(A_α)`, target torsion-free ⇒ equal. With Lemma 30.7″:
  `η[𝕊(⊠Q_j)] = ⊗_j b_j ∈ S′`. **This is where Lemma 30.7″ enters, and the order of the factors is right.** No induction on
  the number of red strands is hidden: every factor algebra of KIHRT Prop. 5.3 has one red strand (`α(0) = 0` in the
  cyclotomic algebra), and the multi-strand structure is handled by the stratification, not by recursion.
* **Step 1 (trace filtration).** Correct, with two precisions:
  (a) Prop. 5.21 is not a chain statement. For **any** linear order of `Φ` refining the preorder, the chain of partial
  sums has subquotients `S^{κ_φ}⟨deg x_φ⟩`: each chain quotient is a quotient of `P_{≥φ}/P_{>φ}` (all `φ′ > φ` come earlier),
  hence of `S^{κ_φ}⟨deg x_φ⟩`, and the graded dimensions add up to `dim_q P` (Lemma 5.19 + Prop. 5.6 + injectivity of `η`)
  — the argument of Prop. 5.21's proof. The order induced by `α_1, …, α_r` refines the preorder, so `G_j` is a partial sum.
  The fixer says "by Prop. 5.21 and its proof (… dimension identity)"; it should be written out (R3).
  (b) `F_j(X) ⊆ G_j` needs: `β ∈ Λ_j`, `α_φ ∉ Λ_j` ⇒ `e_βS^{κ_φ} = 0`. Since `Λ_j` is an upper set, `β ∈ Λ_j` and
  `α_φ ∉ Λ_j` give `β ≰ α_φ` — **including the case `β` incomparable to `α_φ`**, where the definition of `S` (quotient by
  *higher* images) does not obviously kill `e_β`. The fixer cites "KIHRT: `e_βS^{κ_φ} ≠ 0 ⇒ β ≤ α_φ`". In KIHRT v3 this is
  **asserted, not proved** (proof of Thm 5.8: "This only possible if `α ≤ α′`"; proof of Prop. 5.17; proof of Prop. 5.26:
  "all the simple modules in `S^κ_i` are given by idempotents … with `α_{i,κ} ≤ α`"). It is **true**, by this argument
  (R1 — to be added):
  > *Support lemma.* If `α_t ≰ α_{(i,κ)}` then `e(i,κ)T̃e(t) ⊆ U^κ_i`, so `S^κ_ie(t) = 0` (right-module form).
  > *Proof.* By KIHRT Prop. 4.16 `e(i,κ)T̃e(t)` is spanned by diagrams `ψ_{w,κ′}…y^a` whose black crossings form a reduced
  > word of `w`, no red–black pair crossing twice, **the choice of diagram being free**. If, going down, no black strand
  > moved to a block on its left, the black weight left of each red strand could only decrease, i.e. `α_t ≤ α_{(i,κ)}`;
  > so some strand moves left. Let `p` be its top block and `b` the **leftmost** strand of block `p` that ends in a block
  > `p′ < p`. Every strand `c` left of `b` in block `p` ends in a block `≥ p`, hence right of `b`. Draw first (at the top)
  > `b` crossing these `c`'s and then red strand `p`, and complete by any reduced diagram from that slice to `t`. Each pair
  > crosses at most once and exactly the inverted pairs cross, so this is an admissible basis diagram; its top slice has a
  > right crossing and no left crossing, so the slice below it is strictly higher than `(i,κ)`, and the diagram lies in
  > `U^κ_i`. ∎
  With it, Step 1's remaining claims are right: the `Ext^1`-vanishing between standards of one root function (Prop. 5.26)
  splits `F_j/F_{j−1}` (for every pair of shifts); summands via full faithfulness; for `X = P^κ_i` with `α_{i,κ} = α_j`,
  `F_{j−1}(X) = U^κ_i` and `X/F_{j−1}(X) = S^κ_i` (only `φ = id` has `α_φ = α_{i,κ}`; and `β ∈ Λ_{j−1} ⇒ β ≰ α_j`).
* **Step 2 (top quotient unshifted).** Correct. `L^⊛ ≅ L` from WebCB (star) and `Hom(P,L)` = `κ` in degree 0; `L` is a
  quotient of a standard of root function `α`, so supported on `≤ α` (support lemma); `F_{j_0}(P) = P` (Nakayama,
  `P` local); `F_{j_0−1}(P) ≠ P` because every `β` earlier than `α` in the linear order satisfies `β ≰ α`. `Δ = P/K ≅ 𝕊(M)`,
  `M = (⊠Q_j)⟨m⟩` with `Q_j` self-dual. `hd Q_j` is absolutely simple (`End = κ` by (I1)) and self-dual (same argument as
  for `L`), so `⊠hd Q_j` is simple; `L ≅ h(⊠hd Q_j)⟨m⟩`, `e_αL ≅ (⊠hd Q_j)⟨m⟩` as graded spaces (Thm 5.8's proof: the unit
  `M → 𝕊(M)e_α` is degree-preserving, and the kernel of `𝕊(⊠L_j) → L` is killed by `e_α`, KIHRT Lemma 5.9). Both
  `dim_q e_αL` and `dim_q ⊠hd Q_j` are non-zero and bar-invariant (`⋆` fixes `e_α`), and `dim_q e_αL = q^m dim_q ⊠hd Q_j`,
  so `q^{2m} = 1`, `m = 0`. This also fixes the multiplicity of the top standard to exactly one. ✓
* **Step 2′ (every standard `𝕊(⊠Q′)` is a degree-0 quotient of a self-dual projective).** Correct (Krull–Schmidt for
  f.d. graded modules; `X/F_{j−1}(X) ≠ 0` forces the head of `X` to have root function exactly `α_j`, by the upper-set
  argument; full faithfulness and uniqueness of the self-dual shift give `m′ = 0`).
* **Step 3 (strictly positive shifts).** Correct, and this answers the "strict vs non-strict / degree 0" question:
  `Φ(P)` lives in degrees `≥ 0` with `Φ(P)_0 = κ·id_P` — this uses **both** halves of mixedness (`Hom_{<0} = 0` *and*
  `Hom_0 = δκ`, i.e. `Hom(P_c,P)_0 = 0` for `P_c ≇ P` and `End(P)_0 = κ`). `Φ(K) ⊆ Φ(P)` cannot contain `id_P` (`K ≠ P`), so
  `Φ(K)_{≤0} = 0`. A subquotient `𝕊(⊠Q′)⟨k′⟩` of `K` receives the degree-`k′` composite `P_{c′} ↠ 𝕊(⊠Q′) → 𝕊(⊠Q′)⟨k′⟩`;
  exactness of `Φ` lifts it to a non-zero element of `Φ(K)_{k′}`; so `k′ ≥ 1`. Without the degree-0 half of mixedness one
  would only get `k′ ≥ 0`; with it, the inequality is strict. No positivity of the `deg x_φ` is used. ✓
* **Step 4 (class).** `η[P] = e + Σ v^{−k′}e′`, `k′ ≥ 1` (`η[X⟨h⟩] = v^{−h}η[X]`, §1.2 — `q = v^{−1}`), `e, e′ ∈ S′`; needs
  additivity of `η` along the filtration (Cor. 5.24, R2). (I6): `η` intertwines the `⊛`-involution with Lusztig's `Ψ` — both
  antilinear, agreeing on `η[Te(s)] = p^{full}_s`, which `Ψ` fixes (`Ψ(ux) = \bar uΨ(x)` and `Ψ(x⊗v_top) = Ψ(x)⊗v_top`, since
  `Θ ∈ (U^-⊗U^+)^∧` with Lusztig's coproduct; WebCB Prop. 7.3(3), bar part, whose proof is complete). (I5): **Bao–Wang
  Thm 2.9(1) is literally the needed statement**: unique element of `ℒ = ℤ[q^{−1}]·(B_1⊗⋯⊗B_ℓ)` that is `Ψ`-invariant and
  `≡ b_1⊗⋯⊗b_ℓ mod q^{−1}ℒ`, with BW's `q` = Lusztig's `v`, Lusztig's `Ψ = Θ∘(‾⊗‾)` iterated, Lusztig's coproduct, all
  factors highest weight (`r = 0`). The lattice is the right one (`v^{−1}`, consistent with `q = v^{−1}`); no partial order
  is needed for the uniqueness as quoted (the order is inside BW's proof). ✓
* **Step 5.** Correct (injectivity from freeness of split `K_0`; count from (I2) and KIHRT Thm 4.38).

### 4.3 Points of wording (not gaps)

* "**no bilinear form at all**" (statement of Prop. 30.7′) is not accurate: Steps 1, 2, 2′ use KIHRT Prop. 5.26 (full
  faithfulness of `𝕊`), whose proof computes `dim_q End(S_α) = ⟨[S_α],[S_α]⟩` through KIHRT's Euler-form identification
  (Lemma 4.36: `⟨v,w⟩ = ⟨Θ^{(ℓ)}v,w⟩_Sha`) and its multiplicativity on pure tensors of matching weights. That
  multiplicativity uses only `Θ ∈ 1⊗1 + (weight-changing terms)`, true for `Θ` and `\bar Θ` alike, so the `Θ`-versus-`\bar Θ`
  question that §5.2 raises against R30's route **does not affect** Prop. 30.7′. Say "no form beyond the one inside KIHRT
  Prop. 5.26's proof" (R4).
* The "Status" line of Prop. 30.7′ lists the KIHRT inputs as "Props 5.6, 5.7, 5.21, 5.26, Thm 5.8, Lemma 5.19"; Cor. 5.24
  (finite resolutions of standards; additivity of `η`) and Def. 5.4 / Prop. 5.3 are also used.

**Verdict on Prop. 30.7′: proof after minor repairs R1–R4.** The argument is the BGS-type one (standard filtration +
mixedness ⇒ only positive shifts), correctly executed; I found no gap and no circularity.

## 5. Dependency map §5.3 and Thm 30.1(d′) — correct

* Every row checked against §§3–7. (d′): unique self-dual shift from Thm 30.7(1) (WebCB Prop. 5.16) + Prop. 30.3(i),(iii) +
  E3; Ψ ⟺ ⊛ (both antilinear, fix every `[T̃e(s)]` resp. `m^{full}_s`); positivity from Prop. 30.3(ii) + Thm 30.7(3)
  (mixedness). **No use of (c) or of Thm 7.4.** Rows "Cor. 30.8 no", "Cor. 30.10(a),(b),(d) no", "Cor. 30.11 count no",
  "Cor. 30.10(c),(e), Cor. 30.11(a) bijection, (c), Remark (iii) yes" are right.
* **R5 (cross-references).** The *proofs* still cite Thm 30.1(d) where (d′) is meant: Cor. 30.8's proof ("(a) is Thm
  30.1(d)") and Cor. 30.10's proof ("`⊕ (P′_T)^⊛⟨−h⟩ = ⊕ P′_T⟨−h⟩` (Thm 30.1(d))"); Cor. 30.10's hypothesis "normalised by
  `κ[P′_T] = b_T ∈ B_0` (equivalently `⊛`-self-dual)" uses (c) for "equivalently". The bracketed [after R30] notes say the
  right thing; the citations should be changed to (d′) and the hypothesis stated as "`⊛`-self-dual" so that the map is true
  of the text as written.
* With Prop. 30.7′ accepted, the "yes" rows depend on Prop. 30.7′'s inputs (§8), not on Thm 7.4 — as §5.3 says.

## 6. The notes "[after 30 / R30]" in 27 and 26 — accurate

* **27 §0** (status of (II)): Theorem 30.1(c); modulo 30's literature incl. Thm 7.4, or via Prop. 30.7′ "not yet
  refereed" (now refereed here); (I)(a) without (F4) (Cor. 30.10(b)); (I)(b)'s transfer step on Props 30.2–30.3 and (d′)
  (30's E6 paragraph). **Correct.** **27 §11.1** two rows: same content. **Correct.**
* **26 §0 bullet, §10.2 bullet, §12′ head note, sl_7 ω_3 row, two status lines.** Checked against 26 Lemmas 26.7, 26.8,
  Algorithm 26.9/26.9′ (§1.7) and Prop. 26.13:
  * Lemma 26.8 used (S) only to get that every `b_T` is bar-invariant in the normalisation in which positivity holds.
    In the self-dual normalisation this is (d′) (unique self-dual shift; Ψ ⟺ ⊛) and positivity is Cor. 30.8(a). Lemma
    26.7 needs palindromic `c_T` and positivity in the same normalisation — now available. 26's families are in that
    normalisation (whole types: `[Ag_s⟨N_s⟩] = m_s` Ψ-invariant; complements: `m_s − Σc_Tb_T`, `c_T ∈ ℤ`). So Algorithm
    26.9′'s output for sl_7 ω_3 (7914 = rank `K_0`, Thm 30.1(b)) is the set of types **without (S)**, and the palindromic
    completion above `h = 13` is Cor. 30.10(d) (25 Thm 25.6 + (d′) + Cor. 30.8(b)). **"The sl_7 ω_3 terms no longer need
    (S)": correct**, conditional on 26's sl_7 ω_3 computations (not reproduced — the notes say so) and 25 Cor. 25.7.
  * **"(F4) no longer needed for Thm 26.12(b)"**: correct for families in the self-dual normalisation (Cor. 30.10(b) =
    Cor. 30.8(a) + Cor. 25.7 + 24.19's argument; as R30 found).
  * Neither note uses Thm 30.1(c); both say where (c) would enter (Cor. 30.10(c) route for sl_7 ω_3, not run). ✓
* **N1 (wording nit).** 26 §1's preamble defines (S) as "graded characters palindromic **in Webster's normalisation**";
  30 proves (S) in 24 §3.1's form (`L^⊛ ≅ L⟨k_T⟩`), with `k_T = 0` in the **self-dual** normalisation. The §12′ note says
  exactly this; the §0 bullet ("(S) is no longer a hypothesis") should add "in 24 §3.1's form; the Webster-normalisation
  form is not proved and not needed" (R30's E2 caveat).

## 7. Numerical test (optional) — `checks/R30b_posit.py` [all pass; control detects signs]

*What it tests.* The conclusion of Prop. 30.7′ Step 4 (= Bao–Wang 2.12(3) / WebCB Cor. 8.8) in a case the fixer did not
test: **type D_4**, and a factor whose canonical basis is **not a weight basis**. Plain python3, < 10 s per run, imports
`R30_cyclo.py` read-only (its exact Laurent arithmetic, minuscule modules for any simply-laced Cartan matrix, Lusztig's
`Ψ` by the characterising recursion, triangular solve). Model: `T = V(ω_1)^{a}⊗V(ω_3)^{b}⊗V(ω_4)^{c}` (minuscule factors),
`V(BIG) = U^-·(top) ⊂ T` with `BIG = aω_1 + bω_3 + cω_4` (not minuscule), `W = T ⊗ V(ω_1) ⊗ V(ω_1)` (the D_4 ω_1 cup's red
labels), weight space at lowering `ν = (2,2,1,1)`. `B(BIG)` is read off as `B(T) ∩ V(BIG)` and the canonical basis of
`V(BIG)⊗V(ω_1)⊗V(ω_1)` as `B(W) ∩ (V(BIG)⊗V⊗V)` (Lusztig 27.1.7, 27.3.6; Bao–Wang Prop. 2.11) — both **tested** by counts
(C1), (C2). Then each element is expanded in `B(BIG)⊗B(ω_1)⊗B(ω_1)` and checked for (P): coefficient 1 at the key-maximal
term, all others in `v^{−1}ℤ_{≥0}[v^{−1}]`. Control (N): the inverse expansion must show negative coefficients.
Prediction (docstring, before the first run): all of (C1), (C2), (P_T), (P_W), (P_B) hold; (N) detects signs.

| run (log `checks/R30b_logs/`) | `dim W_ν` | (P_W) coeffs / neg | (C1) weights | (C2) | (P_B) elements / coeffs / neg | leading factor not a pure tensor of `T` | (N) neg / total |
|---|---|---|---|---|---|---|---|
| `BIG = 2ω_1+ω_3+ω_4` (`posit_D4_big2011.log`, 0.9 s) | 189 | 4555 / 0 | 15/15 | 80 = 80 | 80 / 556 / 0 | 62 | 429 / 867 |
| `BIG = 2ω_1+2ω_3+2ω_4` (`posit_D4_big2022.log`, 5 s) | 444 | 20 722 / 0 | 15/15 | 80 = 80 | 80 / 556 / 0 | 72 | 429 / 867 |
| `BIG = 3ω_1+2ω_3+ω_4` (`posit_D4_big3021.log`, 7 s) | 452 | 23 168 / 0 | 15/15 | 80 = 80 | 80 / 556 / 0 | 68 | 429 / 867 |

Also 0 triangularity violations, 0 failures of `Ψ(b) = b`, (P_T) for `B(T)` at all 15 weights. The `B(BIG)⊗B⊗B` data
(80 elements, 556 coefficients, 429/867 in the control) are **identical for three different realisations** `T` (6 or
8 factors), as they must be (they are intrinsic to `V(BIG)⊗V⊗V`, and stable in `BIG` here). *Limits:* this checks the
quantum-side conclusion and conventions in type D with a non-trivial factor basis; it does not test the categorical
steps (standard filtrations, heads), which are checked by reading only. `BIG_2 = 0` is forced by the minuscule
realisation (ω_2 of D_4 is not minuscule), so these `BIG` are below Lemma 30.4's threshold — irrelevant for (P).

## 8. Verdict

* **Prop. 30.7′: proof after minor repairs** (R1–R4; no gap; no circularity). Positivity of the off-diagonal shifts is
  strict (`k′ ≥ 1`) because both halves of mixedness are used (Step 3), the top standard is unshifted with multiplicity
  one because heads are self-dual (Step 2); the classes of the standards are the pure tensors `⊗b_j` in the order of the
  red strands (KIHRT Prop. 5.6 + Lemma 30.7″, Step 0); no induction on the number of red strands; Bao–Wang 2.9(1) is
  exactly the uniqueness needed (`ℤ[v^{−1}]`-lattice of pure tensors, Lusztig's `Ψ`, `v^{−1}`-congruence; no order needed).
* **Lemma 30.7″: proof** (R6 cosmetic).
* **§5.3 and (d′): correct** (R5 for the citations in the proofs of Cor. 30.8, 30.10).
* **Notes in 26, 27: accurate** (N1 wording).

**What Theorem 30.1(c) now rests on** (with Prop. 30.7′ replacing WebCB Thm 7.4 + Prop. 1.10 + form part of Prop. 7.3):

| statement | read by me? | published, proof complete as far as I can tell? |
|---|---|---|
| KIHRT Prop. 4.16 (basis), Lemma 4.37, Thm 4.38 (graded `η`) | yes (v3 TeX) | yes (R30 checked; Memoirs AMS) |
| KIHRT §5: Def. 5.4, Prop. 5.3, 5.6, 5.7, Thm 5.8, Lemma 5.19, Prop. 5.21, Cor. 5.24 (+ Lemma 5.29), Prop. 5.26 | yes; Prop. 5.5 (act-filter, long induction) only skimmed | yes, **except** the support statement `e_βS ≠ 0 ⇒ β ≤ α_S`, used in the proofs of Thm 5.8, Prop. 5.17, Prop. 5.26 and in Prop. 30.7′, which KIHRT asserts without proof — true, short proof in §4.2 (R1) |
| WebCB Cor. 8.10 ← Thm 8.7 ← Lemmas 1.13, 1.15, 1.18, Prop. 8.6; Thm 7.8 (← Cor. 5.11, Lemma 5.10); Lemma 8.9 | yes | yes, modulo Prop. 8.6 = WebwKLR (geometry: Ext-algebra of semisimple perverse sheaves, formality/purity, decomposition theorem — statement read, proof not checked) |
| WebCB Prop. 5.16 (unique self-dual shift); Lemma 1.3, eq. (star) | yes | yes (Lemma 1.3's proof is called a sketch by the author; standard) |
| WebCB Prop. 7.3(3), bar part (for (I6)); Lusztig 4.1.2, 24.1.2 shape of `Θ` | yes; Lusztig as restated in Fang–He / Bao–Wang | yes |
| VV Thm 4.5 (via Lemma 30.7″) | statement and §4.7 proof read; §§1–3, Lemma 4.8 not checked | published (Crelle 2011); geometric part not checked by me |
| Lusztig 14.4.3 (`σ(B) = B`), 14.4.11 (`B(λ)` = non-zero `b^-v_λ`), 3.5 (presentation of `V(λ)`) | restatements (Fang–He §§1.4, 1.6, 3.2, 4.3) | standard (book not read) |
| Bao–Wang Thm 2.9 (= Lusztig 27.3.2 iterated, 27.3.6) | yes | yes ("standard proof of 27.3.2 goes through"; in finite type it is Lusztig's theorem) |
| the rest of Thm 30.1's proof (Props 30.2–30.6) | (R30) | refereed in R30 |

**WebCB Thm 7.4 is no longer needed for anything in 30.** Every listed input is a published theorem; the only proof
pieces not checked by anyone in the project are the geometric ones inside VV and WebwKLR (as for R30) and Lusztig's book.

## 9. Errors, ranked (place → repair)

1. **R1 (minor–moderate; input attributed to the source that the source only asserts).** §5.1 Step 1 ("KIHRT:
   `e_βS^{κ_φ} ≠ 0 ⇒ β ≤ α_φ`") and Step 2, §2 table row for KIHRT §5. KIHRT v3 asserts this inside the proofs of Thm 5.8,
   Prop. 5.17, Prop. 5.26 without proof; it is needed precisely for `β` incomparable to `α_φ`. True — add the support lemma
   of §4.2 (choice of basis diagram with a right crossing at the top; KIHRT Prop. 4.16).
2. **R2 (minor; missing citation).** Step 4 adds classes along a standard filtration; Step 0 uses `η[S^κ_i]`. Cite KIHRT
   Cor. 5.24 (+ Lemma 5.29): standards have finite projective resolutions, so `η` is defined and additive on modules
   with standard filtrations (or work in `G_0 ⊗ ℚ(q)` via the Cartan matrix).
3. **R3 (minor; spell out).** Step 1: Prop. 5.21 gives `P_{≥φ}/P_{>φ} ≅ S^{κ_φ}⟨deg x_φ⟩`, not a chain; add the three lines
   showing that every linear refinement of the preorder gives a chain with these subquotients (dimension count of its
   proof), and record the shift `⟨deg x_φ⟩` (omitted in KIHRT's statement; it has no sign).
4. **R4 (minor; overclaim).** Statement of Prop. 30.7′ and §5.2: "no bilinear form at all" — KIHRT Prop. 5.26 (full
   faithfulness of `𝕊`, used in Steps 1, 2, 2′) is proved with the Euler-form identification KIHRT Lemma 4.36, in a form
   insensitive to `Θ` vs `\bar Θ` (only `Θ_0 = 1⊗1` contributes on matching-weight pure tensors). Rephrase; add that the
   `Θ`-question of §5.2 does not touch Prop. 30.7′.
5. **R5 (minor; cross-references).** Proofs of Cor. 30.8 ("(a) is Thm 30.1(d)") and Cor. 30.10 ("`(P′_T)^⊛ = P′_T` (Thm
   30.1(d))") should cite (d′); Cor. 30.10's hypothesis "normalised by `κ[P′_T] = b_T ∈ B_0` (equivalently `⊛`-self-dual)"
   should read "`⊛`-self-dual (by Thm 30.1(c), `κ[P′_T] ∈ B_0`)", so that §5.3's "no" rows are true of the text.
6. **R6 (cosmetic).** Lemma 30.7″(ii): drop "β = bar or identity, whichever …": VV (0.2) and §3.2 give `q[M] = [M[1]]`,
   `M[1]_i = M_{i+1}`, KL's grading — so `β = id`; and `σ` is needed because VV's (4.1) concatenates left to right.
7. **R7 (sourcing).** "WebCB Prop. 8.6 (= WebwKLR 4.9)": in the latest arXiv e-print of 1209.2463 the content is Thm 3.5
   (`T̃^λ` = reduced quotient of a weighted KLR algebra), Thm 4.5 (Ext-algebra, Verdier duality ↔ `a ↦ a*`), Cor. 4.7
   (non-negative grading); its 4.9 is an unrelated lemma. Add, with: WebwKLR cites WebCB only in remarks (no circularity).
8. **N1 (wording).** 26 §0 bullet "(S) is no longer a hypothesis": add "in 24 §3.1's form (`L^⊛ ≅ L⟨k_T⟩`, `k_T = 0` in the
   self-dual normalisation); the form 'palindromic in Webster's normalisation' of 26 §1 is not proved and not needed".
9. **Status labels.** "Prop. 30.7′ … not refereed / not yet refereed" in 30 (REVISION NOTES, §0, §5.1, §5.3, §10) and in
   27 §0, §11.1 → "refereed in R30b: proof after minor repairs R1–R4".

No error found in: Steps 0, 2, 2′, 3, 5 of Prop. 30.7′; Lemma 30.7″ (i)–(iv); (I1) and its independence from Thm 7.4;
(I5), (I6); (d′); the dependency map's rows; the 26/27 notes' claims; every theorem number cited from WebCB v5, KIHRT v3,
VV, Bao–Wang, Fang–He v2.

## 10. Repair list (for a fixer; in order)

1. R1: insert the support lemma (statement + proof of §4.2) before Step 1; cite it in Steps 1, 2 instead of "KIHRT".
2. R2, R3: in Step 1/Step 4 cite KIHRT Cor. 5.24 (+ Lemma 5.29) and write out the chain argument with the shifts.
3. R4: rephrase "no bilinear form at all"; one sentence on KIHRT Prop. 5.26's use of Lemma 4.36.
4. R5: change the citations in the proofs of Cor. 30.8 and 30.10 to (d′); restate Cor. 30.10's normalisation hypothesis.
5. R6, R7: wording in Lemma 30.7″(ii); WebwKLR numbers in §2 / (I1).
6. N1 in 26 §0; status labels (item 9) in 30 and 27.

## 11. What I verified independently, and what I could not check

* **Read in the source (TeX, fetched fresh):** WebCB v5 §1 (Defs 1.1–1.12, Lemmas 1.3, 1.6, 1.8, 1.13, 1.15, 1.16, 1.18,
  Thm 1.9, Prop. 1.10), §5 (Lemma 5.10, Cor. 5.11, Prop. 5.12, Thm 5.13, Prop. 5.16, Thm 5.17), §6 (Lemma 6.5, Props 6.6,
  6.7, Cor. 6.8), §7 in full, §8 in full; KIHRT v3 §5 (5.1–5.29; Prop. 5.5's proof skimmed), Prop. 4.33, Lemma 4.36,
  Prop. 4.16 statement; VV §0, §3.1–3.3, §4.1–4.7; Bao–Wang §2 in full; Fang–He §1.4, §1.6, §4.3; WebwKLR (1209.2463,
  latest e-print) §3.5–3.6, §4.5–4.7 statements and its citations of WebCB. Theorem numbers by my own counter.
* **By hand:** every step of Lemma 30.7″ and Prop. 30.7′; the support lemma (§4.2, my proof); the chain refinement of
  Prop. 5.21; the dependency map and (d′); Lemmas 26.7, 26.8, Algorithm 26.9 against the Part C notes.
* **By computation (own code):** §7 (type D_4, non-minuscule factor; three runs, control).
* **Not checked:** the geometry inside VV (§§1–3, Thm 3.6, Lemma 4.8) and inside WebwKLR (Thm 4.5's proof); KIHRT
  Prop. 5.5's proof in detail; Lusztig's book (restatements only); published journal numbering of WebCB, KIHRT, VV,
  WebwKLR (arXiv TeX numbers throughout); the categorical side of Prop. 30.7′ numerically (no standard filtration or head
  was computed); 26's sl_7 ω_3 computations (the notes correctly say these are not reproduced).
