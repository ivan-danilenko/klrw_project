# R30 — Referee report on `30_canonical_basis_proof.md` (indecomposable projectives of `T̃` = canonical basis)

## RESUME NOTES (keep at the top; saved after every finished step)

* 2026-11-30 start (referee R30). Read: README_FOR_PROVERS, 30 in full, 27 §5.1′, §§10–11, R27 in full, 25 §0.0 and
  §2.6, 26 §7.1, 24 §3.1 (Thm 24.2, Lemma 24.3, (S)) and Prop. 24.19.
* Sources fetched (arXiv e-prints, own scratch dir): KIHRT 1309.3796v3 (merged-arXiv.tex), WebCB 1209.0051v5 (CB.tex),
  Bao–Wang 1403.0039 (tensorprodCB.tex), Fang–He 2510.12154v2. Read: KIHRT Defs 4.3–4.7, §4.3 basis (def. of B, Prop
  4.16 + proof, Thm 4.18, Prop 4.19), §4.7 in full (Prop 4.33, Lemma 4.36, 4.37, Thm 4.38, Prop 4.39 + proof), §Notation;
  WebCB §Notation, intro Thm 0.1, §1 in full, §5 (Thm 5.3, stringy sequences, Lemma 5.10, Cor 5.11, Prop 5.12, Thm 5.13,
  Cor 5.15, Prop 5.16, Thm 5.17), §7 in full, §8 in full; Bao–Wang in full; Fang–He §1 (Preliminary) and Lemma 3.1.
  Own theorem counter run on both TeX files (KIHRT v3: 4.3/4.5/4.7/4.16/4.36–4.39/7.3/7.5 confirmed; WebCB v5 with
  `\excise` removed: 1.9, 1.10, 1.11, 1.13, 1.15, 1.16, 1.18, 5.3, 5.13, 5.17, 7.4, 7.5, 7.7, 7.8, 8.5–8.7, 8.9, 8.10).
* Q7 DONE (`checks/R30_cyclo.py`, plain python3, < 1 min; logs `checks/R30_logs/cyclo_*.log`).
* **Report complete (all of Q1–Q7, verdict, errors, repairs). Nothing of mine is running.**

---

## 0. Verdicts

| item | verdict |
|---|---|
| **Theorem 30.1** (classes of indecomposables of `T̃` = canonical basis `B_μ`, positivity, self-duality) | **theorem modulo cited literature**, after minor repairs to the write-up (E1–E8; none touches the logic). Parts (a), (b), (d) do not depend on WebCB Thm 7.4; part (c) does (or on Bao–Wang Thm 2.12(1), which is not an independent proof) — §4 |
| Prop. 30.2 (`φ_M` surjective, injective below `2(Mm_0 − n(n−1))`) | **holds** (checked line by line; bound uniform; sharp for one black strand) |
| Prop. 30.3 (degree-0 injective surjection ⇒ bijection on indecomposables, `K_0` iso, Hom comparison, duality) | **holds**; uses only finiteness/boundedness from the basis theorem, no positivity, no circularity; one missing line (E3) |
| Lemmas 30.4, 30.5, Prop. 30.6 (quantum step) | **hold**; confirmed numerically in the cyclotomic model with negative controls (§7) |
| Thm 30.7 (cyclotomic input) | **published theorem** (WebCB Thm 0.1(b) = Thm 8.7/Cor 8.10 + Thm 7.4 + Prop 1.10); the written proof of Thm 7.4 case (3) is a sketch in **two** places, not one (E1) |
| Remark 30.6′ | **both halves verified** (KIHRT's display is inconsistent; 30 does not use it) |
| Cor. 30.8, Lemma 30.9, Cor. 30.11 | **hold** (given Thm 30.1) |
| **Cor. 30.10** (terms of the minimal resolution = coefficients of the invariant vector in `B_0`) | **holds modulo cited literature and the refereed project results** (25 Thm 25.6/Cor 25.7, 27 Thm 27.1(I)(b), 24.19's argument); (a), (b), (d) do not need WebCB Thm 7.4, (c), (e) do; one overstatement in (a) about "25's `k = 0`" (E2) |
| Numerical test (own code) | sl_4 ω_2 (34/34) and sl_5 ω_2 (143/143): the stored basis of 27 and the types of the stored minimal resolutions map under `q_M` onto Lusztig's canonical basis of the cyclotomic `V(Mλ_0)⊗V(ω)⊗V(ω*)`, and the Ext polynomials equal the coefficients of the invariant vector, type by type; four negative controls fail as they must |

---

## 1. Question 1 — Prop. 30.2 [holds]

Checked against KIHRT v3 Def. 4.3 (violated = some black strand leftmost at some slice), Def. 4.4 (degree: black–black
crossing `−⟨α_i,α_j⟩`, dot `⟨α_i,α_i⟩ = 2`, red–black crossing `⟨α_i,λ⟩ = λ^i` in the simply-laced case), Def. 4.5–4.7,
and the definition of the basis `B` before Prop. 4.16 (`ψ_{w,κ′}e(i,λ,κ)y^a`, chosen arbitrarily subject to: black
crossings a reduced word of `w`, **no red–black pair crosses twice**).

* (a) In a basis diagram with bottom and top in `e_M` every black strand starts and ends right of `Mλ_0`, hence crosses
  it an even number of times, hence not at all. Red strands never cross each other, so the diagram is `ι_M` of a diagram
  of `T̃^λ` satisfying the same two conditions. Since the choice in KIHRT's `B` is free, choosing `ι_M(B(T̃^λ))` for the
  `e_M`-block makes `ι_M` a bijection of bases. Correct.
* (b) Every state of `T^{(M)}` not in `e_M` has a black strand left of `Mλ_0`, which is the leftmost red strand: violating,
  so `π(e_M) = 1`. Correct.
* (c) `K_M` is spanned by `a D b` with `D` violated; cutting `D` at a generic slice where the black strand is leftmost
  gives `x e(t) y` with `t` violating. A basis element of `e(s)T̃^{(M)}e(t)` (`s` in `e_M`) contains a black strand that
  crosses `Mλ_0` an odd number of times, hence once: degree `Mλ_0^i ≥ Mm_0`; other red–black crossings and dots `≥ 0`
  (dominance); at most `ℓ(w) ≤ n(n−1)/2` black crossings, each `≥ −2`. So every basis element there has degree
  `≥ Mm_0 − n(n−1)`; same for `e(t)T̃e(s′)`. Homogeneous elements are combinations of basis elements of their own degree,
  so `(e_MK_Me_M)_d = 0` for `d < 2(Mm_0 − n(n−1))`. **Every inequality is right.**
* *Uniformity.* The bound depends only on `n = ht ν`, `m_0` and `M`, not on the states: uniform over the weight space, as
  needed in §6.
* *Sharpness (hand check).* One black strand of colour `i`, one red `λ`, `λ_0 = ω_i`-type with `m_0 = 1`: in `T^{(M)}`,
  `y^{M} e(Mλ_0, b, λ) = 0` (bigon with `Mλ_0` = violating diagram), degree `2M = 2(Mm_0 − n(n−1))` for `n = 1`. The bound
  is attained.
* The Remark after the proof is accurate: KIHRT's proof of Prop. 4.39 says "This functor is full, and … faithful in
  degree `d`" with no argument (checked in the TeX). `r_N` there is "apply `Ĩ^*_λ` (red strand added on the **left**),
  then add the violating relation" — the same as `φ_M`.

## 2. Question 2 — Prop. 30.3 [holds; one line missing (E3)]

* *Hypotheses available before the theorem.* For `A = T̃^λ_ν` the basis theorem gives: finitely many states (unital),
  each `e(s)Ae(t)` has degrees `≥ −n(n−1)` and finite-dimensional graded pieces (dots have degree 2). Nothing from Thm
  30.1 or Cor. 30.8 is used: **no circularity**. Positivity is not used anywhere in Prop. 30.3.
* *Krull–Schmidt and the description `Ag⟨a⟩`.* A f.g. graded projective is a summand of a finite `⊕A⟨a_k⟩`, whose
  degree-0 endomorphism ring `⊕A_{a_k−a_l}` is finite-dimensional; so graded Krull–Schmidt holds and each indecomposable
  is a summand of one `A⟨a⟩`, i.e. `≅ Ag⟨a⟩`, `g` primitive in `A_0`. Correct.
* *(i).* `φ_0` is surjective (graded surjection) and injective (hypothesis): `A_0 ≅ A′_0`. No idempotent lifting is
  needed. The converse step (homogeneous preimages `x, y`, then `xy − g ∈ (gAg)_0 ∩ ker φ = 0`) is right; it works for
  every shift difference, so `r` is injective on indecomposables **up to shift**. Correct.
* *Missing line (E3).* "`K_0` is free over `ℤ[q^{±1}]` on indecomposables up to shift" needs `P ≇ P⟨k⟩` for `k ≠ 0`.
  True because each `gAg` is bounded below: `xy = g` with `x ∈ (gAg)_k`, `y ∈ (gAg)_{−k}` gives `x^m y^m = g` for all
  `m`, impossible as one of `x^m, y^m` has degree `→ −∞`. One sentence should be added.
* *(ii), (iii).* Correct as stated (`φ(gAg′) = φ(g)A′φ(g′)`; `P^⊛ = Aγ(g)` for `P = Ag`; `φ_M⋆ = ⋆φ_M` since the
  reflection fixes the vertical strand `Mλ_0` and preserves violated diagrams).
* Remark (not an error): WebCB Lemma 1.16 (`asymptotic`) is the abstract form of this limit argument; WebCB Prop. 8.6 +
  Lemma 1.18 give mixedness of `T̃^λ_μ` itself directly (see §4).

## 3. Question 3 — the quantum step [holds]

Sources: Fang–He §1 (read: Lusztig's `Δ(E_i) = E_i⊗1 + K_i⊗E_i`, `Δ(F_i) = 1⊗F_i + F_i⊗K_{−i}`; `Λ_λ =
M_λ/ΣU^−F_i^{⟨i,λ⟩+1}v_λ`; `B(Λ_λ) = {b^−η}∖{0}` (14.4.11), almost orthonormal for `(,)_{Λ_λ}`; `Θ = Σ(−v)^{tr ν}Σ_b
b^−⊗b^{*+}`; `Ψ(um) = ūΨ(m)` (24.1.2)), Bao–Wang §2 (Remark 2.1: `Θ` in a completion of `U^−⊗U^+`; Thm 2.7, 2.9;
associativity paragraph), KIHRT/WebCB §Notation (same coproduct). Lusztig's book was not available to me either.

* **Lemma 30.4.** `q_M` intertwines `F_i` (Δ puts `F_i` or `1` on the first factor, `K̃` only on later ones) and `⊗v_{λ_j}`.
  The kernel of `f_β → V(Mλ_0)`, `y ↦ y^−v`, is `(Σ_i fθ_i^{Mλ_0^i+1})_β = 0` when `Mλ_0^i ≥ ν_i ≥ β_i`; surjectivity onto
  the weight space holds because every `β` occurring satisfies `β ≤ ν`. Correct. Threshold sharp: my run with `BIG = ρ` for
  sl_4 ω_2 (where `ρ^2 = 1 < 2 = ν_2`) gives rank 33 < 34 (§7), as in 30's S1.
* **Lemma 30.5(a).** Correct: `Ψ_M(ux) = ūΨ_M(x)` and `Ψ_M(x⊗v_top) = Ψ_M(x)⊗v_top` (because `Θ ∈ U^−⊗U^+` with
  Lusztig's coproduct) force `Ψ_M(p_{s′}) = p_{s′}`; the `m_s` span (also directly: `V⊗V(λ)` is generated by `V⊗v_λ`
  under `U^−`). **(b)** Correct: with the left bracketing `Θ_ν` (`ν>0`) strictly raises the weight of the last factor;
  same-key contributions vanish because bar fixes `B(∞)` and each `B(λ_j)`. The lexicographic order of dominance orders is a
  strict partial order, so "minimal key" in Prop. 30.6(a) is legitimate. **(c)** Correct by the transport argument given
  (term-by-term `q_M∘Θ = Θ∘q_M` on the first factor, `\overline{y^−v} = ȳ^−v`, then associativity 27.3.6 as restated in
  Bao–Wang §2.3). The citation "Fang–He Lemma 3.1's construction for a Verma module `M_ζ ⊗ M′`" overreaches: Fang–He 3.1 is
  for `M_ζ⊗Λ_λ` (one simple factor) only (E4); 30's own transport argument is what proves (c).
* **Prop. 30.6.** (a) uniqueness argument correct; (b) existence by transport from Lusztig/Bao–Wang Thm 2.9 for `V_M`
  (all labels dominant, finite type) correct; (c) independence of `M` and bracketing correct; (d) "27 §10.1's object is
  `B_0`" — confirmed independently by my T1 for sl_4 ω_2 and sl_5 ω_2 (§7).
* **Is "the canonical basis of `𝕍_μ`" well defined and equal to 27 §10.1's object?** Yes (Prop. 30.6(a)–(b)); the
  object 27 computes (Ψ fixing the `m_s`, triangular solve) satisfies Definition 30.0, and my T1 shows its image under
  `q_M` is exactly Lusztig's canonical basis of the cyclotomic target, computed by code that shares nothing with 27's.

## 4. Question 4 — the cyclotomic input (Theorem 30.7) [published theorem; sketch mislocated (E1)]

* **Applicability.** WebCB fixes `λ` an ordered tuple of dominant (or antidominant) weights; for all-dominant labels the
  tensor order equals the red-strand order and Lusztig's coproduct is used (WebCB §Notation, read). `(Mλ_0, λ_1, …, λ_ℓ)`
  is covered, any `M`, any weight space. `T^λ` of WebCB is KIHRT's (WebCB Thm 5.3, "defined in [Webmerged]"). Finite
  simply-laced, characteristic 0, arbitrary `Q`: Cor. 8.10 (via Thm 7.8 and Lemma 8.9). **Applies.**
* **What is a complete theorem in WebCB.** (1) unique self-dual shift: Prop. 5.16 (complete, short). (3) mixedness = the
  orthodox basis is almost orthonormal: Thm 8.7 (proof complete modulo Prop. 8.6 = [WebwKLR 4.9] and Lemmas 1.15, 1.18),
  Cor. 8.10. Note: Prop. 8.6 + Lemma 1.18 already say that `T̃^λ_μ` itself is mixed in the self-dual normalisation, which
  would give Thm 30.1(d) without `r_M` (30 §8 mentions this).
* **What rests on Thm 7.4.** Only (2): "orthodox basis = Lusztig's tensor-product canonical basis". WebCB obtains it from
  Thm 8.7 (orthodox is canonical in the sense of Def. 1.7) + Thm 7.4 (Lusztig's basis is canonical in that sense) + Prop.
  1.10 (uniqueness). The proof of Thm 7.4 for case (3) has **two** sketched steps:
  (i) almost orthogonality: "proven for cases (1-2) in [26.3.1], and the same argument extends easily to (3)" — this one
  is genuinely easy (Lusztig's `b ≡ e mod v^{−1}ℒ`, pure tensors are almost orthonormal for the product of the forms
  `(,)_{0,λ_i}`, and Webster's form in case (3) is defined as that product twisted by `Ψ`);
  (ii) condition (II) — Lusztig's basis is unitriangular to Webster's **stringy** standard basis — via "`B_c ∈ E_i^{(n)}B_{c′}
  + Σ_{d<c}ℤ[q^{±1}]B_d` … explicit in `U^+` … and easily carries over to the more general cases (1-3)" plus an unproved
  claim about the lexicographic order. **This is the substantive sketch**; 30 (§0 caveat (i), §10) names only (i).
* **Bao–Wang Thm 2.12(1).** It *is* a statement about the categorical side (Webster's category, all labels highest weight,
  symmetric type: classes of projective indecomposables = canonical basis of BW Thm 2.9), so it states exactly the
  conclusion needed. But its proof is one sentence: "combining [We12 (v4)] Props 7.6, 7.7, Thm 8.8 with our Thm 2.9". All
  categorical content is Webster's; the step "orthodox `≡` pure tensor mod `q^{−1}`" that BW's uniqueness theorem needs is
  in WebCB only in the paragraph after Thm 8.7 (v5), again a sketch ("these are obviously positive …, and (II′)
  corresponds to the fact that only positive grading shifts of standards occur"). So BW 2.12(1) is a **second published
  statement**, not an **independent proof**; it does avoid the stringy-order sketch (ii).
* **Assessment.** Thm 30.7(2) is a published theorem (WebCB Compositio 151 (2015), Thm 0.1(b) with "agree with Lusztig's
  … by Theorem 7.4"; restated by BW, Amer. J. Math.), widely used, with sketched steps in both written proofs and no known
  problem. Citing it is legitimate for "modulo literature", provided the dependence is stated precisely (E1). A fixer who
  wants to shrink the reliance can bypass (ii): orthodox basis canonical (Thm 8.7, Prop. 7.5) + Lusztig's basis
  bar-invariant (Prop. 7.3) and almost orthonormal (step (i), needs the form part of Prop. 7.3(3)) ⇒ every Lusztig vector
  is `±` an orthodox vector (Thm 1.9, whose proof uses only (I) and (III)); the sign is `+` because orthodox vectors have
  `ℤ_{≥0}[q^{±1}]` coefficients on pure tensors of factor-orthodox vectors (Prop. 7.7) and factor-orthodox = Lusztig's
  `B(λ_i)` (VV 4.5 / Thm 8.5), while Lusztig's `b` has coefficient `1` on its leading pure tensor. This bypass is my
  suggestion, not checked in full.
* **Dependency map (not stated in 30; useful).** Thm 7.4 enters Thm 30.1(c) and, through it, Cor. 30.10(c),(e), Cor.
  30.11(a),(c), Remark (iii). It does **not** enter Thm 30.1(a),(b),(d) (for (d): define `P′` by Ψ-invariance of its
  class; `⊛` and `Ψ` agree on `K_0(T̃)` because both are antilinear and fix every `[T̃e(s)]`; mixedness from Thm 8.7 via
  Prop. 30.3(ii)), nor Cor. 30.8, nor Cor. 30.10(a),(b),(d) (the `k = 0` argument uses only Ψ-invariance of the `[P′_T]`,
  Lemma 30.9 and 27 Thm 27.1(I)(b)).

## 5. Question 5 — conventions; Remark 30.6′ [correct; verified numerically]

* **Shift and `q`.** KIHRT §Notation and WebCB Lemma 1.3 (read): `A(i)_n = A_{i+n}`, `[A(i)] = q[A]`-type, degrees
  lowered. Project: `P⟨h⟩` raises degrees. So `[P⟨h⟩] = q_W^{−h}[P]`, `q = q_W^{−1}`. KIHRT's and WebCB's `U_q` have
  Lusztig's relations and coproduct with `v ↦ q`, so `q_W = v` and `q = v^{−1}`. (30 §1.2 "derives" `q_W = v` from the
  shape of almost orthonormality; that is a consistency check, the identification itself is the presentation — E5,
  cosmetic.) My control C2 (`q = v`) fails, T4 (`q = v^{−1}`) passes.
* **Left/right modules.** KIHRT right modules `e(i,κ)T`, WebCB left modules; transport by any degree-preserving
  anti-automorphism fixing all `e(s)` (all of them induce the same duality on objects, because the induced antilinear
  maps on the split `K_0` agree on the spanning set `[Te(s)]`). Correct.
* **Order of red strands vs tensor factors; rule for the class of a state.** KIHRT §4.7 (`p^κ_i`: last strand red ⇒
  `⊗v_{λ_ℓ}` on the right; last strand black ⇒ `F_{i_n}` applied to everything) and WebCB before Thm 5.13 (`v^κ_I`, same
  rule) — the rule of 30 §1.3 and of 27 §10.1. Verified.
* **Graded `K_0` identification.** WebCB Thm 5.13 is ungraded (`q = 1`, explicit remark); for all-dominant labels the
  graded statement is KIHRT Thm 4.38, which 30 cites. Fine (E7, note only).
* **Which shift is self-dual.** Ψ-invariant class ⟺ `⊛`-self-dual (split `K_0`). Correct.
* **Remark 30.6′, first half — verified.** KIHRT (before Prop. 4.39) displays `(u⊗w)·F_i = uF_i⊗K_i^{−1}w + u⊗F_iw` and
  says `[F̃_i] ↦ ·F_i`, but also `p̃^{I}_∅ = F_{i_n}⋯F_{i_1}` and `q_N(u⊗w) = uv_{Nλ_0}⊗w`. Right multiplication gives
  `F_{i_1}⋯F_{i_n}`, and `u ↦ uv_{Nλ_0}` intertwines left, not right, multiplication with the action on `V(Nλ_0)`. The
  display is inconsistent with the rest of the proof; the consistent reading is the left-multiplication model.
  Numerically: control C1 (the stored basis mapped with the words of `B(∞)` reversed, i.e. the right-multiplication model)
  gives 5/34 resp. 18/143 canonical images, against 34/34 resp. 143/143 in the left model.
* **Remark 30.6′, second half — verified.** `κ` is defined as `q_M^{−1}∘η_M∘r^*`; `q_M` and Lemma 30.4 use only left
  multiplication; KIHRT Prop. 4.39 is used nowhere in §§3–6. The only indirect contact is Cor. 30.10's use of 27 Thm
  27.1(I)(b), whose Step 2 used KIHRT 4.39's (unproved) Euler-form limit; 30 replaces it by Prop. 30.3(ii) (correct,
  but should be written out — E6).
* **Match with 27 §5.1′.** `κ[T̃g_s⟨N_s⟩] = m_s` follows from `κ[T̃e(s)] = m^{full}_s`, `Ae_s ≅ P′_s ⊗ F_s` (26 §1.1) and
  torsion-freeness. Correct.

## 6. Question 6 — Corollaries 30.8–30.11, Lemma 30.9 [hold; one overstatement (E2)]

* **Cor. 30.8.** (a) is Thm 30.1(d). (b) The proof via WebCB eq. (star) is right: `L_T^⊛` is simple and
  `Hom(P′_T, L_T^⊛) ≠ 0` in degree 0 only, so `L_T^⊛ ≅ L_T`. This is property (S) of 24 §3.1 (which only asks
  `L_T^⊛ ≅ L_T⟨k_T⟩`), with `k_T = 0` in the canonical normalisation. **"(S) holds": yes.** (c) correct.
* **Lemma 30.9.** Correct: `Ψ_{V⊗V*}` commutes with `E_i`, the weight-0 `E`-invariants are a line, the coefficient at
  `v_ω⊗v′_{−ω}` is untouched by `Θ_{ν>0}` (its `U^−` part lowers the first factor), and `U^+_{ν>0}x_M = 0`. Confirmed
  numerically by T3/T4 (the coefficients are palindromic and match).
* **Cor. 30.10.** Linearity in the canonical normalisation (positivity of Cor. 30.8(a) twice + (CY) of 25 Cor. 25.7,
  shift-equivariant) is exactly the argument of 24 Prop. 24.19 (read; it uses nothing else). Palindromicity from 25 Thm
  25.6 (shift-equivariant), Thm 30.1(d) and Cor. 30.8(b): the index computation `h ↔ 2N−h` is right. The `k`-argument:
  `Ψ(κ[L_c]) = q^{−2N}κ[L_c]` from palindromicity, `Ψ(κ[L]) = q^{−2N}κ[L]` from 27.1(I)(b) + Lemma 30.9, hence
  `q^{−2k} = 1`. Correct, and it does not use Thm 7.4. (c), (e) follow. **"(F4) is no longer needed": yes**, for every
  statement made in the canonical normalisation (26 Thm 26.12(b), 27 Thm 27.1(I)(a) used (F4) only to move linearity
  from Webster's normalisation to the balanced one).
  **Overstatement (E2).** (a) proves `L^⊛ ≅ L` for `L` graded with the head of `Ae_{s_c}` in degree 0 (27's grading =
  the canonical one). 25's "`k = 0`" concerns `L` placed in degree 0 of **Webster's geometric** positive normalisation
  (25 §2.6: "With `L` in degree 0 of the positive normalisation of Theorem 24.2"). The two gradings agree iff Webster's
  offset at the cup's type is the self-dual one; Lemma 24.3 / Cor. 30.8(c) give this only up to a constant per connected
  component of the arrow quiver — i.e. it needs (F4) again, or the identification of Webster's geometric normalisation
  with the self-dual one (WebCB Prop. 8.6 says the Ext-algebra isomorphism intertwines `⊛` with Verdier duality; with
  self-dual IC sheaves this gives it — "expected, not proved" in 24 §3.1). Since every statement the project needs is
  now in the canonical normalisation, the repair is to phrase (a) precisely, not to prove more.
  *Simplification (optional):* `m_{s_c} = 1⊗v_{w_0ω}⊗v′_{ω*}` is a Ψ-invariant element of `S`, hence in `B_0`; by Thm
  30.1(c) `Ae_{s_c}` is indecomposable and self-dual, so `k = 0` at once — but this route uses Thm 7.4, the prover's does
  not; keep the prover's.
* **Cor. 30.11.** (a) the count `Σ_{λ,λ′}P(λ+λ′)` = `|S|` = `dim 𝕍_0` (matches 34, 143 in my runs); (b), (c) correct.
  Remark (iii) (whole states ⟺ `m_s ∈ B_0`) correct.

## 7. Question 7 — independent numerical test (`checks/R30_cyclo.py`) [all tests pass; all controls fail]

**Design (could fail if the conventions were wrong).** Plain python3, exact Laurent-polynomial arithmetic, nothing
imported from 27's code or from `klrw`. For type A every fundamental module is minuscule; `V(BIG)` (`BIG = Mλ_0`) is
realised as the submodule generated by the product of highest weight vectors inside `T = ⊗_i V(ω_i)^{⊗BIG_i}` (the unique
copy of the top weight, spanned by part of the canonical basis of `T`, Lusztig 27.1.7–27.1.8), and
`W = T ⊗ V(ω) ⊗ V(ω*)`. Lusztig's `Ψ` on `W` is computed from its two characterising properties only (`Ψ(ux) = ūΨ(x)`,
`Ψ(x⊗v_top) = Ψ(x)⊗v_top`) by the exact recursion `y⊗F_iw′ = F_i(y⊗w′) − v^{−⟨i,wt w′⟩}(F_iy)⊗w′` — a different algorithm
from both 27's (`A = MM̄^{−1}` in `𝕍`) and R27's (`Θ` in `𝕍`), and on the cyclotomic side. Not built in, and checked:
independence of the choice of `i` (well-definedness), `Ψ² = 1`, `ΨE_i = E_iΨ`, unitriangularity. Lusztig's canonical basis
of the weight space by the triangular solve (`b_e ∈ e + v^{−1}ℤ[v^{−1}]`-span, `Ψ(b) = b`). By associativity (27.3.6) the
canonical basis of `V(BIG)⊗V(ω)⊗V(ω*)` is the subset of it lying in that submodule.

Tests: **T1** the stored basis `27_data/cb_CASE.json.gz` (its `B(∞)` words and matrix `P` used as data) maps under
`q_M(y⊗w) = y^−v_BIG⊗w` to canonical basis elements of `W`, injectively, and exactly `dim 𝕍_0` canonical basis elements of
`W` lie in `q_M(𝕍_0)` (rank test mod `2^31−1`). **T2** for each type of the stored minimal resolution
`26_data/kosz26_CASE.json` (type, `h`, state of every summand; data only), the state vector `p_{s′}` of `(BIG | s_T)` with
divided powers — the class of `r_M P′_T` — is a single canonical basis element; distinct types give distinct elements.
**T3** `Σ_{summands}(−q)^h p_{s′_T} = v_BIG ⊗ x`, `x` the invariant vector solved here from `Δ(E_i)x = 0` (normalised at
`v_{w_0ω}⊗v′_{ω*}`, which is `(−q)^N·(30's x)`). **T4** the coefficient of the type's canonical element in `v_BIG⊗x` equals
`E_T(−q) = Σ_h m_T(h)(−q)^h`, `m_T(h)` counted from the stored resolution.

| run (log in `checks/R30_logs/`) | dim `W`-weight space | T1 | T2 | T3 | T4 | controls |
|---|---|---|---|---|---|---|
| sl_4 ω_2, `BIG = ν = (1,2,1)` (threshold), `cyclo_A3_w2_big121.log` | 83 | 34/34, rank 34, 34 inside | 34/34 distinct | ✓ | 34/34 | C1: 5/34; C2: 0/34 |
| sl_4 ω_2, `BIG = 2ρ`, `cyclo_A3_w2_big222.log` | 168 | 34/34 | 34/34 | ✓ | 34/34 | C1, C2 fail |
| sl_5 ω_2, `BIG = ν = (1,2,2,1)`, `cyclo_A4_w2_big1221.log` (50 s) | 862 | 143/143, rank 143, 143 inside | 143/143 distinct | ✓ | 143/143 | C1: 18/143; C2: 0/143 |
| control: sl_4 ω_2, `BIG = ρ` (below Lemma 30.4's threshold), `cyclo_A3_w2_big111_below_threshold.log` | 49 | 33/34, rank 33 | 33/34 | ✓ | 33/34 | — |
| control: opposite coproduct, `cyclo_A3_w2_big121_opposite_coproduct_control.log` | 83 | no canonical basis exists (bar-invariant triangular solve impossible; `Ψ² ≠ 1` on 16/83) | | | | |

Built-in checks passed in every non-control run (choice-independence 6/6, 78/78; `Ψ² = 1`; `ΨE_i = E_iΨ` 249 resp. 1600
checks; triangularity 0 violations; `Ψ(b) = b` for every element). Terms by `h` read from the stored resolutions:
`1,6,10,24,18,24,10,6,1` and `1,10,21,57,77,129,102,129,77,57,21,10,1`.

*What this shows.* In sl_4 ω_2 and sl_5 ω_2: (1) 27's computed basis of `𝕍_0` is `q_M^{−1}` of Lusztig's canonical basis of
the cyclotomic `V(Mλ_0)⊗V(ω)⊗V(ω*)` (Prop. 30.6(b),(d)); (2) the classes of 26's KLRW types, pushed to the cyclotomic
algebra, are exactly that canonical basis (the conclusion of Thm 30.1(c) through `r_M`); (3) Cor. 30.10(c) holds type by
type against the stored resolutions; (4) the conventions matter and are the right ones (C1, C2, opposite coproduct), and
Lemma 30.4's hypothesis is needed (`BIG = ρ`). *Limits:* no case with complements (sl_6 ω_3, D_5 ω_5 — the recursion needs
minuscule factors and pure Python is too slow there), no D type, the categorical step (Prop. 30.2–30.3) is not tested
numerically (only by reading, §§1–2). *Process note:* my first run (log `cyclo_A3_w2_big121_v1_wrong_normalisation.log`)
failed T3/T4 for every type by exactly the factor `(−q)^N` — my script multiplied the bottom-normalised `x` by `(−q)^N` a
second time; corrected and documented in the script's docstring.

---

## 8. Verdict

**Theorem 30.1 is a theorem modulo the cited literature**, with the write-up repairs E1–E8 below (none changes an argument).
The cited statements it actually uses:

| statement | read by me? | published theorem with complete proof? |
|---|---|---|
| KIHRT Def. 4.3–4.7, Prop. 4.16 (basis of `T̃`) | yes (v3 TeX) | yes (Memoirs AMS 2017; proof via Rouquier's faithful polynomial representation, read) |
| KIHRT Lemma 4.37, Thm 4.38 (`K_0(T^λ) ≅ V^ℤ_λ`, graded) | yes | yes (complete proof in the TeX) |
| WebCB Prop. 5.16 (unique self-dual shift) | yes | yes (complete, short) |
| WebCB Thm 8.7 / Cor. 8.10 (orthodox basis almost orthonormal = mixed; finite ADE, char 0, any `Q`) | yes | yes, modulo WebwKLR 4.9 (Prop. 8.6; not read by me) and VV |
| WebCB Prop. 7.3 (orthodox bar involution and form = Lusztig's) | yes | yes (case (3): short proof; form part by citation of [Webmerged 2.30]) |
| WebCB Thm 7.4 (Lusztig's basis canonical in Webster's sense) + Prop. 1.10 | yes | **published, proof of case (3) sketched in two places** (§4) |
| Bao–Wang Thm 2.9 (tensor-product canonical basis; Lusztig 27.3.2 iterated) | yes | yes (proof "the standard proof of 27.3.2 goes through", after their Prop. 2.4/2.6) |
| Bao–Wang Thm 2.12(1) | yes | published; one-sentence proof from WebCB (not independent) |
| Lusztig 3.5 (presentation of `V(λ)`), 14.4.11, 4.1.2, 24.1.2, 27.3.1, 27.3.6 | restatements only (Fang–He §1, Bao–Wang §2, read) | standard, in Lusztig's book (not available to me or the prover) |
| WebwKLR 4.9, VV 4.5 | no | published (used inside WebCB) |

**Cor. 30.10 is a theorem modulo the same literature and the project's refereed results** (25 Thm 25.6 and Cor. 25.7
(CY), 24 Prop. 24.19's argument, 27 Thm 27.1(I)(b), 21 Remark 1.2), with (a), (b), (d) independent of WebCB Thm 7.4 and
(c), (e) dependent on it; repair E2 for the sentence about 25's `k`. My computation confirms (c) type by type in sl_4 ω_2
and sl_5 ω_2 with an independent cyclotomic canonical-basis code.

## 9. Errors, ranked (place → repair)

1. **E1 (moderate; sourcing).** §0 caveat (i), §2 table, Thm 30.7 "How the sources give it", §10: the sketch in WebCB Thm
   7.4 is located in the almost-orthogonality sentence, which is the easy part; the substantive sketch is condition (II)
   relative to the stringy standard basis ("easily carries over to the more general cases (1-3)" and the lexicographic-
   order claim). Bao–Wang Thm 2.12(1) is described as reaching the conclusion "by a different combination"; it is a
   one-sentence proof resting on WebCB's categorical statements (and implicitly on WebCB's sketched (II′) paragraph after
   Thm 8.7), so it is a second statement, not an independent proof. → State this precisely; add the dependency map of §4
   (only Thm 30.1(c), Cor. 30.10(c),(e), Cor. 30.11(a),(c) use Thm 7.4). Optionally add the bypass of §4 (Thm 1.9 + Prop.
   7.7 + VV 4.5), labelled as the fixer's argument.
2. **E2 (minor–moderate; overstatement).** Cor. 30.10(a), "so 25's normalisation `k = 0` … is proved": proved is
   `L^⊛ ≅ L` for `L` with the head of `Ae_{s_c}` in degree 0 (canonical normalisation). 25's `k` refers to Webster's geometric
   normalisation; equality of the two at the cup's type needs (F4) or WebCB Prop. 8.6 + Verdier self-duality. → Rephrase
   ("`L`, graded as in 27 §5.1′, is `⊛`-self-dual; this is 25's `k = 0` once Webster's normalisation is identified with
   the canonical one, which [cite or leave open]").
3. **E3 (minor; missing line).** Prop. 30.3(i): add why `K_0` is free on indecomposables up to shift (`P ≇ P⟨k⟩` for
   `k ≠ 0`, from boundedness below of `gAg`).
4. **E4 (minor; citation).** §1.4 and Lemma 30.5(c): Fang–He Lemma 3.1 covers `M_ζ ⊗ Λ_λ` only; for several factors the
   formula `Ψ = Θ∘(‾⊗Ψ_{V(λ_1)⊗⋯})` is proved by 30's own transport argument (q_M + 27.3.6). Say so.
5. **E5 (cosmetic).** §1.2: `q_W = v` follows from the identical presentations of `U_q` and the `ℤ[q^{±1}]`-linearity of
   `η` with `q` = shift `(1)`; the almost-orthonormality remark is a consistency check.
6. **E6 (minor; spell out).** Cor. 30.10's use of 27 Thm 27.1(I)(b): write the one paragraph showing that 27's Step 2
   needs exactly (α) the Euler form of `T̃` on projectives is the coefficientwise limit of the cyclotomic Euler forms
   (Prop. 30.3(ii) + KIHRT Lemma 4.36 + `q_M(m_s) = p_{s′}`) and (β) non-degeneracy of that form on `𝕍_0` (Gram matrix of
   `B_0` in `I + qℤ[[q]]` by Thm 30.1(d)); currently only "whose Euler-form transfer is Prop. 30.3(ii)".
7. **E7 (note).** Thm 30.7: WebCB Thm 5.13 is the ungraded `K_0` statement; the graded one used is KIHRT Thm 4.38 (cited).
   Say that the orthodox basis is read through KIHRT 4.38.
8. **E8 (note; robustness).** Thm 30.1(d) can be stated and proved without Thm 30.1(c) (define `P′` by Ψ-invariance;
   self-duality from `⊛ = Ψ` on `K_0`; mixedness from Thm 8.7 via Prop. 30.3(ii)); and WebCB Prop. 8.6 + Lemma 1.18 give it
   directly. Worth recording, since the project's linearity results then do not depend on Thm 7.4.

No error found in: Prop. 30.2 (all inequalities and conventions), Prop. 30.3 (apart from E3), Lemma 30.4, Lemma
30.5(a)(b), Prop. 30.6, Thm 30.1(b),(c),(d) arguments, Lemma 30.9, Cor. 30.8, Cor. 30.11, the theorem numbers cited from
KIHRT v3 and WebCB v5 (all re-derived from the TeX counters), the description of KIHRT's Prop. 4.39 proof.

## 10. Repair list (for a fixer; in order)

1. E1: rewrite §0 caveat (i), the §2 row for WebCB, Thm 30.7's "How the sources give it" and §10: name both sketched
   steps of Thm 7.4 (almost orthogonality — easy, give the 3-line argument; condition (II) w.r.t. stringy sequences — the
   real sketch); describe BW 2.12(1) as a second statement with a one-sentence proof relying on WebCB; insert the
   dependency map (which results use Thm 7.4). Optional: the bypass of §4 as a labelled lemma.
2. E2: rephrase Cor. 30.10(a)'s parenthetical; do not claim 25's `k = 0` in Webster's normalisation without the extra input.
3. E3: one sentence in the proof of Prop. 30.3(i).
4. E4, E5, E7: adjust citations/wording.
5. E6: one paragraph in Cor. 30.10's proof on what 27.1(I)(b) needs and where it now comes from.
6. E8: optionally restate Thm 30.1(d) independently of (c).
7. Status section: add "checked independently by R30 in the cyclotomic model (sl_4 ω_2, sl_5 ω_2): `checks/R30_cyclo.py`".

## 11. What I verified independently, and what I could not check

* **Read in the source (TeX):** every KIHRT and WebCB statement in the table of §8, BW in full, Fang–He §1 and Lemma 3.1.
  Theorem numbers recomputed by my own counter (`\excise` removed for WebCB). KIHRT's `merged.aux` in WebCB's tarball is
  dated 2016 (later than v3); my counter on the v3 TeX agrees with it for all numbers used.
* **By hand:** Prop. 30.2 (all inequalities; sharpness for one strand), Prop. 30.3, Lemma 30.4–Prop. 30.6, the `k = 0`
  computation, the palindromicity index computation, Lemma 30.9, Remark 30.6′.
* **By computation (own code):** §7.
* **Not checked:** Lusztig's book (restatements only, as for the prover); WebwKLR 4.9 and VV 4.5 (inputs of WebCB Thm 8.7);
  the published (Compositio) numbering of WebCB; the project-internal 21 Remark 1.2 (identification `A ≅ T̃`), 25 and 27
  beyond the statements cited (refereed elsewhere); cases with complements and type D numerically.
