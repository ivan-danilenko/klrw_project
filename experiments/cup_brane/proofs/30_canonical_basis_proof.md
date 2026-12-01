# 30 — The indecomposable projectives of `T̃^{(ω,ω*)}` are Lusztig's canonical basis (Conjecture 27.1(II))

## RESUME NOTES (keep at the top; saved after every finished step)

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
  published statement of the same cyclotomic input, Bao–Wang (arXiv:1403.0039) Thm 2.9 and Thm 2.12(1);
* **not read in the source** (Lusztig's book was not accessible): four standard facts of Lusztig, *Introduction to quantum
  groups* — 14.4.11 (canonical basis of `V(λ)` = non-zero `b^-v_λ`), the presentation `V(λ) = M(λ)/ΣU^-F_i^{⟨i,λ⟩+1}v_λ`, 4.1.2 /
  24.1.2 (shape and intertwining property of `Θ`), 27.3.2 / 27.3.6 (tensor-product canonical basis, associativity) — each read
  as restated, with Lusztig's numbers, in Fang–He (arXiv:2510.12154v2, §1 "Preliminary"; their Thm 1.4 restates Bao–Wang 2.7) or Bao–Wang (§2).

Two caveats on the cited literature, stated so that nothing is hidden: (i) WebCB's proof of Thm 7.4 (Lusztig's basis is
"canonical" in Webster's sense) is, for tensor products of several highest weight modules, the sentence "the same argument
extends easily to (3)"; Bao–Wang's Thm 2.12(1) states the conclusion we need (projectives = Lusztig-type canonical basis)
by a different combination (WebCB Props 7.6–7.7 and Thm 8.8 of the version they read, with their Thm 2.9) and is likewise
a one-paragraph argument. (ii) The project's algebra is identified with KIHRT's `T̃` by the rescaling of 21 Remark 1.2 /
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
| Bao–Wang, *Canonical bases in tensor products revisited*, arXiv:1403.0039 (Amer. J. Math. 138 (2016)) | Thm 2.7, **Thm 2.9** (existence, uniqueness, unitriangularity of tensor-product canonical bases, Lusztig's conventions), associativity paragraph of §2.3, **Thm 2.12(1)** (symmetric type, labels dominant: classes of indecomposable projectives of Webster's category = canonical basis of Thm 2.9) | read, TeX |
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
primitive idempotents; `r(Ag) = A′φ(g)`. If `x, y` exhibit `Ag⟨a⟩ ≅ Ag′⟨b⟩`, then `φ(x), φ(y)` exhibit `r` of it. Conversely, given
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
KIHRT Thm 4.38; independently Bao–Wang Thm 2.12(1)].** Let `g` be simply-laced of finite type, `λ′ = (λ′_1, …, λ′_k)` dominant,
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
coincides with the canonical basis of Thm 2.9", symmetric type). (3): "canonical" in Def. 8.1 means `⟨o_Q, o_{Q′}⟩ ∈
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
(c) Let `P` be indecomposable. `rP` is indecomposable (Prop. 30.3(i)); by Thm 30.7(1)–(2) there is a unique `k` with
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

## 7. Consequences

**Corollary 30.8 (positivity and self-duality in the canonical normalisation) [proved, from Thm 30.1].** In the setting of
Thm 30.1, with `P′_T` the indecomposables normalised by `κ[P′_T] ∈ B_μ`:
(a) the basic algebra `B := End(⊕_T P′_T)^{op}` is non-negatively graded with `B_0 = Π_T κ`; `dim_q Hom(P′_T, P′_U) ∈ δ_{TU} + qℕ[[q]]`
(this is 26's (F1), now a theorem for every family of indecomposables in this normalisation);
(b) every simple `L_T` (head of `P′_T`, in degree 0) is `⊛`-self-dual: `L_T^⊛ ≅ L_T` — property (S) of 24 §3.1, with all `k_T = 0`;
(c) the arrows of `B` are symmetric (`B_1(T,U) ≅ B_1(U,T)` via `⊛`), so by 24 Lemma 24.3 Webster's geometric positive
normalisation (24 Thm 24.2) differs from this one by a constant on each connected component of the arrow quiver.
*Proof.* (a) is Thm 30.1(d). (b) For f.g. graded projective `P` and finite-dimensional `X`, `Hom(P^⊛, X) ≅ Hom(P, X^⊛)^*` (WebCB eq.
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
`Ae_{s_c}` with `e_{s_c}` in degree 0; 26 (F3)); `P′_T` the indecomposable graded projectives normalised by `κ[P′_T] = b_T ∈ B_0`
(equivalently `⊛`-self-dual), `L_T` the head of `P′_T` in degree 0; `x` as in Lemma 30.9, `q = v^{−1}`.
*Conclusions:*
(a) `L` is the head of its projective cover `P′_c` **in degree 0**, and `L^⊛ ≅ L` (so 25's normalisation `k = 0` — "computed, not
proved" in 25 §2.6 — is proved);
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
degrees `2N − h`; its terms are `⊕ (P′_T)^⊛⟨−h⟩^{m_T(h)} = ⊕ P′_T⟨−h⟩^{m_T(h)}` (Thm 30.1(d)); with `L_c^⊛ ≅ L_c` (Cor. 30.8(b)) and
uniqueness of minimal resolutions, `m_T(h) = m_T(2N−h)`. Euler characteristic in `K_0`: `[L_c] = Σ_T E_T(−q)[P′_T]`,
`E_T(t) := Σ_h m_T(h)t^h`, hence `κ[L_c] = Σ_T E_T(−q)b_T` and, by palindromicity, `Ψ(κ[L_c]) = q^{−2N}κ[L_c]`.
On the other hand 27 Thm 27.1(I)(b) (whose map is `κ`, §6(b), and whose Euler-form transfer is Prop. 30.3(ii)) gives
`κ[L] = (−q)^N x`, so by Lemma 30.9 `Ψ(κ[L]) = (−q^{−1})^N x = q^{−2N}κ[L]`. Since `κ[L] = q^kκ[L_c]` and `Ψ` is antilinear,
`Ψ(κ[L]) = q^{−k}q^{−2N}κ[L_c] = q^{−2k}q^{−2N}κ[L]`; so `k = 0`. This is (a); then (b), (d) are the statements for `L_c = L`, (c)
is `Σ_T E_T(−q)b_T = (−q)^N x` read coefficientwise, and (e) is (c) with `x = Σ_λ (−v)^{ht(ω−λ)}P_λ` (27 §5.1′). ∎

**Corollary 30.11 (the types) [proved, from Thm 30.1].** For every minuscule pair: (a) the types (indecomposable graded
projectives of the weight-0 block up to shift) are in canonical bijection with `B_0`, hence with
`S = {b ⊗ v_λ ⊗ v′_{λ′} : b ∈ B(∞)_{λ+λ′}}` via `T ↦` the leading pure tensor of `b_T` (the unique `e ∈ S` with `b_T − e ∈ v^{−1}ℒ`); in
particular `#types = Σ_{λ,λ′} P(λ+λ′)`; (b) the set of types and the classes `[P′_T]` do not depend on the field of characteristic 0
or on the non-zero parameters; (c) **"the indecomposable projectives are known": `P′_T` is the unique indecomposable summand (up
to shift) of the projectives `Ae_s` whose class is `b_T`**, and `b_T` is computable from Lusztig's definition alone.

*Remarks on fronts 26 and 27 (consequences, not used above).* (i) 26 Thm 26.12(a)–(c) used (F1) (computed positivity) and,
for (b), the connectivity (F4) of the arrow quiver (computed). For any complete family of indecomposables in the canonical
normalisation, (F1) is now Cor. 30.8(a) and (b) holds **without (F4)** (Cor. 30.10(b)); for 26's whole-state families
(`[P′_s] = m_s`, Ψ-invariant) the balanced normalisation is the canonical one. (ii) 27 Thm 27.1(I)(a) as written also used
(F4); Cor. 30.10 removes it. (iii) 27 §9 ("whole states = tight monomials", "complements = non-monomial elements") follows
in general: `m_s` is the class of `Ag_s⟨N_s⟩`; it is in `B_0` iff that projective is indecomposable (Thm 30.1(c): classes of indecomposables form a basis, and a
decomposition would write `m_s` as a sum of ≥ 2 terms `q^k b`), i.e. iff `Ag_s` is indecomposable (26's whole states, 26 §1.2).

## 8. The route of 27 §11.2, step by step

| step | status before | status now |
|---|---|---|
| (1) `r_N` full, faithful in bounded degree | [lit, read] — but KIHRT asserts it without proof | **proved** (Prop. 30.2), explicit bound `d < 2(Mm_0 − n(n−1))`; `r_M` is extension of scalars along a surjective algebra map |
| (2) `r_N P′_T` indecomposable, pairwise non-isomorphic, self-dual | indecomposability via positivity; duality unchecked | **proved** (Prop. 30.3): needs only injectivity in degree 0 (no positivity); duality compatibility proved (30.3(iii)) but **not needed** — the normalisation is characterised by Ψ-invariance of the class |
| (3) WebCB Thm 8.7 | [lit, R27] | **read**; the needed form is Cor. 8.10 + Thm 7.4 + Prop. 1.10 + Prop. 7.3 (Thm 8.7 alone says "canonical in Webster's sense"); independently Bao–Wang Thm 2.12(1). Order of red strands arbitrary, labels dominant: covered |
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
  Bao–Wang Thm 2.12(1)). **Conjecture 27.1(II) is proved.**
* Cor. 30.8, Lemma 30.9, Cor. 30.10, Cor. 30.11 — given in addition 25 Thm 25.6, Cor. 25.7, 24 Prop. 24.19's argument, 27
  Thm 27.1(I)(b).

**Not read in the source:** Lusztig's book (3.1.4, 3.5, 4.1.2, 14.4.6, 14.4.11, 24.1.2, 27.3.1–27.3.6) — used as restated, with
Lusztig's numbering, in Fang–He §1 and Bao–Wang §2 (read). WebCB's proof of Thm 7.4 for case (3) is a sketch in the source;
Bao–Wang Thm 2.12(1) is a second published statement of the conclusion used.

**Computed:** §9 (S1). Earlier computations now become checks of a theorem: 27 §10 (seven cases, 26's classes = `B_0`), 27
§10.4–10.6 (Ext = coefficients of `x`), R27 (`Θ`-form of `Ψ` fixes `m_s`).

**What this does not give:** which coefficients `[b_T](x)` are non-zero (i.e. which types occur in the resolution), closed
forms for them, or the thresholds' numbers without a canonical-basis computation (27 §0 "Thresholds": still as costly as
computing `B_0`); the readings of `d_{J,T}` as Ext of standard modules / hyperbolic stalks (27 Observation 27.1″).

**Failed attempts:** none. (Avoided: KIHRT's display of the right action, Remark 30.6′; a route through almost-orthonormality
of `B_0` for the Euler form of `T̃` — not needed.)
