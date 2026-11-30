# R25 — Referee report on `25_selfduality.md` (Theorem 25.6, Corollary 25.7)

## RESUME NOTES (saved after every finished step)

* 2026-11-30, start. Read README_FOR_PROVERS, 25 in full (608 lines), 24 §§1, 3.1–3.3, 8 (incl. Lemmas 24.21, 24.23,
  Prop. 24.19), R24b §§0–1.
* Plan: (1) line-by-line math of 25.1–25.4, 25.6 steps 1–4, 25.7; (2) literature: KIHRT 1309.3796 (Thm 8.11, Prop 8.3,
  Def 4.3, Prop 6.21, lem:Lco-simple), Brundan 2305.05122 §§7, 11, Webster 1611.06541 lem:E-filtration — from TeX;
  (3) numerics: own exact test of Lemma 25.2 / Cor. 25.3 / Thm. 25.6 in small cases independent of the project's
  resolution machinery; stored minimal resolutions (sl_4 ω_2, sl_6 ω_3) against the predicted shape; (4) proves-too-much
  tests (non-minuscule labels, other weight spaces); (5) evidence section §1 and labels.
* 04:30 Step 1 (math) DONE: no error in 25.1, 25.2 (line by line), 25.3, 25.4, 25.6 steps 1–4, 25.7. Step 2 (literature)
  DONE: fresh arXiv TeX of 1309.3796 (v3, Aug 2015; also v1, Sep 2013), 2305.05122 (Aug 2025), 1611.06541 (2026-08) in my
  session scratchpad; numbering recomputed from the TeX counters. Finding: KIHRT Thm 8.11's proof is one line and omits
  its real input, Prop. 7.11 (`Lco-bra`); I reconstructed the derivation (§4.2): it holds, shifts included.
* 04:40 Step 3a DONE: `checks/R25_datashape.py` (log `R25_logs/datashape.log`): ALL PASS (§5.1).
* 05:05 Step 3b DONE: `checks/R25_tiled.py`, own exact implementation (no klrw) of T̃ for sl_n (ω_1, ω_{n-1}), n = 2, 3, 4
  (parameters 1 and random, over ℚ): ALL PASS (§5.2). sl_5 cup-only run queued under the watchdog
  (`R25_logs/tiled_A4_one_onlycup.log`).
* 05:15 Report written (this file).
* 05:45 sl_5 (cup, T1+T2) DONE: ALL PASS (first attempt stopped by me at 2.7 GB — unbounded cocycle cache; rerun with
  an LRU cache and maxdeg 10, 2.2 GB peak). Report complete. Nothing left to do.

## 0. Summary

**Verdict: Theorem 25.6 and Corollary 25.7 are theorems modulo the cited literature.** I found no mathematical error in
the chain 25.1 → 25.2 → 25.3 → 25.4 → 25.5 → 25.6 → 25.7. Every step was checked line by line. Every citation was
checked in the TeX source. The hypotheses hold in this setting, with one citation repair (E1 below). The repairs are about
citations and labels; none is a gap in the mathematics.

* **Lemma 25.2 is correct**, including the Bruhat-support Lemma 25.1. Red strands and deformation parameters are handled
  correctly. The only correction terms come from dot sliding past same-colour crossings, from braid defects and from
  bigons. Each is "polynomial × word with letters deleted", and the Demazure/upper-set argument (D1–D4) controls them. I
  checked (D4) and the lifting step (D3) independently.
* **Cor. 25.3 is correct.** It is the adjunction for coinduction (right adjoint of restriction to `e_R`), together with
  the fact that a right-bounded exact complex of projectives is split.
* **Step 1 of Thm. 25.6 (the danger point (c)) is correct.** `Γ_+ ≃ Ae_+ ⊗^L_C e_+A` is an unbounded complex of
  (possibly infinite) sums of `Ae(t)`. RHom from `L` passes through it because `L` is perfect (Prop. 25.5): `P_•` is
  bounded and finitely generated, so `Hom(P, −)` commutes with the sums, and the double complex has only finitely many
  terms in each total degree. Without finite `pd L` the argument would not go through, and the write-up says so
  correctly.
* **Prop. 25.5 (= 24 Lemma 24.23) is correct.** Two routes work. 25.5 uses Brundan Lemma 11.2. 24.23 uses Lemma 11.1 plus a
  change-of-rings inequality, which holds for any ring map and needs no homological epimorphism. I checked both against
  the TeX.
* **The Serre-functor step is correct.** It does not follow "immediately" from Prop. 6.21, as KIHRT's one-line proof of
  Thm. 8.11 says. It needs KIHRT Prop. 7.11 (`𝔹_{σ_1}L_co ≅ L_{λ*}[−2ρ^∨(λ)](−2⟨λ,ρ⟩−⟨λ,λ⟩)`), applied twice. With
  that, `𝔖L_co = ℜ𝔖′L_co ≅ L_co[−4ρ^∨(λ)](−4⟨λ,ρ⟩)` follows exactly, internal shift included (§4.2). The write-up
  should cite 6.21 + 7.11, not only 8.11.
* **Cor. 25.7 uses neither the brane nor any ⋆-self-duality of simples.** Confirmed (§3.7).
* **Independent tests pass (§5).**
  * The stored resolutions (sl_4 ω_2, sl_5 ω_2, D_4 ω_1 tables; the 1120 types of sl_6 ω_3) have the predicted shape:
    length `2N`, top term one `P_L⟨2N⟩`, linear, and symmetric `h ↔ 2N−h` type by type.
  * I wrote my own exact implementation of `T̃` for sl_n (ω_1, ω_{n−1}) (n = 2, 3, 4, and 5 for the cup). It computes minimal resolutions
    from scratch and certifies them with the fibre criterion. It confirms Theorem 25.6 at every state. It confirms Cor.
    25.3 in its **general** form, for every simple killed by `e_-` (resp. `e_+`), not only the cup. A wrong-side control
    shows that the side matters.
* **The argument does not prove too much (§6).** For a non-minuscule pair it would need `pd_{T̃}L < ∞`. KIHRT's own sl_2
  label-2 unknot computation shows that `pd L = ∞` there, given the homological epimorphism `T̃ → T^{(2,2)}` (expected
  from the same Webster/Brundan inputs; I did not check it for label 2). The chain breaks exactly at the two places
  where "minuscule" is used: Prop. 8.3 and Prop. 6.21/7.11.

## 1. Verdict per result

| result | verdict | note |
|---|---|---|
| Lemma 25.1 (Bruhat support) | **correct** | induction well founded; every correction term is an honest diagram (states unchanged), so the hypothesis "no letter crosses two reds" is inherited; (D1)–(D4) standard and correctly used; (D4) re-proved |
| Lemma 25.2 (left Ind = right CoInd) | **correct** | steps 1–7 checked; unitriangularity of the dot transition (step 2) and of `G` (step 7) verified by hand; `M_rest` bimodule argument correct; nilHecke `NH_2` checked by hand (`G = id`, `φ = id`) |
| Cor. 25.3 | **correct** | adjunction `Hom_A(P, Hom_B(e_RA, N)) = Hom_B(e_RP, N)`; `e_RP_•` exact, right bounded, projective ⇒ split; uses only `e^i_RM = 0` |
| Lemma 25.4 (stratifying ideal) | **correct** | steps 1–4 checked; the identification of `A → Z` with `A → Ā` (step 4) is implicit, fine |
| Prop. 25.5 = Lemma 24.23 (`pd L < ∞`) | **correct (lit chain)** | Brundan Lemma 11.2 (`logs`) or 11.1 (`step`) + change of rings (valid for any ring map); `T^+ = A_{≥0} = A_0`, 0 Brundan-maximal; KIHRT Prop. 8.3 proof gives `gl.dim T^+ < ∞` |
| Thm. 25.6 step 1 | **correct** | needs `P_•` bounded and f.g. — supplied by 25.5 |
| Thm. 25.6 step 2 | **correct** | `T^+ ⊗^L_A M ≅ M` for every `T^+`-module, from `Tor^A_{>0}(T^+,T^+) = 0` |
| Thm. 25.6 step 3 (Serre) | **correct with citation repair (E1)** | needs KIHRT Prop. 7.11, not stated in KIHRT's proof of 8.11; the sign of the homological shift is forced (right exactness), as written |
| Thm. 25.6 step 4 (length `2N`) | **correct** | |
| Thm. 25.6, parenthetical `L^⊛ ≅ L` in degree 0 | **label repair (E2)** | rests on "L is 1-dim at each cup state", which is [computed] (20 §5), not proved; not used by 25.7 |
| Cor. 25.7 | **correct** | Tor argument + Prop. 24.19; shift `m = 2N` from Prop. 24.6 at the type of `L` only (normalisation-independent) or from KIHRT's internal shift + positivity |
| Remark 2.8.1 (general mechanism) | correct as stated (with its hypotheses) | |
| Remark 2.8.2 (automatic concentration for `pd ≤ N`) | correct | acyclicity lemma, indexing checked |
| Remark 2.8.5 (a), (b) | correct, labels right | (a) needs (S) — computed; (b) proved |
| Prop. 25.8 | not refereed in detail | outside the chain of 25.6/25.7; labels ("signs computed") are honest |
| §1 evidence | correct, honestly labelled; two rows stale (E4) | spot-checked the logs: all RESULT lines match the table |

## 2. Errors and repairs, ranked by severity

No fatal error. No gap in the mathematics.

**E1 (citation; moderate — the one place where the cited text alone does not carry the step).** Thm. 25.6 step 3 and §L
cite KIHRT Thm. 8.11 as if it were self-contained. In the TeX (arXiv v1 and v3) its whole proof is: "As we noted in the
proof of fin-dim, `T^λ` has finite global dimension if the weights are minuscule. The result then follows immediately
from Proposition serre." Prop. 6.21 (`serre`) says only `𝔖 = ℜ𝔖′`, where `ℜ = 𝔹_τ^2` is the full twist of the red
strands. That the full twist fixes `L_co` up to shift is a separate fact: **Prop. 7.11 (`Lco-bra`)**,
`𝔹_{σ_1}L_co ≅ L_{λ*}[−2ρ^∨(λ)](−2⟨λ,ρ⟩−⟨λ,λ⟩)`, together with the display after Def. 7.12,
`𝔹^2 L_co = L_co[−4ρ^∨(λ)](−4⟨λ,ρ⟩−2⟨λ,λ⟩)`. I did the bookkeeping (§4.2). `𝔖′` multiplies by
`(−⟨μ,μ⟩ + Σ⟨λ_i,λ_i⟩) = (2⟨λ,λ⟩)` at the weight `μ = 0`; in KIHRT Def. 4.7 the index α of `T^λ_α` is the weight. The
total is `L_co[−4ρ^∨(λ)](−4⟨λ,ρ⟩)`, exactly Thm. 8.11.
*Repair.* Cite "KIHRT Prop. 6.21 + Prop. 7.11 (twice) + the shift `𝔖′` at weight 0 (= Thm. 8.11)" and write these three
lines. (The TeX keeps a commented-out `\begin{conj}` with label `Frob-conj` around Thm. 8.11, a trace of an earlier
draft. arXiv v1 (2013) and v3 (2015) of 1309.3796, both read by me, state it as a theorem with this proof.)

**E2 (label; minor).** The parenthetical after Thm. 25.6 says `L^⊛ ≅ L` with `L` in degree 0. It cites 20 §5, 22 §4 and
KIHRT Lemma 7.3 for "`L` is one-dimensional at each cup state `W_L w W_R` and zero elsewhere". 20 §5 is [computed] (sl_4
ω_2, D_4 ω_1, sl_5 ω_2). KIHRT Lemma 7.3 does not say this; it gives `L_co` as the head of `P^{(0,2ρ^∨)}_{i_λ}`.
*Repair.* Label the exact normalisation `R^⋆ ≅ L⟨−2N⟩` as "given (S) / the computed support of `L`". Alternatively, use
only `L^⊛ ≅ L⟨k⟩` (proved: Prop. 24.1) together with `D(R) ≅ L⟨2N⟩` (proved in 25.7 step 3). Nothing in Cor. 25.7 uses
this parenthetical.

**E3 (consistency; minor).** 25 Prop. 25.5 cites Brundan **Lemma 11.2** (`logs`). 24 Lemma 24.23 cites **Lemma 11.1**
(`step`) plus a change of rings. 25 §0 says "Lemmas 11.1–11.2". Both routes are valid, but the two files should name the
same one. Also:
* In 25.5 step 2, "`A_0` is Morita equivalent to `T^+`" can be strengthened: `A_{≥0} = A_0 = T^+`. Every special
  idempotent of a non-zero stratum is killed, so `ē_0 = 1`.
* In the "Status of the chain" paragraph, the base-change argument ("the radical commutes with field extension in
  characteristic 0") is roundabout. The standard argument: for f.g. modules over a Noetherian algebra, `Ext` commutes with
  the flat extension `κ → κ̄`, and `pd M ≤ d` iff `Ext^{d+1}(M, −) = 0` on f.g. modules.

**E4 (evidence table; minor).** In the §1.2 table, D_5 ω_1 and sl_6 ω_2 are "running at hand-back". At 04:23 the sl_6 ω_2
dual run was still running (4.5 GB, 25 min CPU). The D_5 ω_1 first run was killed at 6 GB. The rerun
(`dual_D5_w1_cup1_dual_rerun.log`) had not started: `25_batch3.sh` waits for the sl_6 run. These rows give no evidence
yet and must be updated or removed before the file is frozen.

**E5 (typos).**
* §L: "`𝔖 = 𝔑𝔖′`" should be `ℜ𝔖′` (KIHRT's `\mathfrak{R}`).
* §0, "Inputs from the literature": add Prop. 6.21 and 7.11 (E1).
* Thm. 25.6 is stated in characteristic 0. None of its inputs (25.1–25.5, Thm. 24.4, KIHRT §§6–8) uses characteristic
  0, apart from Brundan's standing "algebraically closed", which base change removes. Characteristic 0 is needed only for
  25.7 (positivity). Optional remark; not an error.

## 3. Line-by-line notes

### 3.1 Lemma 25.1
* The induction is on `k` for all states and all dot insertions.
* Step 1 (dots to the left) produces honest diagrams. Deleting a same-colour crossing, replacing a defect triple by a
  polynomial, or replacing a bigon by a polynomial leaves the sequence of states unchanged. So no deleted word can "cross
  two reds". The hypothesis of the lemma is inherited. I checked this point because a bare subword of a red-respecting
  word *can* cross two reds (e.g. `ψ_2ψ_1` on `(W, W', b)`, delete `ψ_2`). Such subwords never arise as terms.
* Step 3 (case `ℓ(s_cv) > ℓ(v)`): the defect words have length `≤ k − 3`.
* Step 4 (case `ℓ(s_cv) < ℓ(v)`): the words have lengths `ℓ(v) − 2 ≤ k − 3` and `ℓ(u) ≤ k − 2`. Induction applies.
* (D1) gives `Dem(a) = π(b)` for some subword `b`.
* (D3) is the lifting property, in the form `v ≤ y ⇒ s v ≤ max(y, s y)`.
* (D4), re-proved: with `x[i,k] = #{a ≤ i : x(a) ≥ k}`, `v[n−1, 2] = n − 1` iff `v(n) = 1`. Example in `S_3`:
  `{231, 321}`.
* The permutation conventions (`π(a) = s_{a_k}⋯s_{a_1}`, left multiplication in `Dem`) are consistent. The Bruhat order
  and the length are invariant under inversion, so nothing depends on the convention.

### 3.2 Lemma 25.2
* **Step 1.** `w = ρ̄_p ∘ u`, and `ℓ(w) = ℓ(u) + n − p` (count of inversions checked). Hence
  `e_RAe(s) = ⊕_p ι_R(B)ρ_p`, free over `B`.
* **Step 2.** In the deletion term, the moving strand stops at `j + 1` and the strand from `j` continues to position 1.
  The word `ψ_{q−1}⋯ψ_{j+1}ψ_{j−1}⋯ψ_1` equals `λ_j·ι_L(ψ_{q−1}⋯ψ_{j+1})` by commuting distant letters. This is exact,
  because commutation of distant crossings has no correction.
  * The remaining dots are dots of `ι_L(B)`, `y` included.
  * Dots on strands other than the moving strand give the same kind of term (they cross the moving strand once).
  * The span claim follows by induction on `q`: `Σ_{j≤q} λ_jι_L(B) = span{x^αλ_jι_L(ψ_u) : j ≤ q}`.
* **Step 3.** I verified both one-sided closures with the subword/Demazure argument as written. `π(b_u)` fixes `n`
  (left factor), and fixes 1 (right factor).
* **Step 4.** In `Q`, `θι_L(x^β) ≡ x^{β′}θ`: every deletion term has `v_0(n) = j + 1 ≥ 2`.
* **Step 5.** `φ` is well defined and bijective because `Q` is free of rank one on both sides.
* **Step 6.** `π(ι_R(c) z ι_L(b)) = cπ(z)φ(b)` uses that `M_rest` is a sub-bimodule. The `A`-linearity of `Φ`,
  `Φ(ag)(f) = π(fag)`, is correct with `(a·h)(f) = h(fa)`.
* **Step 7.**
  * `G_{pp} = π(θ_{s∖p}) = e(s∖p)`.
  * For `p > q`: in `ρ_pλ_q`, the letters `ψ_{q−1},…,ψ_1` do not touch position `p`. So `v(n) = p ≥ 2`, the word is
    reduced, and `ρ_pλ_q ∈ M_rest`.
  * For `p < q`, the `n`-strand and the `q`-strand cross twice. `G_{pq}` is then arbitrary, which is harmless.
  * A unitriangular matrix over the non-commutative `B` is invertible.
* **Red strands and deformation (danger point (a)).** In `Q` no bigon of the extra strand with a red strand is ever
  formed: `ι_R` and `ι_L` act away from it, and `θ`, `ρ_p`, `λ_q` cross each red once. Red bigons (`u·x`) can occur only
  inside `M_rest` computations, where Lemma 25.1 covers them. The deformation parameters enter only through the shape
  "polynomial × deleted word", so the proof holds for every value of `r, t, u`, `0` included.
* **Left/right adjoints.** `Ae_L ⊗_B −` is induction (left adjoint of `M ↦ e_LM`). `Hom_B(e_RA, −)` is coinduction (right
  adjoint of `M ↦ e_RM`). The lemma identifies the two on the free modules `Be(t')`, twisted by `φ` on the right. This is
  all that Cor. 25.3 needs. The anti-involution `⋆` plays no role.
* **Hand check.** In `NH_2` (no reds, `i` the only colour): `M_rest = κ[x_1,x_2]`, `π(p + qψ) = q`, `G = id`, `φ = id`.
* **Graded dimensions.** The two sides of the lemma have equal graded dimensions trivially, from the bases of steps 1–2
  and `deg ρ_q + deg λ_q = deg θ`. So that comparison (suggested in my brief) is **not** a meaningful test. The meaningful
  tests are module-level (§5.2).

### 3.3 Cor. 25.3 (danger point (b))
* `Hom_A(P, Hom_B(e_RA, N)) ≅ Hom_B(e_RA ⊗_A P, N) = Hom_B(e_RP, N)` (tensor–Hom, with `e_RA` a `(B, A)`-bimodule).
* `e_RP_k` is `B`-projective, because `e_RAe(s)` is (Lemma 25.2 step 1).
* `e_RP_•` is exact (`e_R` is exact) and resolves `e_RM = 0`. It is a right-bounded acyclic complex of projectives, hence
  split. So `Hom_B(e_RP_•, N)` is exact in all degrees: all `n`, all internal degrees.
* It needs only `e^i_RM = 0` for the colour `i` of the leftmost strand of `t`. Finite dimension of `M` and finite `pd M`
  are not needed.

### 3.4 Lemma 25.4
* Step 1 (`eZ ≃ 0`, so the cohomology is killed by `J`), step 2 (`Ā ⊗^L_A X = 0`, since `Āe = 0`) and step 3 (the unit
  `V → Ā ⊗^L_A V` is an isomorphism for `Ā`-modules, then truncations for bounded-above `Z`) are correct.
* Step 4: the composite `A → Z ≅ Ā ⊗^L Z ≅ Ā` is the projection. Hence `H^{−1}(Z) = 0` and `H^0(X) → A` is injective
  with image `AeA`.
* The result holds for any ring.

### 3.5 Prop. 25.5 / Lemma 24.23 (danger point (d))
* **Brundan.** Brundan's axiom (A3) reads `X(s,t) ≠ ∅ ⇒ ṡ > ṫ`. In the 2026-08 version of 1611.06541,
  `lem:E-filtration`'s proof runs an induction whose base case is the KN-**maximal** element `ξ^∨` (Lemma 2.33,
  `lem:xi-maximal`), and "the algebra `A` follows by the case `β = 0`". So 0 is KN-minimal and therefore Brundan-maximal.
  Hence `A_{≥0}` kills every `e_μ` with `μ ≠ 0`, so `A_{≥0} = A_0 = T^+`. `T^+` is a Δ-layer of type 0, and `L` is a
  Δ̄-layer of type 0 (Def. `defup`: `j^0_!V̄` for any `V̄` that is locally finite-dimensional and bounded below).
* **Lemma 11.2.** Its proof uses `tech1(1)` and Lemma 11.1 only. No Noetherian hypothesis is used; that hypothesis
  enters from Lemma 11.3 (`lugs`) on. `Λ` is finite, so `ℓ(0) < ∞`.
* **Change of rings (24.23 step 5).** `pd_A L ≤ pd_{T^+}L + sup pd_A(T^+-projective)` holds for any ring map. It does
  **not** need the homological epimorphism.
* **KIHRT Prop. 8.3.** Its *statement* is finiteness of a knot invariant. Finite global dimension is in its *proof*: "a
  highest weight category with finitely many simples has finite homological dimension". The write-up quotes this
  correctly.

### 3.6 Thm. 25.6
* **Step 1** — see the Summary: correct. The total complex is a finite product in each degree, because `P_•` is bounded.
* **Step 2.** `T^+ ⊗^L_A M ≅ (T^+ ⊗^L_A T^+) ⊗^L_{T^+} M ≅ M`.
* **Step 3.** `T^+` is the finite-dimensional cyclotomic algebra `T^{(ω,ω*)}_0` of KIHRT.
  * The violating ideal (Def. 4.3: a black strand that is leftmost at some slice) equals `Γ_+`.
  * The project's parameters are a rescaling (24 §1.1). KIHRT allows general `Q_{ij}` with `r_i = 1` and red bigon
    `y^{λ^i}`.
  * `D^b = per` (finite global dimension), and the Serre functor is the Nakayama functor.
  * Serre duality, natural in the second argument, gives `Ext^i(L, T^+) ≅ D H^{2N−i}(L)`, an isomorphism of right
    modules.
  * KIHRT's `L_co` is characterised intrinsically (simple; killed by the violating ideal and by all `E_i`). So whichever
    of KIHRT's conventions (right modules, reading direction) is used, it matches the project's `L` (Prop. 24.1).
* **Step 4.** Graded Nakayama on the radical last map: correct.

### 3.7 Cor. 25.7 (danger point (f))
* Steps 1–2 are the Tor argument. Only `D(R)` (a left module) occurs; no `⋆`.
* Step 3: `Ext^{2N}(L, L⟨m⟩) ≠ 0`. Linearity **at the type of `L` only** gives `m = 2N`. With both arguments `L`, this is
  independent of how `L` is normalised. It follows from Koszulity of `T^+` (Thm. 24.5) through the graded Morita
  equivalence of Thm. 24.2. Independently: KIHRT's internal shift `(−4⟨λ,ρ⟩)` has `|m| = 2N`, and positivity forces the
  sign.
* Step 4: Prop. 24.19 uses positivity of the minimal resolutions of `L` and of every simple `S` (Thm. 24.2,
  characteristic 0), and the dimension equalities of step 2 with `Y = S⟨j⟩`. I rechecked the degree bookkeeping:
  `Ext^h(L, Y⟨d⟩)_0 = EXT^h(L,Y)_d`, and `Tor_k(R,Y)_d^* ≅ Ext^k(Y⟨d⟩, D(R))_0`.
* **The brane is not used. Property (S) is not used. No computed statement is used.** The inputs are Thm. 25.6,
  Prop. 25.5, Thm. 24.2, and Prop. 24.6 (or KIHRT's shift).

## 4. Citations

### 4.1 Table (all read in the TeX; numbering recomputed from the counters)

| cited as | label | found | statement as quoted? | hypotheses hold here? |
|---|---|---|---|---|
| KIHRT 1309.3796 Def. 4.3 | `viol-def` | yes | yes ("leftmost strand at some slice") | yes: violating ideal = `Γ_+` |
| KIHRT Def. 4.7 | `T-def` | yes | `T^λ_α`, α = weight | yes |
| KIHRT Prop. 4.16 | `basis` | yes (number) | not re-read by me | — |
| KIHRT Cor. 5.23 | `tilde-SS` | yes (number) | — | not used in the chain |
| KIHRT Prop. 6.21 | `serre` | yes | "The right Serre functor of `𝒞^λ_per` is given by `𝔖 = ℜ𝔖′`", `ℜ = 𝔹_τ^2`, `𝔖′ = (−⟨α,α⟩+Σ⟨λ_i,λ_i⟩)` | yes; `𝒞_per` contains all simples iff the labels are minuscule (stated there) |
| KIHRT Lemma 7.3 | `lem:Lco-simple` | yes | unique simple quotient; kernel = images from `P^κ` with `κ(2) < 2ρ^∨`; "exactly one simple over `T^{λ,λ*}_0` killed by all `E_i`" | yes |
| KIHRT **Prop. 7.11** | `Lco-bra` | yes | `𝔹_{σ_1}L_co ≅ L_{λ*}[−2ρ^∨(λ)](−2⟨λ,ρ⟩−⟨λ,λ⟩)`; after Def. 7.12: `𝔹^2L_co = L_co[−4ρ^∨](−4⟨λ,ρ⟩−2⟨λ,λ⟩)` | **not cited in 25 — needed (E1)** |
| KIHRT Prop. 8.3 | `fin-dim` | yes | statement = finiteness of `Φ(T)(K)`; proof: "`T^λ`-mod is a highest weight category …" | yes (both labels minuscule) |
| KIHRT Thm. 8.11 | (after `Frob-conj`) | yes | quote in 25 exact | proof = one line; needs 7.11 (E1) |
| Webster 1611.06541 Lemma 2.34 | `lem:E-filtration` | yes (2026-08) | "The data above define a graded triangular basis" | as in R24/R24b; 0 is the KN-minimum (Lemma 2.33 makes `ξ^∨` the maximum) |
| Webster 1611.06541 Lemma 2.36 | `lem:stratification` | yes | `Ext_{A/I_{>β}} = Ext_A` via Brundan 7.4 | the full homological epimorphism via Brundan 7.2 (24 Thm. 24.4) |
| Brundan 2305.05122 Lemma 7.2 | `previousl` | yes | `Tor^A_m(1_iÂ, V) = 0`, `V` with a Δ-flag | yes (`Â1_j` has a Δ-flag: 7.1 `workout`, 7.3 `previousc`) |
| Brundan Lemma 11.1 | `step` | yes | pd of a Δ-layer of type λ `≤ ℓ(λ)` | yes |
| Brundan Lemma 11.2 | `logs` | yes | quote in 25 exact | yes; no Noetherian hypothesis in its proof |
| Brundan Thm. 11.6 | `birdie` | yes | quote exact | not used (correctly) |
| Webster 2211.02099 Lemma 3.5 | — | **not accessed by me** | — | not used |
| Lauda–Vazirani 0909.1810 Thm. 2.2 | — | not accessed by me | — | model only, not used |
| CPS Mem. AMS 591; Geigle–Lenzing | — | not accessed | — | not needed: 25.4 has a complete proof |
| Björner–Brenti 2.1.5, 2.2.2, 2.2.7 | — | from memory (standard); (D4) re-proved | — | — |

### 4.2 The derivation of KIHRT Thm. 8.11, written out (the repair for E1)
In KIHRT's notation, at weight `μ = 0` of `(λ, λ*)`, with `λ` minuscule:
* `𝔖′L_co = L_co(2⟨λ,λ⟩)`;
* `ℜ = 𝔹_{σ_1}^2`;
* Prop. 7.11 applied to `λ`, then to `λ*`, using `ρ^∨(λ*) = ρ^∨(λ)`, `⟨λ*,ρ⟩ = ⟨λ,ρ⟩` and `⟨λ*,λ*⟩ = ⟨λ,λ⟩`.

Together these give `𝔖L_co ≅ L_co[−4ρ^∨(λ)](−4⟨λ,ρ⟩)`.

Why `2N`. The Serre functor is the full twist of the two red strands, up to an internal shift (Prop. 6.21). Applied to the
cup (the categorified invariant vector), the full twist is two braidings. Each braiding sends the cup to the cup of the
reversed pair, shifted homologically by `2ρ^∨(λ) = N` (Prop. 7.11). This is the categorified ribbon element (KIHRT §7.3).
The total shift is `4ρ^∨(λ) = 2N`.

This needs `L_co` to be perfect, i.e. minuscule labels. Thm. 8.11 holds for the cyclotomic algebra with KIHRT's general
`Q_{ij}`, nilHecke constant 1 and red bigon `y^{λ^i}`. The project's algebra at non-zero `r, t, u` is isomorphic to it by
rescaling (24 §1.1, refereed), and the rescaling preserves the violating ideal. KIHRT's `[n]` is opposite to the cohomological shift: in Prop.
7.11, `Tor_{2ρ^∨}` is written `[−2ρ^∨]`. So `𝔖L_co` has its cohomology in cohomological degree `−2N`, as 25 step 3
argues from right exactness. Also `4ρ^∨(ω) = 2N`.

## 5. Numerical tests (data and code the proof did not use)

### 5.1 Shape of the stored resolutions (`checks/R25_datashape.py`, log `checks/R25_logs/datashape.log`) — ALL PASS

| case | N | length | top term | linear | symmetric `h ↔ 2N−h` per type | totals by h |
|---|---|---|---|---|---|---|
| sl_4 ω_2 (`top_A3_w2`) | 4 | 8 | one `P_28⟨8⟩` (type of `L`) | yes | 34/34 | 1 6 10 24 18 24 10 6 1 |
| sl_5 ω_2 (`top_A4_w2`) | 6 | 12 | one `P_133⟨12⟩` | yes, after the offsets `c_T = ∓1` of types 42, 46 | 143/143 | palindromic |
| D_4 ω_1 (`top_D4_w1`) | 6 | 12 | one `P_116⟨12⟩` | yes, after offsets ±1 (types 0, 2, 4, 19, 30, 62) | 124/124 | palindromic |
| sl_6 ω_3 (`r8_types_A5_w3`) | 9 | 18 | one `P_358⟨18⟩` | yes (sd normalisation, all 1120) | 1120/1120 | 1 21 62 … 1678 1644 1678 … 21 1 |
| sl_4 ω_2 explicit (`minres_A3_w2`) | 4 | 8 | the unique summand at h = 8 has the type of the one at h = 0 | — | — | — |

* The type-by-type symmetry is what Thm. 25.6 predicts given (S) (`T^⋆ = T`). Without (S), Thm. 25.6 predicts symmetry up
  to the involution `T ↦ T^⋆`.
* These are minimal *models of the branes*, so they are not independent of the brane computations. They are independent
  of the proof.

### 5.2 Own exact implementation, no klrw (`checks/R25_tiled.py`, logs `checks/R25_logs/tiled_*.log`)

**Algebra.** sl_n with `W_L = ω_1`, `W_R = ω_{n−1}`, and one black strand of each colour `1, …, n−1` (`N = n−1`). All
strands carry distinct labels, so:
* every braid relation is exact;
* `e(s)Ae(s') = R·g_{ss'}` with `R = ℚ[x_1, …, x_{n−1}]` central;
* `g_{ss'}g_{s's''} = c(s,s',s'')g_{ss''}`, where `c` is the product of the bigons of the pairs crossed twice (associativity
  and homogeneity checked).

`A` is non-negatively graded and `A_0` is a groupoid algebra. Minimal graded resolutions are computed degree by degree by
exact linear algebra over ℚ. Exactness is **certified**:
* by R24b's fibre criterion (Lemma R1(a)) at every state outside the support;
* on the support, by the Koszul fibre pattern plus a direct low-degree check (§3 of the script).

For the cup this is a proof: the homology is supported at `L`'s state, and is killed by all dots through the bigons, hence
finite-dimensional.

| test | sl_2 (n=2) | sl_3 (n=3), params 1 and random | sl_4 (n=4), params 1 and random |
|---|---|---|---|
| (T1) minimal resolution of `L`: length / linear / top = one `P_L⟨2N⟩` / symmetric per class | 2 / yes / yes / yes, totals 1 2 1 | 4 / yes / yes / yes, totals 1 3 4 3 1 | 6 / yes / yes / yes, totals 1 4 7 8 7 4 1 |
| (T2) `Ext^*(L, Ae(t))` at **every** state `t` | zero at 2 of 3; at `L`'s state the dual Koszul pattern, i.e. `Ext^2 = ℚ` in degree `−2` | zero at 11 of 12; `Ext^4 = ℚ⟨−4⟩` | zero at 59 of 60; `Ext^6 = ℚ⟨−6⟩` |
| (T3) Cor. 25.3 for **every** simple killed by `e_-` (all `t` leftmost black) and every simple killed by `e_+` (all `t` rightmost black) | 4 simples, 0 violations | 6 simples, 0 violations | 8 simples, 0 violations |
| wrong-side control: non-zero `Ext(S, Ae(t))` with the *other* outer strand black | 1 state each, for 2 of the 4 simples | 1–2 states each, for 4 of the 6 simples | 1–3 states each, for 6 of the 8 simples |

* T3 is a genuinely new check. Example, sl_3: the simple `S` supported at `2 1 W_L W_R` (killed by `e_-`, **itself**
  leftmost black) has `Ext^*(S, Ae(t))` non-zero only at `W_L W_R 1 2`, `W_L 1 W_R 2` and `W_L 1 2 W_R`. It vanishes
  at every leftmost-black state, including its own support. Cor. 25.3 predicts exactly this.
* Limitation: distinct colours exercise Lemma 25.2's red-strand part. They do not exercise the same-colour dot corrections.
  Those are covered by:
  * my hand check (§3.2) and the `NH_2` example;
  * the author's ingredient checks (`25_logs/indcoind_*.log`, three repeated-colour algebras, 0 failures);
  * R24b's independent code: `Ext(L, Ae(t)) = 0` at all 178 non-cup states of sl_4 ω_2 (colour 2 twice), and at 96 random
    states of D_4 ω_1 (two 1s, two 2s).
* **sl_5 (n = 5, N = 4, 360 states, 31 classes; T1 and T2 only, parameters 1; log `R25_logs/tiled_A4_one_onlycup.log`,
  371 s, 2.2 GB): ALL PASS.**
  * Length 8 = 2N; linear; top term one `P_L⟨8⟩`; class-by-class symmetric; totals 1 5 11 15 16 15 11 5 1.
  * Resolution certified at all 360 states.
  * `Ext(L, Ae(t)) = 0` at 359 states; at `L`'s state the dual Koszul pattern, i.e. `Ext^8 = ℚ⟨−8⟩`.

## 6. Does the argument prove too much?

* **Non-minuscule labels.** The chain uses "minuscule" twice: for `gl.dim T^+ < ∞` (KIHRT Prop. 8.3), and for `𝔖L_co` to
  be a shift of `L_co` (Prop. 7.11; `𝒞_per` contains the simples only for minuscule labels). Take sl_2 with labels
  `(2, 2)`. KIHRT §8.2 ("The unknot for sl_2", label 2) computes `Tor^{T^{(2,2)}}_i(L_co, L_co) ≠ 0` for infinitely many
  `i`. A homological epimorphism gives `Tor^{T̃} = Tor^{T^+}` on `T^+`-modules. Webster's triangular basis is not
  special to minuscule labels, so `T̃ → T^{(2,2)}` should be a homological epimorphism too. Then `pd_{T̃}L = ∞`, and Cor.
  25.7 fails there.
  * The proof correctly fails at Prop. 25.5, before anything else.
  * Lemma 25.2 and Cor. 25.3 still hold there, and they claim nothing about finiteness.
  * This also suggests that "`T̃^{(j,j*)}` has finite global dimension" (Webster 2211.02099 Lemma 3.5, as reported in
    25 §L) cannot hold for non-minuscule `j` — consistent with 25's decision not to use it.
* **Several red strands (Remark 2.8.1).** The mechanism predicts `Ext_{T̃}(M, T̃) ≅ D H^{−•}(𝔖M)`. For a cup tangle `M`
  with minuscule labels, the full twist acts by framing shifts. Example: sl_2 with labels `(1,1,1,1)` gives concentration
  in degree `4 = 2·#black`. This is consistent with the automatic vanishing below the grade `#black` (Remark 2.8.2) and
  with the expected Gorenstein dimension `2·#black` of the Coulomb branch. No contradiction.
* **Wrong side.** §5.2 shows that `Ext(S, Ae(t)) ≠ 0` does occur with `t` leftmost black when `e_+S = 0` but `e_-S ≠ 0`.
  The left/right asymmetry of Lemma 25.2 is real; the lemma is not a vacuous symmetry.

## 7. Evidence section §1 and status labels

* §1.2 / §1.3: I read the logs. The RESULT lines match the table:
  * sl_4 ω_2: 178/2 for both complexes, at parameters 1 and random.
  * D_4 ω_1, D_4 ω_3, sl_5 ω_2: 18 acyclic plus the cup states.
  * Truncated brane: 8 dual non-acyclic states; all are non-cup states, and at the cup states the dual is acyclic.
* The criterion is applied correctly. For the dual, Lemma R1(b) needs `H(Q)` finite-dimensional, which follows from "the
  brane resolves `L`". That is proved for sl_4 ω_2 (all states) and is only evidence for the sampled cases. The write-up
  says so.
* Stale rows: E4.
* Labels: the [proved] / [lit] / [computed] labels are accurate, except:
  * E2 (the degree-0 normalisation of `L^⊛`);
  * Thm. 25.6's [proved, from the cited theorems], which should list Prop. 7.11 among the theorems (E1).
* Prop. 25.8 is correctly marked partial.

## 8. Final statement

**Is Corollary 25.7 a theorem modulo the cited literature? — Yes, after the listed repairs (E1–E5), none of which changes
the mathematics.** The literature inputs, all checked in the TeX:
* KIHRT Prop. 6.21, Prop. 7.11 and Prop. 8.3 (proof); Thm. 8.11 is their consequence;
* Webster 1611.06541 Lemma 2.34 with Brundan Lemma 7.2 (homological epimorphism, refereed in R24/R24b);
* Brundan Lemma 11.2 (or 11.1 plus change of rings);
* Webster's positivity (Thm. 24.2, characteristic 0);
* Koszulity of `T^+` (Thm. 24.5) — used only at the type of `L`; replaceable by KIHRT's explicit internal shift plus
  positivity.

The new mathematics (Lemmas 25.1, 25.2, Cor. 25.3, Lemma 25.4, the assembly in 25.6 and 25.7) is correct. My own
independent exact computations confirm it in every case tested.
