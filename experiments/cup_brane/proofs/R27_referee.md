# R27 — Referee report on `27_terms_formula.md` (the canonical-basis formula for the terms)

## RESUME NOTES (keep at the top; saved after every finished step)

* 2026-11-30 09:17 start. Read README_FOR_PROVERS, 27 in full, 25 §0.0, 26 §3.1 + §7.1–7.2, 24 §§1–2, 23 §§10, 12.
* 09:25 read `27_qgroup.py`, `27_qgroup_fast.py` (header), `27_tight.py`, `27_typecmp.py`: **the "canonical basis" in all
  quantum-group runs is front 26's list of representative states / complement combinations** (no canonical basis is
  computed); `27_tight.py` defines "tight" relative to that list (circular). Held-out data: `26_data/terms_D5_w5.json`
  mtime 03:17, committed 04:39 (daf787d, P26.3 = 20108 recorded 03:19); 27's §5.0 at "08:11", first D5w5 attempt 08:13:23,
  final run 08:49:38–08:55:57.
* 09:40 literature (two sub-agents, arXiv TeX sources): KIHRT 1309.3796v3 Prop. 4.39 (`tilde-iso`), Lemma 4.36 (form
  `⟨Θ^{(ℓ)}v,w⟩_Sha`), Prop. 7.5 (`coev`, extreme components of [L_co] including the sign (−1)^{2ρ^∨(λ)}), Prop. 7.8
  (`sta-res`, cyclotomic); WebCB 1209.0051v5 Thm 8.7 / Cor 8.10 (cyclotomic only; **T̃ not covered**); KWY 1209.4146
  (T-equivariant, G/P); Proudfoot 1712.01250 Thm 4.3 / Rem 4.4 (Richardson IP formula, G/B).
* 09:45–09:55 own computations (`checks/R27_cb.py`, `R27_compare.py`, `R27_tight.py`, `R27_support.py`,
  `R27_richardson.py`; logs `checks/R27_logs/`): canonical basis of 𝕍_0 from the quantum group alone for sl_2 ω_1, sl_4 ω_2,
  D_4 ω_1, sl_5 ω_2; Theorem 27.1 holds type by type against 21's/23's KLRW data (34/34, 124/124, 143/143); tight = whole;
  27.5′; (27.6) for Gr(2,4), Gr(2,5).
* 09:57 report written. **Done.** Not done: an independent canonical-basis computation in a case with complements
  (sl_6 ω_3 / D_5 ω_5) — my exact-arithmetic code is too slow there (words of length 9–10); a mod-p rewrite would be
  needed.

---

## 0. Verdicts

| statement in 27 | verdict |
|---|---|
| Theorem 27.1, part "E_T(−q) = coefficient of [P′_T] in [L], [L] = Σ_λ (−q)^{ht(λ−w_0ω)} 1⊗v_λ⊗v′_{−λ}" | **theorem after listed repairs** (E3, E4): Euler characteristic of the linear resolution (25.7) + KIHRT Prop. 7.5 + transfer from the cyclotomic quotient to T̃. The sign/normalisation is *derivable from KIHRT*, but in 27 it is **fitted** (E3). 26 is not needed for this part. |
| Theorem 27.1, part "[P′_T] = b_T, Lusztig's canonical basis of (U^-⊗V(ω)⊗V(ω*))_0" | **gap** (E2): the cited "Webster theorem" is not in the cited sources for the non-cyclotomic T̃. Expected, and **verified independently here** in sl_4 ω_2, D_4 ω_1, sl_5 ω_2 (no case with complements). |
| "verified by an independent quantum-group computation type by type" (7 cases, incl. held-out D_5 ω_5 1630/1630, sl_6 ω_3 1120/1120) | **overstated** (E1): the basis used is 26's family; the runs verify the K_0 identity for 26's family (a check of 26's Cartan matrices and of the class of L), not the canonical-basis statement. |
| BGG form E_T = Σ_J t^{|J|} d_{J,T}, d_{J,T}(−q) := [b_T](P_{λ_J}) | **theorem** as an identity (rewriting of [L]); verified here (3 cases). |
| d_{J,T} = Ext(Δ_J, L_T) = 23's hyperbolic stalks | **conjectural / computed** (E5): needs [Δ_J] = P_{λ_J} for the project's Δ_J and linearity of the resolutions of Δ_J; "= stalks" is a comparison of two computed tables (15 497 pairs), not part of a theorem. |
| Held-out D_5 ω_5 test | **computed; meaning restated** (E7): a consistency check of 26's D_5 ω_5 Cartan data with the quantum-group class of L; target numbers were public (since 03:17 / 04:39). |
| Observation 27.5 (R1), 27.5′ | **computed** (correctly labelled); 27.5′ re-verified on the true canonical basis in 3 cases. |
| Prop. 27.2 (ℙ^n total (1+t)^n[n+1]_t) | **theorem** (given 21 Prop. 2.2); algebra checked. |
| Lemma 27.3, Prop. 27.4 (D_n ω_1) | **theorem given 23's D_n ω_1 model** (computed n ≤ 6), as labelled; algebra checked. |
| (27.6) Richardson IP formula | **theorem in the literature** (Proudfoot, arXiv:1712.01250, Thm 4.3 + Rem. 4.4, for G/B; G/P by the P/B-bundle); recomputed for Gr(2,4), Gr(2,5). |
| (S), (R) are types; threshold lower bounds | **conjectural**, conditional as stated plus E12. |
| §9 whole states = tight monomials of the tensor product | **computed (independently here, 3 cases)**; 27's own computation is circular (E6); the "tight monomial of a tensor product" is a new definition, not from the literature. |
| §9 literature claims | **partly wrong citations** (E6). |

---

## 1. Theorem 27.1, line by line

### 1.1 What the proof actually needs

Let `P_• → L` be the minimal resolution, linear by 25 Cor. 25.7: `P_h = ⊕_T P_T⟨h⟩^{m_T(h)}`, with `P_T` in Webster's
positive normalisation and `L_T` in degree 0. In the graded Grothendieck group of finitely generated projectives (L has
finite projective dimension, 25 Prop. 25.5), the Euler characteristic gives

  `[L] = Σ_h (−1)^h [P_h] = Σ_T (Σ_h (−1)^h m_T(h) [⟨h⟩]) [P_T]`.

*Conventions (from the sources, see §6):* Webster (WebCB Lemma 1.3, KIHRT §Notation) writes `[M(1)] = q_W[M]` where
`M(1)` has all degrees **lowered** by 1; the project's `P⟨h⟩` has its generator in degree `h` (degrees **raised**), so
`[P⟨h⟩] = q_W^{−h}[P]`. WebCB's almost-orthonormality `δ + q_W^{−1}ℤ[[q_W^{−1}]]` is Lusztig's `δ + v^{−1}ℤ[[v^{−1}]]`, so
`q_W = v`. Hence with **q := q_W^{−1} = v^{−1}** (27's convention):

  `[L] = Σ_T E_T(−q) [P_T]`,   `E_T(t) = Σ_h m_T(h) t^h`.                                      (*)

Nothing beyond linearity is used; no Koszulity, and **not 26** (Lemma 26.6 / Thm 26.12 are this same computation for a
specific family; the general statement (*) needs only 25.7). Without linearity (*) would hold with the Euler
characteristic `Σ_{h,j}(−1)^h q^j dim Ext^h(L, L_T⟨j⟩)` in place of `E_T(−q)`. So the dependence on front 26 (now under
its own referee) claimed in 27 §0/§7 is unnecessary for the theorem.

Theorem 27.1 is then (*) plus two identifications:
(i) `[P_T] = b_T`, the canonical basis element (and the normalisation of `P_T` agrees with the self-dual one);
(ii) `[L] = (−q)^N x` with `x = Σ_λ (−v)^{ht(ω−λ)} 1⊗v_λ⊗v′_{−λ}`.

### 1.2 (a) Which basis, which module, which theorem — gap E2

* KIHRT (arXiv:1309.3796v3) **Prop. 4.39 (`tilde-iso`)**: `K^0_q(T̃^λ) ≅ U_q^{−,ℤ} ⊗ V_λ^ℤ`, `[P^κ_i] ↦ p^κ_i` (monomial
  vectors: red strand = tensor a highest-weight vector on the right, black strand = `F_i` through
  `Δ(F_i) = F_i⊗K̃_{−i} + 1⊗F_i`, `U^-` factor on the far left). This is a `K_0` isomorphism only — **no canonical-basis
  statement**. Its introduction cites [WebCB 6.11] for canonical bases, for the *cyclotomic* tensor product categories.
* WebCB (arXiv:1209.0051v5) **Thm 8.7 (`tensor`)**: symmetric Cartan matrix, char 0, all `λ_i` dominant: the orthodox
  basis (classes of self-dual indecomposable projectives) of `V_λ^ℤ` is canonical, for the **cyclotomic** `T^λ`
  (Thm 5.3 `red-tensor`); **Cor. 8.10**: finite simply-laced, `U̇` or `V_λ`; lowest⊗highest `V_{−λ,μ}` in finite ADE.
  The non-cyclotomic `T̃` / `U^-⊗V_λ` is **not covered** (it appears only in Prop. 8.6, inside a proof). "Canonical"
  (Def. 1.7): Ψ-invariant, triangular, `⟨b_c, b_{c′}⟩ ∈ δ + q^{−1}ℤ[[q^{−1}]]`; Prop. 7.3: Webster's bar involution and form
  agree with Lusztig's `Ψ` of 27.3.1; Cor. 2.4: simples ↔ dual canonical basis.
* So 27's "Webster's theorem (K_0 of T̃ = U^-⊗V(ω)⊗V(ω*), indecomposable projectives = canonical basis; 23 §10, 24 §2, as
  read there) [lit, not re-read here]" (§5.1 Status, §7) **cites a statement that the cited papers do not contain** for the
  algebra at hand. Positivity hypotheses: simply laced + char 0 — satisfied (25 works in char 0).
* **Repair (either):** (1) *limit argument*: KIHRT's proof of Prop. 4.39 uses `r_N: T̃^λ → T^{(Nλ_0,λ)}`, "full … faithful in
  degree d for N ≥ N(d, μ)"; show that `r_N` maps the self-dual indecomposable projectives of the weight space to
  self-dual indecomposable projectives (End in degree 0 is preserved), compatibly with `q_N(u⊗w) = u v_{Nλ_0} ⊗ w`; apply
  WebCB Thm 8.7 to `(Nλ_0, ω, ω*)` and the stability of Lusztig's canonical basis of `V(Nλ_0)⊗V(ω)⊗V(ω*)` in weight `Nλ_0`
  (with the `f`-factor = "Verma at infinity", as in 27 §5.1 and in my code). (2) *characterisation*: positivity
  (24 Thm 24.2) gives `⟨[P_T],[P_U]⟩ ∈ δ + qℕ[[q]]`; self-duality of `P_T` under Webster's duality on `T̃` gives
  Ψ-invariance; then a Lusztig 14.2.2-type lemma for `𝕍` (Ψ-invariant, integral, norm `1 + O(v^{−1})` ⟹ `±b`) gives
  `[P_T] = b_T` (sign by positivity). Both are routine but must be written; neither is in 27.
* *Normalisations.* 25.7 is stated in Webster's positive normalisation; `b_T` needs the self-dual one. They agree (the
  positive grading of 1611.06541 comes from pure self-dual IC sheaves; alternatively 24 Lemma 24.3 + connectivity of the
  arrow quiver, computed only). 27 does not address this (minor, E10). Also §5.1 Status writes `m_s ↦ [Ae_s]`; correct
  is `[Ae_s] = ∏[a]! · m_s`, i.e. `m_s = [Ag_s⟨N_s⟩] = [P′_s]` for whole `s` (E10).
* *Which pairing.* None is needed: (*) is an expansion in the basis of projective classes. Equivalently the coefficient of
  `b_T` is the Euler pairing of `[L]` with the dual canonical basis element `[L_T]` (WebCB Cor. 2.4). **Independently
  confirmed here:** the coefficients of my canonical basis in the monomial vectors `m_s` reproduce the KLRW graded
  characters `dim_q e_s L_T` of 23's `chars_*.json` at **all 180 / 5040 / 5040 states** of sl_4 ω_2 / D_4 ω_1 / sl_5 ω_2
  (after 23's recorded grading offsets of 6 resp. 2 simples) — i.e. simples = dual canonical basis, type by type.

### 1.3 (b) The class of L — E3, E4

* KIHRT **Prop. 7.5 (`coev`)**: "The functor `K^{λ,λ*}_∅` categorifies the coevaluation" (coevaluation = "the map sending
  1 to the canonical element of the pairing we have fixed", basis-free). **No full formula for [L_co] in a basis is given.**
  Its proof gives two components: the projection of `[L_co]` to `(V_λ)_low ⊗ (V_{λ*})_high` is `F_{i^λ}v_h ⊗ v_{h*}`, and
  to `(V_λ)_high ⊗ (V_{λ*})_low` it is `(−1)^{2ρ^∨(λ)} q_W^{−2⟨λ,ρ⟩} v_h ⊗ v_l`; and "[L_co] is invariant … L_co is the only
  invariant simple". For minuscule `ω`, `2ρ^∨(ω) = 2⟨ω,ρ⟩ = N`; with `q_W = v = q^{−1}` these are **exactly** the
  coefficients `1` (at `λ = w_0ω`) and `(−q)^N` (at `λ = ω`) of 27's `[L] = Σ_λ (−q)^{ht(λ−w_0ω)} 1⊗v_λ⊗v′_{−λ}`, and
  invariance under `Δ(E_i) = E_i⊗1 + K̃_i⊗E_i` (KIHRT's coproduct) fixes the rest. **Independently confirmed:** solving
  `Δ(E_i)x = 0` on the 0/1 bases and normalising by 1 at `v_{w_0ω}⊗v′_{ω*}` gives exactly 27's coefficients in all four
  cases I ran (`R27_logs/cb_*.log`, line "coefficient of P_lambda = (−q)^{…}: True").
* *Basis of V(ω*).* `v′_{−λ}` = the 0/1 weight basis (`F_i` acting by 0/1 from `v′_{ω*}`). For a minuscule module canonical =
  dual canonical = this basis exactly (1-dimensional weight spaces, `(v,v) = 1`), so there is no hidden power of `q`; the
  signs and powers sit in the coefficients `(−q)^{ht}` of the invariant vector. Correct as stated.
* **E3 (fitted normalisation).** 27 states 27.1 as proved but fixed the factor `(−q)^N` (first `q^N`) from the sl_6 ω_3 data
  after the held-out run (§5.1 "[Sign corrected 08:59 …]"). The normalisation is *derivable* — from KIHRT Prop. 7.5's proof
  as above, or from `dim_q e_c L = 1` (L is the head of `P_c` in degree 0, and the f-degree-0 part of `m_c` is
  `1⊗v_{w_0ω}⊗v′_{ω*}`). As written it is a fit; after the repair (cite the derivation) it is not.
* **E4 (transfer to T̃).** KIHRT's statement lives in `K_0(T^{(ω,ω*)}) ≅ V(ω)⊗V(ω*)`; 27 needs `[L] ∈ K_0(T̃)`. 27 §5.1
  sketches the transfer (pairings with `m_s` vanish for a black strand left of the first red strand — positive f-degree —
  and right of the second — invariance). This is correct in outline but must use the actual Euler form, KIHRT **Lemma 4.36**:
  `dim_q Hom(P, P′) = ⟨Θ^{(ℓ)}p, p′⟩_Sha` (sesquilinear, Θ-twisted; for `T̃` a limit over `q_N`). Both vanishing statements
  survive (Θ^- only raises the f-degree; contravariance for KIHRT Prop. 4.33's form), but the write-up should say so.
* *Convention to reconcile (minor).* As quoted from KIHRT Prop. 4.39, a black strand added on the right acts on the `U^-`
  factor by **right** multiplication (`(u⊗w)·F_i = uF_i⊗K_i^{−1}w + u⊗F_iw`), 27 (and I) use left multiplication. The two
  models are intertwined by the anti-automorphism of `f` reversing words (which preserves Lusztig's form and `B(∞)`), and my
  computation in 27's convention matches the KLRW data, so this is harmless; 27 should state its convention against
  KIHRT's.

### 1.4 (c) The BGG form and "d_{J,T} = hyperbolic stalks" — E5

* `[L] = Σ_J (−q)^{|J|} P_{λ_J}` is part of (ii); hence `E_T(t) = Σ_J t^{|J|} d_{J,T}(t)` with `d_{J,T}(−q) := [b_T](P_{λ_J})`
  is an identity (**theorem**, given 27.1). Checked in my data: `E_k = Σ_λ t^{ht(λ−w_0ω)} d_{λ,k}` and all `d_{λ,k}` are
  polynomials in `t` with non-negative coefficients, in all four cases.
* `d_{J,T}(t) = Σ_h dim Ext^h(Δ_J, L_T) t^h` is **not proved**: it needs (1) `[Δ_J] = P_{λ_J}` — KIHRT **Prop. 5.6
  (`standard-class`)** gives `[S^κ_i] = s^κ_i` (pure tensors of monomial vectors, here `1⊗v_λ⊗v′_μ`) for KIHRT's standard
  modules, but the identification of the project's `Δ_J` (23 §9, "read off from ω_1"; the stable envelopes `S_J`) with
  `S^κ` and the label `λ_J = w_0μ_J` is not proved (the `w_0` twist, and the `iota` map of `27_typecmp.py`, were found
  from the data; they are natural — `J = ∅` is the standard quotient of the cover, class `P_{w_0ω}` — but should be
  derived); (2) **linearity** of the minimal resolution of each `Δ_J` (otherwise `d` is only an Euler characteristic).
  KIHRT Prop. 7.8 (`sta-res`) gives a resolution of L_co by standard modules over the *cyclotomic* algebra, with explicit
  extreme terms only.
* "= 23's hyperbolic stalks `t^{N−|J|}η_{K_T,p_J}`": a comparison of the quantum-group table (built on 26's family) with
  23's geometric table, types matched to components by the key (envelope support, Ext polynomial) computed from the same
  data. Computed, 15 497 non-zero pairs; conjectural in general (23's P1). 27 puts this sentence **inside** the statement of
  Theorem 27.1 (§5.1, "and `d_{J,T}` is the hyperbolic stalk … (P1)") and §5.3 concludes "So 23's P1 holds on the
  quantum-group side" — repair: move to an Observation; keep the theorem to the K_0 statement.
* Terminology (minor, E11): `[b_T](P_λ)` (canonical basis element in a pure tensor) are the *inverse* tensor-product KL
  polynomials; the usual tensor-product KL polynomials are the coefficients of pure tensors in `b_T` (WebCB Cor. 8.8:
  `ℤ_{≥0}[q^{−1}]`).

---

## 2. The "independent quantum-group check" (`27_qgroup.py`, `27_qgroup_fast.py`) — E1

* **Inputs.** Docstring lines 15–19 and `main()`: the columns `b_T` are built from `T["combination"]` of
  `26_data/terms_CASE.json` — 26's representative state (whole types) or 26's integer combination (complements). The code
  computes the monomial vectors in the quantum shuffle model, solves `Σ a_T b_T = x`, interpolates, and compares
  `(−q)^N a_T` with 26's Ext of the same `T`. **No canonical basis is computed anywhere** (no bar involution, no lattice, no
  almost-orthonormality test). `27_tight.py` (lines 3–4, 66–93) declares a state "tight" if `m_s` equals one of 26's
  columns — circular.
* **What it tests.** 26's Ext is `E^{26} = C′(−t)^{−1}e_c` with `C′` 26's combinatorial Gram matrix of the same vectors. If
  `C′` equals the Euler (Shapovalov-type) Gram matrix of the columns (a theorem, KIHRT Lemma 4.36, when 26's code is
  right), agreement for all `T` is equivalent to `⟨m_U, (−q)^N x⟩ = δ_{U,c}` — i.e. to the class of L. So the runs check
  **26's Cartan matrices and the class of L** (a real and useful check), and they would pass for *any* family of projective
  classes, indecomposable or not. They are blind to the canonical-basis content of 27.1. "Verified by an independent
  quantum-group computation (no KLRW algebra, no Cartan matrix) type by type" (§0, §5.3, §7) must be rephrased.
* **Matching.** There is no matching step in the `x`-test (each column is its type's own vector), so a wrong matching
  cannot produce 1120/1120; what can is a wrong family (e.g. a decomposable `P′_T` would turn its `E^{26}` into a virtual
  combination and still pass). For the per-envelope test (`27_typecmp.py`), types are matched to 23's components by
  (support, Ext) keys derived from the same coefficients, after label maps (`w_0`, `iota`) chosen from the data; the full
  per-envelope profile is a genuine refinement, so 15 497/15 497 is meaningful evidence for "quantum-group table = geometric
  table", with these caveats.
* The control "q = v^1" prints identical results for `x` in every log because the coefficients of `x` are bar-invariant;
  it is informative only for pure tensors (27 says so for envelopes; fine).

---

## 3. The held-out test (D_5 ω_5) — E7

* Timeline (file mtimes, logs, git): 26's `terms_D5_w5.json` written 03:17, committed 04:39 (`daf787d`, "P26.3 recorded
  03:19: 20108"); 26's round-3 commit 07:53 (`291d5e8`) again with 20108. 27's §5.0 prediction is stamped 08:11 (27 was
  first committed at 09:17, so the stamp is self-reported, but consistent with the first attempt
  `qgroup_D5_w5_v1…log`, start 08:13:23). Final run: start 08:49:38, written 08:55:57, 379 s, 1630/1630, no interpolation
  inconsistency; earlier attempts v1–v6 stopped for speed/memory (reported).
* **What it shows:** with 26's D_5 ω_5 family as basis, the quantum-group class of L has coefficients `E^{26}_T(−q)` for all
  1630 types (76 complements included). By §2 this is an independent re-verification of 26's D_5 ω_5 Cartan data (in the
  direction `C′^{−1}e_c`) and of `[L] = (−q)^N x` in a new type (D, spin), by different code (quantum shuffles vs KLRW
  combinatorics). It is **not** a prediction of unknown numbers (the target file and totals were public for 4–5 h and the
  prediction copies them; 27 says "Known before"), and **not** a test of the canonical-basis clause. "Held out" is accurate
  only in the sense "the formula was not tuned on D_5 ω_5"; and for `N = 10` the later sign correction is invisible.

---

## 4. §4 and §6

* **(R1) / 27.5′** — computed, correctly labelled. Re-verified on my *true* canonical basis: unique max/min support for every
  element and `#{b: (max, min) = (λ_1, λ_2)} = P(λ_1 − λ_2)`: sl_4 ω_2 20/20 pairs, D_4 ω_1 35/35, sl_5 ω_2 50/50
  (`R27_support.py`). (27's own quantum-side check used 26's family.)
* **Prop. 27.2** — proved (given 21 Prop. 2.2); the geometric-series computation is right (k = 0 term vanishes). My sl_2
  run gives `(1+t)^2`.
* **Lemma 27.3 / Prop. 27.4** — the algebra is right (`2 deg ℓ ≤ d ⟺ h + m ≥ 1`; `s^{d+1−(p−m)} = s^{h+p}`); the counting
  `C(n,h)2^h` per composition is right (F and P are forced by `max F < min P`). Conditional on 23's D_n ω_1 model, as
  labelled; D_7–D_10 are predictions.
* **(27.6)** — a theorem in the literature: **Proudfoot, "The algebraic geometry of Kazhdan–Lusztig–Stanley polynomials",
  arXiv:1712.01250 (EMS Surv. Math. Sci. 5 (2018)), Thm 4.3 + Remark 4.4**: for G/B, `Z_{xw}(t) = Σ_{x≤y≤w} P_{y,w}(t)
  t^{ℓ(y)−ℓ(x)} P_{w_0y,w_0x}(t^{−1})` is the IH Poincaré polynomial of `X_w ∩ X^x` (proof: KWY local product + R-polynomial
  point counts + chastity). For minuscule G/P: the preimage of `R_P(u,w)` is `R_B(u, w w_{0,P})`, a Zariski-locally trivial
  P/B-bundle, so `IP(R_P) = Z_{u,ww_{0,P}}/P(P/B)`. 27's caveat "T-equivariance not checked in the source" is resolved: KWY
  (1209.4146) state after Thm 1.1 "This isomorphism is T-equivariant", for G/P. 27's own hyperbolic-localisation sketch is an
  acceptable alternative outline (it needs Braden's purity statement for the sum over fixed points spelled out). **Recomputed
  from scratch** (`R27_richardson.py`, own KL polynomials of S_n): (27.6) = Proudfoot/P(P/B) = 23's IP for all 20 pairs of
  Gr(2,4) and all 50 of Gr(2,5). Conventions in 27 are right.
* **(S), (R) being types; lower bounds** (sl_8 ω_4 ≥ 1 690 190, D_6 ω_6 ≥ 291 350, E_6 ω_1 ≥ 319 613): conditional on
  (S) and (R) at those cups — each translate/Richardson variety is a KLRW type **with** Ext `t^{codim}IP` (this contains
  23's Conjecture 2.1 for those components) — and on distinct varieties giving distinct types. Evidence: complete cells of
  23's partial data (geometric model only). 27 states "conditional on (S), (R) being types"; add that this includes the
  model's Ext claim (E12). Not recomputed.
* §6.3 P27.4 "So for D_5 ω_5 … (R1), (S), (R) are established on the KLRW side": rests on 26's family as canonical basis and
  on the support identification (P1); relabel "computed" (E8).

---

## 5. §9 — whole states and tight monomials — E6

* **Definition.** Lusztig's tight monomials are monomials of `f` lying in `B(∞)`. "Tight monomial of `U^-⊗V(ω)⊗V(ω*)`"
  (`m_s ∈ B`) is 27's own (reasonable) definition; my literature search found no paper defining or classifying such
  monomials for tensor products (Lusztig 27.3, Bao–Wang, the tight-monomial papers are all about `U^-`).
* **27's evidence is circular** (`27_tight.py` uses 26's family as B). **Independent check (mine):** with my canonical
  basis, the states with `m_s ∈ B` are exactly 26's whole states, class by class: sl_4 ω_2 132 states / 34 classes,
  D_4 ω_1 2104 / 124, sl_5 ω_2 2104 / 143 (`R27_tight.py`); with all black strands left of both reds: 8, 70, 74 — as 27
  says. The statement is therefore **computed** (three cases, none with complements). "Complements = non-monomial canonical
  basis elements" is only checked circularly (the 117 / 76 "matches" are the §5.3 runs, whose basis *is* 26's complements).
* **The argument** "whole ⟺ `⟨m_s,m_s⟩ ∈ 1 + qℤ[[q]]` ⟺ `m_s ∈ ±B`" cites "for tensor products of based modules the same
  characterisation, 27.3 — from memory". Lusztig 27.3 constructs the basis by Ψ and triangularity; it does not state this
  characterisation. Usable instead: WebCB Def. 1.7(III) + Thm 7.4 (Lusztig's tensor-product bases are almost orthonormal
  for Webster's form, cyclotomic case) plus a characterisation lemma for 𝕍 (to be proved), and the Euler form of KIHRT
  Lemma 4.36.
* **Citations** (checked on the sources by my literature sub-agents): math/0008050 = Carter–Marsh, regions of linearity /
  Lusztig cones / canonical basis in type A_4 — correct. math/0008040 = Marsh, "Rectangle diagrams for the Lusztig cones of
  quantized enveloping algebras of type A": contains "Lusztig showed that, in types A_1, A_2 and A_3, M_i ⊆ B. The author has
  extended this to type A_4. However, counter-examples of Xi and Reineke show that this fails for higher rank" — but the
  **quoted phrase "with fewer and fewer tight monomials" is not in it** (nor in math/0008050): remove the quotation marks or
  find the source. Bédard: **Robert Bédard**, "On tight monomials in quantized enveloping algebras", Represent. Theory 8
  (2004) 290–327 — consistent with 27's description. arXiv:2308.16254 = J. Antor, "Canonical bases via pairing monomials"
  (finite ADE; algorithm in the spirit of Lusztig–Shoji) — correct. The A_2 description (Lusztig, JAMS 1990, probably §3.4)
  — standard, confirmed via Carter–Marsh. "In A_3, 8 of the 10 regions … the remaining elements, found by Xi, are not
  monomials" — not verified (no source located; Xi's example is cited in Marsh only as "private communication, 1997").
  arXiv:1209.4146 is KWY (used in §6, not §9) — correct.

---

## 6. Status discipline

* Good: failed candidates are reported with the killing data (§0, §4.2, §6.1); predictions P27.1–P27.5 are time-stamped,
  their outcomes reported including the failure of P27.2; the stopped runs (D_5 ω_5 v1–v6, D_6 ω_1) are logged; RESUME NOTES
  exist; the timing correction of §4.3 is honest.
* Not good: (1) a statement labelled *proved modulo literature* rests on a literature statement that does not exist for T̃
  (E2) and on a normalisation fitted after a run (E3), and the cited sources were "not re-read"; (2) computed material is
  placed inside the theorem (E5); (3) "verified type by type by independent quantum-group code" and "established on the
  KLRW side" overstate what the code does (E1, E8); (4) §9's computational support is circular (E6); (5) the structure is
  out of order (§7 Status before §6.3–6.4; "L. Literature" between §9 and §7).

---

## 7. Errors, ranked (place → repair)

1. **E1 (serious; mislabelled evidence).** §0 ¶2, §5.2–5.3, §7 "Computed", §4.4, §6.3, §9: the quantum-group runs use
   26's family as "the canonical basis". → State that they verify the `K_0` identity `[L] = Σ E^{26}_T(−q)[P′_T]` (26's
   Cartan data + class of L); for the canonical-basis clause cite an independent computation (this report: 3 cases) or a
   proof.
2. **E2 (serious; proof gap).** §5.1 Status, §7 "Proved": canonical-basis theorem for the non-cyclotomic `T̃` is not in
   WebCB/KIHRT. → Repair (1) or (2) of §1.2; until then state 27.1 as "(*) with `[P′_T]`; `= b_T` conditional on Webster's
   theorem for `T̃` (expected; verified in sl_4 ω_2, D_4 ω_1, sl_5 ω_2)".
3. **E3 (moderate; fitted constant).** §5.1 "[Sign corrected 08:59 …]": replace the data fit by the derivation from KIHRT
   Prop. 7.5's proof (extreme components `1` and `(−1)^N q_W^{−N}`) or from `dim_q e_c L = 1`.
4. **E4 (moderate).** §5.1 Status: write the transfer of `[L_co]` from `K_0(T^{(ω,ω*)})` to `K_0(T̃)` with KIHRT Lemma 4.36's
   Θ-twisted sesquilinear form.
5. **E5 (moderate).** §5.1 statement and §5.3 "So 23's P1 holds on the quantum-group side": the Ext-of-standards and
   hyperbolic-stalk readings of `d_{J,T}` are conjectural/computed → separate Observation; list the missing inputs
   (`[Δ_J] = P_{λ_J}` for the project's `Δ_J`; linearity for `Δ_J`; derived label map).
6. **E6 (moderate).** §9: circular computation; misattributed quotation; "Lusztig 27.3 from memory" → see §5 above.
7. **E7 (minor).** §0, §5.0, §5.3: describe the D_5 ω_5 run as a consistency check of 26's data and of [L], with public
   targets.
8. **E8 (minor).** §6.3 "established on the KLRW side" → "computed, given 26's family = B and P1".
9. **E9 (minor).** §6.1 proof of (27.6): cite Proudfoot Thm 4.3 / Rem. 4.4 and KWY's explicit T-equivariance; status →
   theorem (literature) for minuscule G/P via the P/B-bundle.
10. **E10 (minor).** §5.1 Status "m_s ↦ [Ae_s]" → `[Ae_s] = ∏[a]!·m_s`; state why the positive normalisation of 25.7 is the
    self-dual one.
11. **E11 (minor).** §0/§5.1 terminology "tensor-product KL polynomials" for coefficients of `b_T` in pure tensors → inverse
    KL polynomials.
12. **E12 (minor).** §0, §6.2: the lower bounds are conditional on (S), (R) *including* their KL Ext polynomials at the
    thresholds (i.e. on 23's model for those components).

---

## 8. Citation table

| source (version read) | what 27 attributes | what it says | verdict |
|---|---|---|---|
| Webster, KIHRT, arXiv:1309.3796 **v3**, Prop. 4.39 `tilde-iso` | `K_0(T̃) ≅ U^-⊗V(ω)⊗V(ω*)`, `[Ae_s] ↦ m_s` | `K^0_q(T̃^λ) ≅ U_q^{−,ℤ}⊗V_λ^ℤ`, `[P^κ_i] ↦ p^κ_i` (monomial vectors); Δ as in 27; `[A(i)] = q^i[A]`, degrees lowered | correct (convention: right vs left multiplication on `U^-` to be reconciled) |
| same, Prop. 7.5 `coev` (+ proof), Lemma 7.3 | `L_co` categorifies the invariant vector | yes, basis-free; proof gives the two extreme components incl. `(−1)^{2ρ^∨(λ)}q^{−2⟨λ,ρ⟩}`; cyclotomic `T^{(λ,λ*)}` | correct; contains 27's normalisation (not used by 27) |
| same, Lemma 4.36, Prop. 4.33 | "Euler form = q-Shapovalov form" | `dim_q Hom = ⟨Θ^{(ℓ)}p, p′⟩_Sha` (sesquilinear, Θ-twisted) | 27's description too loose (E4) |
| same, Prop. 5.6, Prop. 7.8 `sta-res` | (implicitly) standard modules ↔ pure tensors, BGG resolution | `[S^κ_i] = s^κ_i`; resolution of L_co by standards over the cyclotomic algebra, middle terms not explicit | supports the K_0 BGG form; not the Ext reading |
| Webster, "Canonical bases and higher representation theory", arXiv:1209.0051 **v5**, Thm 8.7, Cor. 8.10, Prop. 7.3, Cor. 2.4, Def. 1.7 | indecomposable projectives of `T̃` = canonical basis of `U^-⊗V⊗V*` | cyclotomic `T^λ` (dominant `λ_i`, symmetric, char 0); `V_λ`, `U̇`, `V_{−λ,μ}` (finite ADE); **not `T̃`** | **does not cover the claim** (E2) |
| Knutson–Woo–Yong, arXiv:1209.4146, Thm 1.1 | local product structure of Richardson varieties, G/P | yes, for G/P, "This isomorphism is T-equivariant" | correct; 27's caveat unnecessary |
| Proudfoot, arXiv:1712.01250, Thm 4.3, Rem. 4.4 | — (not cited) | IH Poincaré polynomial of Richardson varieties of G/B by KL polynomials, the shape of (27.6) | **should be cited** for (27.6) |
| Carter–Marsh, arXiv:math/0008050 | A_4 regions of linearity / tight monomials | yes | correct |
| Marsh, arXiv:math/0008040 | survey statements incl. "fewer and fewer tight monomials" | Xi/Reineke counterexamples in higher rank: yes; the quoted phrase: **not found** | quotation misattributed |
| Antor, arXiv:2308.16254 | canonical bases via pairing monomials, finite ADE | yes | correct |
| Bédard, Represent. Theory 8 (2004) | criterion for some monomials, simply laced | Robert Bédard, "On tight monomials…", 290–327 | correct (full name) |
| Lusztig, *Introduction to quantum groups*, 1.2.13, 3.1.4, 4.1, 14.2, 27.3 | conventions; characterisation of B for tensor products (27.3, "from memory") | conventions: consistent with my independent checks (Ψ² = 1, ΨF = FΨ, Θ_ν = (−v)^{ht ν}Σ b⊗b*); 27.3 is the Ψ + triangularity construction, not an almost-orthonormality characterisation | partly unsupported |

---

## 9. What I verified independently

All scripts are mine, in `checks/R27_*.py`; nothing is imported from `27_*.py`; no input from front 26 except where a
comparison with 26 is stated.

* **`R27_cb.py`** — Lusztig's canonical basis of `𝕍_0 = (f⊗V(ω)⊗V(ω*))_0` from the quantum group alone, exact arithmetic
  over `ℚ(v)`: `B(∞)_β` (β ≤ ν) as the divided-power monomials of norm `1 + O(v^{−1})` (P(β) independent ones found in every
  weight); `Θ_ν = (−v)^{ht ν} Σ b⊗b*` from the Gram matrix of `B(∞)_ν`; `Ψ(y⊗m) = Θ(ȳ⊗Ψ_M(m))`; canonical basis by
  triangularity w.r.t. `B(∞)⊗`(pure tensors). Built-in tests (all passed in every case): Ψ-matrix Laurent and unitriangular,
  `Ψ² = 1`, `Ψ(b_k) = b_k`, `Ψ(m_s) = m_s` for the monomial vectors of states (all states for sl_2, sl_4 ω_2; 400 for
  D_4 ω_1, sl_5 ω_2), `ΨF_i = F_iΨ`. The invariant vector is solved from `Δ(E_i)x = 0` (not assumed). Logs
  `R27_logs/cb_{A1_w1,A3_w2,D4_w1,A4_w2}.log`.

| case | dim 𝕍_0 | coefficients of `[L]` in B | terms by h; total | vs KLRW data, type by type |
|---|---|---|---|---|
| sl_2 ω_1 | 3 | non-negative polynomials, palindromic | 1,2,1; 4 | = (1+t)^1[2]_t (Prop. 27.2) |
| sl_4 ω_2 | 34 | idem | 1,6,10,24,18,24,10,6,1; **100** | **34/34** via 21's state labels (28 whole + 6 "summand of"); **34/34** via 23's KLRW characters (all 180 states) |
| D_4 ω_1 | 124 | idem | 1,9,26,35,83,76,94,76,83,35,26,9,1; **554** | **124/124** via characters (all 5040 states; 6 simples after 23's recorded offsets) |
| sl_5 ω_2 | 143 | idem | 1,10,21,57,77,129,102,129,77,57,21,10,1; **692** | **143/143** via characters (all 5040 states; 2 offsets) |

  (`R27_compare.py`, logs `compare_*.log`: the Ext attached to each matched simple is 23's label, and the multiset of
  (representative state, Ext) pairs of 23's labelled simples equals 21's `types.json` in all three cases, so the comparison
  is with 21's KLRW Ext polynomials.) **So Theorem 27.1 — canonical-basis clause included — holds type by type in these
  three cases, by a computation that uses neither the KLRW algebra nor front 26.** No case with complements was done.
* BGG form and positivity of all `d_{λ,k}` (pure tensors): all four cases.
* `R27_tight.py`: tight monomials (`m_s ∈ B`) = 26's whole states class by class (34/34, 124/124, 143/143 classes).
* `R27_support.py`: Observation 27.5′ on the true canonical basis (20/20, 35/35, 50/50).
* `R27_richardson.py`: (27.6) = Proudfoot/P(P/B) = 23's IP, Gr(2,4) 20/20, Gr(2,5) 50/50 (own KL polynomials of S_4, S_5).
* Timestamps of the held-out test (§3); algebra of Prop. 27.2, Lemma 27.3, Prop. 27.4.

---

## 10. What may be told to the authors of the papers as established

For a simply-laced minuscule pair `(ω, ω*)` over a field of characteristic 0, the following is a theorem modulo routine
write-up of two literature transfers: since the minimal projective resolution of the cup `L` is linear at every type
(25.7), its terms satisfy `[L] = Σ_T (Σ_h m_T(h)(−q)^h)[P_T]` in the Grothendieck group of the KLRW algebra `T̃`, and the
class of the cup is the invariant vector `[L] = Σ_λ (−q)^{ht(λ−w_0ω)} 1⊗v_λ⊗v′_{−λ}` of `V(ω)⊗V(ω*)` placed in
`U_q^-⊗V(ω)⊗V(ω*)` (Webster, *Knot invariants…*, Prop. 7.5 and its proof, transferred from the cyclotomic quotient to `T̃`),
with `q = v^{−1}`; so **the generating function of the multiplicities of `P_T` in the terms is the coefficient of `[P_T]` in
the invariant vector**, and in particular is palindromic. That `[P_T]` is Lusztig's canonical basis element — which makes the
formula computable inside the quantum group, with the terms per envelope given by the inverse tensor-product
Kazhdan–Lusztig polynomials — is expected from Webster's theorem but is not stated in the literature for the non-cyclotomic
algebra; it has been verified type by type, by an independent computation of Lusztig's canonical basis, in sl_4 ω_2,
D_4 ω_1 and sl_5 ω_2 (34, 124, 143 types). The further statements that these per-envelope coefficients are the Ext groups of
the standard modules and equal the hyperbolic stalks of the geometric model are supported by computations (six cups) but
not proved; and the formula does not by itself give the terms at the thresholds, because computing the canonical basis
there is as costly as front 26's computation.
