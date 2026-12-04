# R40 — referee report on `40_main_theorem.md` (the main theorem)

## RESUME NOTES

### CURRENT STATE (updated 2026-12-03 19:03 PST, clock) — **FINISHED; report complete (§§0–10). Nothing of mine is running (checked with `ps` at 19:03).**

History of the session:
- Started 2026-12-03 18:36 PST. Report skeleton created.
- 18:45: read README_FOR_PROVERS, CONVENTIONS, STATUS rows 24–40, and 40 in full (872 lines).
  First pass by hand: Lemma 40.2 proof checked line by line — correct (notes in §1, to be written);
  Thm 40.5(a),(c),(d) re-derived by hand — scalars agree (notes in §4, to be written).
- 18:50: §1 written (Lemma 40.2, 40.3, Cor. 40.4: all correct). Read 26 §7.1–7.1′ (26.12, 26.15, 26.16), 30 §§0–1,
  6–7, 21 Rem 1.1/1.2, 24 §1.1, R24 E1. Own test script `checks/R40_rescale_indep.py` written from my hand derivation
  (modes selftest / rel / expand / pushpull; three splits; six controls); prediction in its docstring before the runs.
- 18:47–18:56: batches 1–3 (`R40_parts/run_batch{1,2,3}.sh`: selftest+rel+controls; expand+pushpull; pushpull with
  run-free sources) ran under the watchdog, ≤ 0.21 GB each; markers `R40_logs/batch{1,2,3}.done`.
- 18:58: all three batches finished, every log "exit 0"; prediction held. Written: §1, §2 (clause table + literature
  list L1–L13), §3 (40.5, 40.6, 40.7, 40.7′, 36 §6′: all correct, small inaccuracies), §4 (derivation, test tables,
  reading of 40_rescale.py).
- 18:58–19:03: §5 (40.8, 40.9, the eight objects), §6 (31 dependency-table entries, the inconsistencies), §7
  (readability, suggested wording of Theorem 40.1), §0, §8 (errors E1–E8), §9 (repairs 1–11), §10 written.
- Scratch folder: `/private/tmp/claude-501/-Users-marco-Documents--research-klrw-project/74b900cf-f14a-404c-8ada-376dc11468cc/scratchpad/R40_parts/`.

---

## §0 Verdict table

| statement of 40 | verdict |
|---|---|
| Lemma 40.2 (linear minimal resolution of one simple ⇒ Koszul complex `B ⊗ K_•e_c`, any field, any `dim B_1`, `R = ker μ` of `B` itself) | **correct** [proved; checked line by line; per-vertex version true, three hand-checked quiver algebras, no counterexample possible]. One side slip (`Q_h ⊗_B B_0` for `B_0 ⊗_B Q_h`). Not new in substance: 21 Lemma 4.4 (R21) had the same statement without (F5); 40 says so |
| Lemma 40.3 (graded Morita reduction) | **correct** [standard] |
| Corollary 40.4 (certificate of 26.15 without (F4), (F5), self-dual family) | **correct** [proved]; "every family of 26 is self-dual" correct (reason slightly mis-cited) |
| Theorem 40.1 (1) types, positivity, indexing | **correct** (30, R30, R30b) |
| Theorem 40.1 (2) cover | **correct; tag wrong**: the leading-tensor identification is R29's argument written into 30 after R30/R30b (I re-derived it) |
| Theorem 40.1 (3) linearity, no (F4) | **correct** (30.10(b); R30, R30b) |
| Theorem 40.1 (4) Koszul form, any `dim B_1` | **correct** (40.2 + 40.3) |
| Theorem 40.1 (5) length, ends, palindromic | **correct** (25, 30) |
| Theorem 40.1 (6) multiplicities | **correct** (30.10(c)) |
| Theorem 40.1 (7) independence of the point | **correct** (40.5, 40.6) |
| "Unconditional modulo literature" (§2.6 list) | **correct, list slightly incomplete**: KIHRT Lemma 4.36 and the unresolved inclusion in KIHRT §5 (both recorded elsewhere in 40) are missing from §2.6; Lusztig's bar-involution facts (restated) enter clauses 2–5 through 30.10(a) |
| Theorem 40.5(a) isomorphism, any forest, any red labels, any ring with unit parameters | **correct** [re-derived by hand; independent test at the universal unit point, 8 cases, 3 splits, relation list + a list-free expansion test, all pass; 6 controls detected] |
| Theorem 40.5(b) other splits / roots | **correct** [tested] |
| Theorem 40.5(c) `g_s ↦ g_s`, `Φ_D ↦ m_D(p)Φ_D`, word-independent `m_D` | **correct** [tested on 2 398 push–pull elements, 598 with same-colour inversions]; **one wrong phrase**: "`x^δ` any dot monomial of degree `ℓ`" does not give an idempotent (e.g. `r^{−1}x_2ψ`); the transport identity itself holds for every monomial |
| Theorem 40.5(d) transported multigrading | **correct**; cosmetic: `½δ_ρ` (values in the grading group `⊗ ℤ[½]`, integral on each block), `u_c` without red strand has no degree |
| Cor. 40.6 (transport of structure) | **correct** |
| Cor. 40.7(a) `D_6 ω_1` at every non-zero point | **correct**; the side remark on `kosz26p1_A5_w3` inherits that file's weaker check status |
| Cor. 40.7(b) Laurent / any `ℚ`-algebra, transported complex | **correct** |
| Cor. 40.7(c) the seven stored Laurent complexes exact over `ℚ[params^{±1}]` | **correct** (26.16 at every prime + Lemma 40.7′), conditional exactly as 26.16 (literature, klrw's products); does not use 40.5 (40 §0 says it does) |
| Lemma 40.7′ (fibrewise exactness) | **correct** [standard] |
| 36 §6′ (Prop. 36.6, Cor. 36.7, Remark 36.8; the formula for `m_TU(p)`) | **correct** (agree with 40 §3.1) |
| CONVENTIONS §1 remark; 21 Rem. 1.2 / 24 §1.1 "full multigrading" | 40's verdicts **correct** (remark correct; "full multigrading" a wording slip, true only for the transported grading) |
| Lemma 40.8 (a) relaxation `δ ≥ k−1`, (b), (c) | **correct**; (c) cites faithfulness over `R` where a point is meant (one sentence) |
| Theorem 40.9 statuses (i)/(ii)/(iii) | **correct**; nothing computed is presented as proved; one table cell (Cor. 40.4 "verified in the eight objects") to qualify |
| §4.4 table of the eight objects | **correct**; "same" in rows 2–7 over-reads the `sl_4 ω_2` direct exactness check |
| §5.1 dependency table | 31 entries checked, **all correct** except: 26.15/26.16 "refereed R26b" (they are R26b's own lemmas, checked by 26's fixer; now re-checked here) and 30.10's cover remark (R29, not R30) |
| §5.2–5.3 inconsistencies in other files | **all confirmed**; none affects a proof |

**Is Theorem 40.1 a theorem, and modulo exactly what?** Yes. For every minuscule pair (`sl_n` all `ω_i`, `D_n`
`ω_1, ω_{n−1}, ω_n`, `E_6` `ω_1, ω_6`, `E_7` `ω_7`), every field of characteristic 0 and every point at which all of
`r_c`, `t_{cc′}` and `u_ω, u_{ω*}` are non-zero, clauses (1)–(7) hold, modulo: Webster's KIHRT (Defs 4.3–4.7, Prop. 4.16,
Lemmas 4.36, 4.37, Thm 4.38, Lemma 7.3, Props 6.21, 7.11, 8.3, §5), Webster's canonical-bases paper (Prop. 5.16, Thm 5.17,
Cor. 8.10, Thm 7.8, Lemma 8.9, Prop. 7.3, Prop. 1.10), Webster 1611.06541 (Lemma 2.34, `cor:pos-grading`, with base
change from `ℂ`), Webster 1409.4461 Thm 5.5, Brundan 2305.05122 (Lemmas 7.2, 11.1/11.2), Varagnolo–Vasserot Thm 4.5 (only
for the indexing by the canonical basis, the cover's leading tensor and clause (6)), Bao–Wang Thm 2.9, and Lusztig's
book through restatements (Fang–He, Bao–Wang) — all read in the TeX by project agents except Lusztig's book, VV's
geometric input and one inclusion in KIHRT §5 flagged as asserted without argument — and modulo the refereed project
results 30 (R30, R30b; the cover remark R29), 25 (R25), 24 (R24, R24b), 27 Thm 27.1(I)(b) (R27) and the identification
`A_1 ≅ T̃` (21 Rem. 1.2, R21/R24). The new steps of 40 (Lemmas 40.2, 40.3, Theorem 40.5, Cor. 40.6) are correct. Nothing
in the statement is stronger than the proof; the repairs are of tags, citations and wording (§9).

## §1 Lemma 40.2, Lemma 40.3, Corollary 40.4

### 1.1 Lemma 40.2 — verdict: **correct** [proved; checked line by line]

*Setting as stated.* `κ` any field; `B = ⊕_{m≥0} B_m`, `dim B_m < ∞`, `B_0 = ∏_{b∈I} κe_b` with `I` finite. These are
the right finiteness conditions: non-negativity and finiteness of `I` make every module in sight bounded below (needed
for the graded Nakayama step (P3)), and `dim B_1 < ∞` with `I` finite makes `dim e_bK_he_c < ∞` (needed for the
dimension comparison in "Equality" of (c)). With `I` infinite the argument still goes through as long as each
`e_bV^{⊗h}e_c` is finite-dimensional; this generality is not needed (in Theorem 40.1, `|I| = dim 𝕍_0 < ∞`).

*Conventions (left/right, product order, shifts).* I checked that the lemma is stated in the convention of the
project and is consistent with Lemma 40.3: modules are left modules; `B(b,b′) = e_bBe_{b′} = Hom(P′_b, P′_{b′})`, and
`a·a′` = "first `a`, then `a′`" is composition in that order, so `B = End(⊕P′_b)^{op}` has the same product as `gAg`;
`Be_c = ⊕_b Hom(P′_b, P′_c) = 𝔽(P′_c)`; `K_h(b) = e_bK_he_c` is a space of paths `b → c`; the differential
`β ⊗ v ⊗ k′ ↦ βv ⊗ k′` is right multiplication by `v ∈ B_1(b,b′)`, i.e. the map `P′_b⟨h⟩ → P′_{b′}⟨h−1⟩` "right
multiplication by `v`" of §1.4 (`Hom(Ag⟨o⟩, Ag′⟨o′⟩)_d = (gAg′)_{d+o−o′}`: a degree-`d` map sends the generator, in degree
`o`, to degree `o+d`, an element of `A`-degree `o+d−o′` — checked). `M⟨h⟩` has its generator in degree `h`; `K_h` sits in
internal degree `h`, so `𝒦_h = ⊕_b Be_b⟨h⟩ ⊗ K_h(b)`, matching `P′_b⟨h⟩ ⊗ K_h(b)` in Theorem 40.1(4).

*Proof, step by step.*
* (P1) exactness of `X ⊗_{B_0} −`, `− ⊗_{B_0} X` over the semisimple `B_0`, preservation of finite intersections
  (`Y ∩ Y′ = ker(M → M/Y ⊕ M/Y′)`) and `ker(f ⊗ id) = ker f ⊗ X`: correct.
* (P2) correct. (P3) graded Nakayama for bounded-below modules and "`B ⊗_{B_0} E → Q` is an isomorphism": correct
  (surjective: the cokernel `C` has `C = B_+C` by right exactness of `B_0 ⊗_B −` and is bounded below; split since `Q`
  is projective; the kernel `K` is a summand with `B_0 ⊗_B K = 0` and bounded below, so `K = 0`).
  *Slip (cosmetic):* the text writes `Q_h ⊗_B B_0 = Q_h/B_+Q_h` and `− ⊗_B B_0`; for left modules this must be
  `B_0 ⊗_B Q_h` (`B_0 = B/B_+` as a right module). The rest of the proof (`Tor^B_h(B_0, S_c)`, `B_0 ⊗_B −` applied to the
  bar resolution) uses the correct side.
* (a) The normalised bar resolution relative to `B_0` is a projective resolution of `S_c` (contracting homotopy well
  defined because `B = B_0 ⊕ B_+` as bimodules); after `B_0 ⊗_B −` the outer terms of `∂` vanish (`B_+` kills `B_0` on the
  right and `S_c` on the left); `(C_h)_h = V^{⊗h}e_c`, `(C_{h+1})_h = 0`, `(C_{h−1})_h = ⊕_i V^{⊗(i−1)} ⊗ B_2 ⊗ V^{⊗(h−1−i)}e_c`
  with the `i`-th term of `∂` landing in the `i`-th summand — so the kernel is the intersection of the kernels, and by
  (P1) it is `K_he_c`. With (P3) and minimality (`B_0 ⊗_B Q_•` has zero differential) this gives both claims of (a).
  Correct.
* (b) `V ⊗ K_{h−1} = ⋂_{i≥1} V^{⊗i} ⊗ R ⊗ V^{⊗j}` by (P1), hence the recursion; `d² = β·(μ ⊗ id)(k) = 0` (the vanishing
  takes place in `B_2 ⊗ K_{h−2} ⊆ B_2 ⊗ V^{⊗(h−2)}`, injective by flatness). Correct. (The case `h = 1` uses
  `K_1 := V`, defined in §1.5.)
* (c) Injectivity of `ι_h` (a cycle of internal degree `h` in `Q_h` is a boundary from `(Q_{h+1})_h = 0`), the embedding
  `j_h`, the inclusion `j_h(E_h) ⊆ R ⊗ V^{⊗(h−2)}` by naturality of `μ ⊗ −`, the induction into `K_he_c`, equality of
  dimensions from (a), and the chain isomorphism `id_B ⊗ j_•`: each step re-derived; correct. The converse is
  immediate.

*Is the per-vertex version true?* Yes, and the proof proves it. Nothing about the other simples is used: (a) is a
computation of `Tor^B_h(B_0, S_c)` for the one simple `S_c` (it holds for every simple, linear or not), and (c) uses only
exactness of `Q_•` and its linearity. The standard statement (Beilinson–Ginzburg–Soergel, *Koszul duality patterns in
representation theory*, J. AMS 9 (1996), §§1–2: `B` is Koszul iff `B_0` — i.e. every simple — has a linear resolution;
a Koszul ring is quadratic and its Koszul complex built from the quadratic dual resolves `B_0`) is about all simples at
once and identifies the complex with `B ⊗ (B^!)^*`; Lemma 40.2 is the vertex-wise statement with `K_•` built from
`R = ker μ` of `B` itself, and it neither needs nor implies quadraticity of `B` [lit: BGS cited from memory, section
numbers not re-checked; nothing in 40.2 depends on it].
Hand-checked small quiver algebras (orientation: `e_xBe_y` = paths `x → y`, `Be_c` = paths ending at `c`):
1. `3 →z 2 →y 1 →x c` with the *cubic* relation `zyx = 0`: `Be_c = ⟨e_c, x, yx⟩`; the resolution is
   `Be_3⟨3⟩ → Be_1⟨1⟩ → Be_c` (not linear); `R = 0`, `K_2e_c = 0`; (a) correctly predicts no generator of degree 2 in
   `Q_2`.
2. A degree-1 arrow `a: b → c` and a degree-2 generator `w: z → b` (B not generated in degree 1): `S_c` has the linear
   resolution `0 → Be_b⟨1⟩ → Be_c`; `V = ⟨a⟩` (plus other degree-1 arrows), `K_2e_c = 0`; `𝒦 = Q`. Correct.
3. The commutative square `a →β_i b_i →α_i c` (`i = 1, 2`), relation `β_1α_1 = β_2α_2`: `Q = Be_a⟨2⟩ → Be_{b_1}⟨1⟩ ⊕ Be_{b_2}⟨1⟩
   → Be_c`, `K_2e_c = R e_c = ⟨β_1⊗α_1 − β_2⊗α_2⟩`; with the two relations `β_iα_i = 0` instead, `K_2e_c` is 2-dimensional and
   `Q_2 = Be_a⟨2⟩²`; with no relation, `R = 0` and `Q_2 = 0`. Each agrees with the lemma. A Kronecker pair
   `b ⇉ c` (`dim B_1(b,c) = 2`) gives `Q_1 = Be_b⟨1⟩²`, `K_1(b)` 2-dimensional: (F5) is indeed irrelevant.
No counterexample exists: the lemma is a theorem in the stated generality.

### 1.2 Lemma 40.3 — verdict: **correct** [proved; standard]

Graded Morita theory with the graded progenerator `⊕_b P′_b`: each `Ae(s)` is a finite sum of shifts of the `P′_b`
(graded Krull–Schmidt, since `(e(s)Ae(s))_0` is finite-dimensional — basis theorem) — correct. `𝔽(P′_b⟨h⟩) = Be_b⟨h⟩`
and the action of a degree-`d` map by right multiplication: checked against §1.4 (above). `𝔽(L) = S_c`: for `b ≠ c` a
non-zero map `P′_b → L` would make `L` a quotient of `P′_b`, so `P′_b` would be a projective cover of `L` up to shift, hence
`≅ P′_c⟨j⟩`, impossible for distinct self-dual types; for `b = c`, `Hom(P′_c, L)_0` is a non-zero quotient of
`End(P′_c)_0 = κ`, and `Hom(P′_c, L)_d = 0` for `d ≠ 0` (`L⟨j⟩ ≇ L`). The text's "the head of `P′_b` is not a shift of `L`"
is this argument in one line; acceptable. Minimality over `A` (where `A` itself is not non-negatively graded) is
correctly taken as "`d(Q_h) ⊆ rad Q_{h−1}`", which the equivalence carries to `B_+Q_{h−1}`. No gap.

### 1.3 Corollary 40.4 — verdict: **correct** [proved]

I reread 26 Thm 26.12 and Lemma 26.15 (26 §7.1–7.1′). The proof of 26.15 uses (F1)–(F4) exactly through 26.12(a)
(progenerator, `B_0 = ∏κ`, `B_{<0} = 0`), 26.12(b) (linearity, in steps (iv), (v)) and 26.12(c) (the counts, in (iv));
conditions 1–4 are about the complex. Cor. 40.4 supplies (a) from Theorem 40.1(1) (a family of `dim 𝕍_0` pairwise
non-isomorphic self-dual indecomposables is the complete set of `P′_b`: two self-dual members of one shift orbit
coincide, since `P′⟨k⟩ ≅ P′ ⇒ k = 0`; count = rank `K_0`, 30 Thm 30.1(b)), (b) from 40.1(3) and (c) from 26 Lemma 26.6
applied in the self-dual normalisation. So the certificate holds without (F4), (F5) — correct.

On the claims of §2.4:
* "(F5) enters 26.12 only in (d)" — yes (26.12's proof of (d): "`V = B_1` (by (F5))").
* "(F4) enters only in (b), through 24 Lemma 24.3" — yes. "30 Cor. 30.10(b) proves linearity directly in the self-dual
  normalisation" — yes: its proof uses positivity of the self-dual normalisation (Cor. 30.8(a)) for the resolutions of
  `L` and of every simple `L_T` and the dimension equalities (CY), which are invariant under shifting `L` (both sides
  shift together). R30 (§"Cor. 30.10") and R30b (§"Part C notes": "(F4) no longer needed for 26.12(b): yes") confirmed
  this. Correct.
* "Every family of 26 is self-dual": for whole types `[P′_s] = m_s` is Ψ-invariant by Def. 30.0, so an indecomposable
  `P′_s` is the self-dual member (30.1(d′)). For 26's complements, 26 §7.1 (after R26, E3) gives
  `P′_s = P′_U ⊕ ⊕_T (P′_T)^{c_T}` with **integer** `c_T` (all summands unshifted), so `[P′_U] = m_s − Σc_Tb_T` is
  Ψ-invariant, hence `P′_U` is self-dual. (A cleaner reason, valid even with shifted summands: `P′_s` is self-dual, so
  the multiset of its indecomposable summands with shifts is `⊛`-stable; a summand that is alone in its shift orbit is
  then self-dual.) The sentence "with palindromic `c_T`" is right but the reference "30, Remark (i)" proves only the
  conditional "Ψ-invariant class ⇒ self-dual". Cosmetic.
* Nothing in 40 needs this for the stored files: Cor. 26.16 (used in §4.4 and Cor. 40.7(c)) runs through 26.15 with
  (F1)–(F4) verified by computation (R26b), not through Cor. 40.4.

## §2 Theorem 40.1 clause by clause

Read: 40 §§1–2 in full; 30 §§0, 1, 6, 7 (Thm 30.1, Cor. 30.8, Lemma 30.9, Cor. 30.10 with its proof and the remark
after it); 26 §7.1–7.1′; 25 §0.0; 24 §1.1, Prop. 24.1; 21 Rem. 1.1–1.2; the literature tables of R24, R25, R30, R30b,
R33 and STATUS rows 24–40.

**Hypotheses.** `g` simply-laced of finite type, `ω` minuscule, `κ` any field of characteristic 0 (not necessarily
algebraically closed: 30.1 and 25.6 are stated for every such field, the geometric inputs being passed from `ℂ` by
base change, 24 §3.1 / R24 E5), `p` with **every `r_c` (all colours), every `t_{cc′}` (both orientations of every edge)
and `u_k` for the two red colours `k, k*`** in `κ^×` (`u_c` for other colours does not occur). That is exactly the set of
parameters that Theorem 40.5 needs to be units. The grading is the `q`-grading (= Webster's grading for minuscule
labels, 24 §1.1, checked by R24). Modules: left graded modules; KIHRT's right-module statements are transported by the
flip `⋆` (30 §1.1), and the cup is characterised by the two-sided ideal `Γ_+ + Γ_−`, so the side does not matter for it.
The passage to the literature's algebra: `A_p ≅ A_1` (Theorem 40.5) and `A_1 ≅ T̃` (21 Rem. 1.2 / 24 §1.1, R24 E1) — see
§3.1 for why this is sound for every sign convention of `T̃`.

| clause | source | hypotheses of the source met? | anything used beyond the source? | verdict |
|---|---|---|---|---|
| (1) types, positivity, `B_0 = ∏κe_b`, absolute indecomposability; indexing by `𝔹_0` | 30 Thm 30.1(b),(c),(d′), Cor. 30.8(a) | yes (any admissible `Q`, char 0, through `A_p ≅ T̃`) | local finiteness from the basis theorem (01 A.5 / KIHRT 4.16) | **correct** |
| (2) `L` head of `P′_c` in degree 0, `L^⊛ ≅ L`; the cover = canonical basis element with leading tensor `1⊗v_{w_0ω}⊗v′_{ω*}` | 30 Cor. 30.10(a); the remark after 30.10 | yes | — | **correct; tag inaccurate**: the remark identifying the cover's class was written into 30 by the R29 fixer (2026-12-01, "[after R29, P-30.1]"), *after* R30/R30b; its argument is R29's (§3.1–3.3, R29 table V12). I re-derived it: in `(−q)^Nx = Σ_T E_T(−q)b_T`, `E_T(0) = δ_{Tc}`, `b_T ∈ e_T + qℤ[q]S`, so the `q⁰`-part gives `e_c = 1⊗v_{w_0ω}⊗v′_{ω*}` — correct. Tag should read "R29 (and this report)", not "R30, R30b" |
| (3) linearity in the self-dual normalisation | 30 Cor. 30.10(b) | yes | no (F4) — confirmed by R30, R30b and by me (§1.3) | **correct** |
| (4) Koszul form, any `dim B_1` | Lemmas 40.2, 40.3 + (1)–(3) | yes (`B` as in 40.2 by (1); `𝔽(L) = S_c` by (2)) | — | **correct** (new proof, checked §1) |
| (5) `pd L = 2N`, end terms, palindromic | 25 Thm 25.6, Cor. 25.7; 30 Cor. 30.10(b),(d) | yes; the end-term computation (`Ext^{2N}(L, L_b⟨m⟩) ≅ Hom(L_b, L⟨2N−m⟩)^*` by (CY)) is valid with `L` and all `L_b` in degree 0, i.e. in the self-dual normalisation | — | **correct** |
| (6) multiplicities from the invariant vector | 30 Cor. 30.10(c) + 40.2(a) | yes | — | **correct** |
| (7) independence of the point | Theorem 40.5, Cor. 40.6 | yes | — | **correct** (as a statement about the graded complex: `Θ` preserves the `q`-grading and `Θ_*` commutes with shifts) |

**Is anything in the statement stronger than its proof?** No. Two precision points: (i) "`⊛`-self-dual" for a projective
needs the duality on projectives, `P^⊛ := Hom_A(P, A)` made a left module through `⋆` (30 Prop. 30.3(iii), WebCB Lemma
1.3); 40 §1.4 defines `⊛` only as `D(−)` with `⋆`, which is the duality on finite-dimensional modules (repair). (ii)
Clause (4) writes `K_0 = κe_c`; §1.5 defines `K_0 := B_0` — read `K_0e_c = κe_c`.

**"Modulo literature", spelled out.** Every literature input of Theorem 40.1, through the results it cites, with what
was read (by whom). "Read" = read in the arXiv TeX by the named project agent; nobody outside the project has checked
anything. I re-read none of the sources (no web access was needed for the verdicts; see §10).

| # | statement used | where it enters | read by | not checked |
|---|---|---|---|---|
| L1 | KIHRT (Webster, arXiv:1309.3796 v3) Defs 4.3–4.7 (`T̃`, `T^λ`, violating ideal), Prop. 4.16 (basis of `T̃`) | definitions; 30, 25 | 30, R30, R25 (4.16: number only) | the project's 01 Thm A.5 is an independent proof of the basis theorem (R01) |
| L2 | KIHRT Lemma 7.3 (`L_co` the unique simple of `T^{λ,λ*}_0` killed by all `E_i`; head of `P_{i_λ}`) | 24 Prop. 24.1 (definition of `L`), 30.10(a), 40.6 | R24, R24b, R25 (statement and proof) | — |
| L3 | KIHRT Prop. 6.21 (Serre functor), Prop. 7.11 (braiding of `L_co`), Prop. 8.3 (proof: `gl.dim T^+ < ∞`), Thm 8.11 | 25 Thm 25.6 (self-duality, the shift `2N`) | R25 | R25 found Thm 8.11's proof is one line and depends on 7.11 (repaired in 25) |
| L4 | KIHRT Lemma 4.36 (cyclotomic Euler form), Lemma 4.37, Thm 4.38 (`K_0(T^λ) ≅ V_λ`) | 30 Thm 30.1(b) (the map `κ`); 27 Thm 27.1(I)(b) (`κ[L] = (−q)^Nx`) → 30.10 | 30 (4.36–4.39), R30 (4.37, 4.38), R27 (4.36) | **4.36 is missing from 40 §2.6** (it is in 40's dependency table) |
| L5 | KIHRT §5 (standard modules: Def. 5.4 / Prop. 5.3, Props 5.6, 5.7, 5.21, 5.26, Thm 5.8, Lemma 5.19, Cor. 5.24) | Prop. 30.7′ → 30.1(c) → indexing (1), cover (2), (6) | 30 fixer, R30b | the support statement asserted in KIHRT is proved in 30 as Lemma 30.7‴; **one inclusion in KIHRT's standard-filtration proposition is asserted without argument** (flagged by 30's last fixer, unresolved; listed in 40 §6 but not in §2.6) |
| L6 | WebCB (arXiv:1209.0051 v5) Prop. 5.16, Thm 5.17 (unique self-dual shift), Cor. 8.10 (mixedness of the cyclotomic quotients, any `Q`, char 0), Thm 7.8, Lemma 8.9, Prop. 7.3, Prop. 1.10 | 30.1(d′) (positivity, self-duality), 30.1(c) | 30, R30 | WebCB Thm 7.4 (a sketch) is bypassed by Prop. 30.7′ |
| L7 | Varagnolo–Vasserot (arXiv:0901.3992) Thm 4.5 (indecomposable projectives of KLR algebras = canonical basis; geometric `Q`, char 0) | Prop. 30.7′ → 30.1(c) | 30 (statement and §4.7) | the geometric input (§§1–3, Thm 3.6, Lemma 4.8) |
| L8 | Bao–Wang (arXiv:1403.0039) Thm 2.9 (tensor-product canonical bases); Lusztig's book 14.4.11, 24.1.2, 27.3.1–27.3.6, the definition of `V(λ)` — via Fang–He (arXiv:2510.12154 v2) §1 and Bao–Wang §2 | 30.1(a),(c); Lemma 30.9 | 30 (Bao–Wang, Fang–He) | **Lusztig's book not read by anyone** (restatements only) |
| L9 | Webster arXiv:1611.06541: Lemma 2.34 (graded triangular basis), `thm:steadied`, `thm:wKLR`, `prop:ext-algebra`, **`cor:pos-grading`** (positivity, stated over `ℂ`) | 24 Thm 24.2 (positivity in Webster's normalisation) → 24.6, 25.7; 24 Thm 24.4 → 25.6 | 24, R24, R24b, R25 | base change from `ℂ` to `κ ⊇ ℚ` argued in 24 (R24 E5) |
| L10 | Webster arXiv:1409.4461 Thm 5.5 (`T^λ` Koszul for minuscule labels), §5.1 (reduced weighted KLR `= T̃`) | 24 Thm 24.5 → 24 Prop. 24.6 → the shift `2N` in 25 | R24 | R25: replaceable by KIHRT's explicit shift + positivity |
| L11 | Brundan arXiv:2305.05122 v2: Lemma 7.2 (homological epimorphism `A → T^+` with L9's Lemma 2.34), Lemma 11.1/11.2 (`pd L < ∞`) | 24 Thm 24.4, 25 Prop. 25.5 → 25.6 | R24, R24b, R25 | — |
| L12 | identification `A_1 ≅ T̃` ("the project's algebra is literally the KLRW algebra …"); conventions matched through `⋆` (30 §1.5) | everywhere the literature is applied | 21 Rem. 1.2 (R21), 24 §1.1 (R24 E1), 30 §1.1, §1.5 (R30) | not written out relation by relation against KIHRT Def. 4.5; with Theorem 40.5 only the *shape* of Webster's relations matters (§3.1) |
| L13 | standard algebra: graded Krull–Schmidt (Hom-finite Karoubian), graded Morita theory, the normalised relative bar resolution, Nakayama | Lemmas 40.2, 40.3 | — | standard; proofs written in 40.2 where needed |

Not used by Theorem 40.1 (only by Theorem 40.9 or §4.4): Kleshchev–Ram, Leclerc, BKM, McNamara, Papi, Rosso (33);
Björner–Brenti, Geck–Pfeiffer (26, 38); KTWWY (24 Prop. 24.1 steps 5–6, counts only). Earlier refereed project results
used: 30 (R30, R30b; the cover remark: R29), 25 (R25), 24 (R24, R24b), 27 Thm 27.1(I)(b) (R27, with 30's after-R30
transfer), 26 Lemma 26.6 (R26) for Cor. 40.4 only, and 21 Rem. 1.2 (R21).

**Answer: Theorem 40.1 is a theorem for every minuscule pair** — `sl_n` (all `ω_i`), `D_n` (`ω_1, ω_{n−1}, ω_n`),
`E_6` (`ω_1, ω_6`), `E_7` (`ω_7`) — over every field of characteristic 0 and at every point with all of `r_c`, `t_{cc′}`,
`u_k, u_{k*}` non-zero, **modulo** L1–L11 above (the TeX of the cited papers having been read by the project's agents
except Lusztig's book, VV's geometric input and one inclusion in KIHRT §5) and the refereed project results 30, 25, 24,
27(I)(b), 21 Rem. 1.2; the new steps of 40 (Lemmas 40.2, 40.3, Theorem 40.5, Cor. 40.6) are correct (this report).
Clauses (1) without the indexing, (3), (4), (5), (7) do not need L5, L7 or the existence of the canonical basis
(Bao–Wang Thm 2.9), as 40 says; but they **do** need part of L8: clause (2)'s "`L` in degree 0" (30.10(a), the `k = 0`
argument) uses Lemma 30.9 (Lusztig 24.1.2 as restated by Fang–He; Lemma 30.5(c), i.e. Lusztig 27.3.6 via Bao–Wang
§2.3, and WebCB Prop. 7.3) and 27 Thm 27.1(I)(b) (KIHRT Lemma 4.36), and clauses (3)–(5) are stated with `L` in that
degree. 40's sentence "clauses 1 (without the indexing), 3, 4, 5, 7 do not [use 30.1(c)]" is correct as stated, but the
reader should not infer that they avoid all quantum-group input: Lusztig's bar involution (restated, book not read)
enters through 30.10(a).

## §3 Theorem 40.5 and its corollaries

### 3.1 Theorem 40.5 — verdict: **correct**, with three small inaccuracies [proved; re-derived §4.1; tested §4.2–4.3]

* (a) **Correct.** My derivation (§4.1) gives exactly 40's scalars and shows that every relation is satisfied, the
  triple-point defects automatically once the dot rules and bigons are. Every relation of CONVENTIONS §3 is covered:
  the two dot rules for equal colours, the bigons in both orders (adjacent, black–red of the same colour, all others),
  both triple-point defects, and the exact relations. Over a ring `S` the units needed are every `r_c`, both `t_{cc′}`,
  `t_{c′c}` of every edge, and `u_k` for each red colour `k`; Remark (1) says this. Inverse: correct (inverse scalars;
  or surjectivity + equal finite ranks of free graded pieces).
* (b) **Correct.** Any factorisation of `A_{cc′}`, `B_k` over the two orientations and any root works (§4.1); tested with
  three splits and three non-default roots (§4.3).
* (c) **Correct as a transport statement; one inaccurate phrase.** `F_p(r_c^{−ℓ}x^δψ_{w_0}) = r_c^{−ℓ}x^δψ_{w_0}` holds for every
  monomial `x^δ` of degree `ℓ` and every reduced word, but the theorem calls `e_{c,k} = r_c^{−ℓ}x^δψ_{w_0}` with "`x^δ` *any* dot
  monomial of degree `ℓ`" the divided-power idempotent, and that is false: on `(c,c)`, `ψx_2 = x_1ψ − r_c`, so
  `(x_2ψ)² = x_2(x_1ψ − r_c)ψ = −r_c·x_2ψ` and `r_c^{−1}x_2ψ` is not idempotent (its negative is); `x_1x_2x_3ψ_{w_0}` is not an
  idempotent multiple either. Should read "for any monomial `x^δ` of degree `ℓ`; in particular for the divided-power
  idempotents (`δ = (k−1, …, 1, 0)`, 26 Def. 26.1)". No consequence (26, 32, 36, 38 use `x^ρ`). The formula for `m_D(p)`
  and its word-independence: correct (§4.1), tested in 16 runs on 2 398 non-zero push–pull elements (two splits, so not
  all distinct), each with two reduced words of `d`, 598 of them with same-colour inversions (§4.3).
* (d) **Correct**, with two cosmetic points: `½δ_ρ` makes `deg_T` take values in the grading group `⊗ ℤ[½]` (integral on
  each `e(s)A_1e(t)`, unstated); `R^±` should contain `u_c` only for colours carrying a red strand (otherwise `u_c` has
  no degree in CONVENTIONS §4). The "consequence" (homogeneous elements are Laurent monomial × `F(integral element)`)
  and the flow argument: correct.
* Remarks (1)–(3): correct. (2) — `F_p` need not commute with the flips, yet preserves the self-dual normalisation
  because self-duality of an indecomposable is Ψ-invariance of its class (30 Thm 30.1(d′)) — correct. I add the reason
  this is intrinsic: any degree-preserving anti-automorphism fixing every `e(s)` induces on `K_0` the antilinear map
  fixing every `[Ae(s)]`, i.e. Ψ (transported by `κ`), so "self-dual" does not depend on which such flip is used.

**On the identification `A_p ≅ T̃` (used by 30, 25, 24, hence by Theorem 40.1).** 40 cites 21 Rem. 1.2 / 24 §1.1 (R24 E1)
for `A_1 ≅ T̃` "for some admissible `Q`". Nobody in the project has written Webster's relations (KIHRT Def. 4.5) out
against 01 Def. A.1′ sign by sign (30 §1.1 summarises them; R24 E1 says the project's algebra "is literally the KLRW
algebra with `Q_{cc′} = t_{cc′}u + t_{c′c}v`, nilHecke constant `r` and red bigon `ux`"; 01 Rem. A.5″ checked Rouquier's
conventions). Theorem 40.5 makes the signs irrelevant: it suffices that `T̃` is the project's algebra at **some** unit
point (any nilHecke sign, any `Q` of the form `au + bv` with `a, b` units, any red-bigon unit) — then it is `≅ A_p` for every
non-zero `p`. The braid defects are not extra data: in an algebra with this basis theorem and a faithful polynomial
representation of the usual shape they are forced by the dot rules and bigons (they are computed from the operators).
This is the standard argument, and I find the identification sound; but I did not read KIHRT Def. 4.5 myself, so the
residual input is exactly "Webster's `T̃` has relations of the project's shape at some unit point" (R24 E1, 30 §1.1). It
should be said in one sentence in 40 §2.5 (repair list).

### 3.2 Corollary 40.6 — verdict: **correct** [proved]

Transport of structure along `Θ = F_{p′}F_p^{−1}`. `Θ_*(P′_b) ≅ P′_b`: `Θ_*` sends `[A_pe(s)]` to `[A_{p′}e(s)]`; the maps `κ`
of 30 are `ℤ[q^{±1}]`-linear into a torsion-free module and agree on the `[Ae(s)]`, which span `K_0 ⊗ ℚ(q)`, hence agree;
an indecomposable is determined by its class (graded Krull–Schmidt). `Θ_*(L_p) ≅ L_{p′}`: `Θ_*(L_p)` is simple and killed by
`Γ_+ + Γ_−` (generated by idempotents fixed by `Θ`); 40 cites 24 Prop. 24.1 at `p′` for uniqueness — this could also be
transported from `p` (`Θ_*` is a bijection between the simples killed by `Γ_±` at the two points), which is what justifies
"no literature invoked at `p`" in Cor. 40.7(a); as written, 24.1 is invoked at `p′`, harmless.

### 3.3 Corollary 40.7 and Lemma 40.7′ — verdict: **correct** [proved]

* (a) `D_6 ω_1` at every non-zero point of every field `κ ⊇ ℚ`: correct, by Cor. 40.6 from R36's verdict at `p = 1`
  (components `F_p(c·Φ^{(1)}_{TU}) = c·m_{TU}(p)Φ^{(p)}_{TU}`, 40.5(c)). *Inaccuracy:* "the same applies to the
  parameters-1 file `kosz26p1_A5_w3.json(.gz)`" presupposes that this file is the minimal resolution at `p = 1`; by 26
  §7.1′ its `d² = 0` was re-checked by a referee only on R26's 300-source sample (the full check is the author's), so the
  transported statement inherits that status. Harmless (superseded by the Laurent file), but should be qualified.
* (b) Over a commutative `ℚ`-algebra `S` with a unit point: correct. `X ⊗_ℚ S` is exact in positive degrees (`S` is flat
  over the field `ℚ`); `L_S = F_{p*}(L_1 ⊗ S)` is free over `S` in each state and degree; the fibre argument
  (`L_1 ⊗_ℚ κ` is simple: its composition factors are cups, each non-zero at `e(s_c)`, and `dim e(s_c)L_1 = 1` because `L_1`
  is the head of exactly one indecomposable summand of `Ae(s_c)`, R29 §3.1, 30 Cor. 30.10(a)) is correct.
* (c) The seven stored Laurent complexes over `S = ℚ[params^{±1}]`: correct. I checked: (i) `S` is Noetherian; (ii) every
  `e(s)F_{h,d}` is finitely generated projective over `S` — for whole types `g_T` is a product of `r_c^{−ℓ}x^δψ_{w_0}`, and
  for the complements of `sl_6 ω_3`, `D_5 ω_5` 26's (s6) gives `M = D_αM_0D_β` with `M_0` invertible over `ℚ`, so `M^{−1}`
  and hence `g_U` have Laurent coefficients, and `A_Sg_U` is a summand of the free `A_Se(s_U)`; (iii) the complex
  `e(s)F_{•,d}` is bounded (`0 ≤ h ≤ 2N`) because the differential is right multiplication and preserves `e(s)` and the
  internal degree; (iv) for every prime `𝔭`, `κ(𝔭) ⊇ ℚ` and the image of the parameters is a non-zero point, so 26
  Cor. 26.16 (stated for every field `⊇ ℚ` and every point of `(κ^×)^m`, generic point included) gives exactness of the
  fibre in positive degrees. Lemma 40.7′ (induction on the length; split injectivity of `d_n` over each `S_𝔭` from a unit
  maximal minor; `Q = coker d_n` finitely generated and locally free, hence projective; homology and fibres unchanged in
  degrees `≤ n−1`) is a correct proof of the standard fact (closed points would already suffice). So the stored
  complexes are exact in positive degrees over `ℚ[params^{±1}]`, `H_0` is projective over `S` in each state and degree, and
  its fibres are the cups. The ring is the Laurent ring **over `ℚ`** (nothing over `ℤ`: the coefficients `c_{xy}` are
  rational and the literature is characteristic 0). The input is exactly 26.16's: (F1)–(F4) and `[q¹]C′ ≤ 1` for these
  files (computed), the static facts (s1)–(s6) verified by R26b for exactly these seven files, Theorem 26.12's literature,
  and **klrw's products** (R26b: the one computational input not reproduced outside klrw). 40's §4.4 lists these
  correctly.
* *Misattribution (cosmetic):* 40 §0 ("Results in brief", (2)) says Theorem 40.5 "makes the stored Laurent complexes
  resolutions over the Laurent ring itself". Cor. 40.7(c) does not use Theorem 40.5 at all; it is 26.16 + Lemma 40.7′.
  Only (b) (for `D_6 ω_1`) uses 40.5.

### 3.4 36 §6′ (Prop. 36.6, Cor. 36.7, Remark 36.8) — verdict: **correct** (agree with 40 §3.1)

I read 36 §6′ (lines 506–625). The scalars are 40's with `λ_1 = 1` at the root `1` (both red strands of colour 1, so
`B = 1/u_1`). The relation-by-relation proof is the computation of §4.1. **The formula for `m_TU(p)`** — "the product of
`ν(left label, right label)` over the letters of the two words `ψ_d`, `ψ_{w^U}`, each read at the state reached" — is
correct and equals 40's `m_D(p)` (each letter of a reduced word crosses one inverted pair, left strand on the left; the
letters of `ψ_{w^U}` cross equal colours and give `μ_c`). Prop. 36.6(a) (only runs of length ≤ 2 in `D_6 ω_1`) and (c)
correct. Cor. 36.7: the four conditions transport as written; its condition (3) argument uses the basis `{Φ_TU}` of the
one-dimensional `B_1(T,U)` (true in `D_6 ω_1`, computed) — 40's remark that the basis-free form needs nothing is right.
Remark 36.8: correct; strengthened by 40.7(b) (exactness over every `ℚ`-algebra with unit parameters, for the transported
complex `F_*(X ⊗ S)`). My push–pull test (§4.3) checks `F(Φ^{(1)}_D) = m_D(p)Φ^{(p)}_D` directly, which is the content of
Prop. 36.6(b) for general types.

## §4 Independent derivation and test of the rescaling

### 4.1 Derivation by hand (before reading `40_rescale.py`)

Look for `F: A_1 ⊗ S → A_p`, `e(s) ↦ e(s)`, `x_{q,s} ↦ λ_{s_q}x_{q,s}`, `ψ_{i,s} ↦ ν(s_i,s_{i+1})ψ_{i,s}` (labels read at the
left state of the crossing, left label first). A word of generators read from `s` goes to (product of the letters'
scalars) × (the same word). Conditions, relation by relation of CONVENTIONS §3 (the relations of `A_1` are those of `A_p`
with every parameter 1):
* far commutation, dots commuting with each other and with crossings of other strands, and dots sliding through crossings
  of different colours or black–red: both sides carry the same scalars (a dot keeps its strand hence its colour; the two
  far crossings involve the same ordered label pairs on both sides). **No condition.**
* the two same-colour dot rules on `(c,c)`: image of `x_iψ_i − ψ_ix_{i+1} − e` is `λ_cν(c,c)r_c e − e`; image of
  `ψ_ix_i − x_{i+1}ψ_i − e` (the dot `x_i` after the crossing is again of colour `c`) is the same. **`ν(c,c) = μ_c := 1/(λ_cr_c)`.**
* bigons, ordered pair `(a,b)`: `ν(a,b)ν(b,a)Q^{(p)}_{ab}(x_i,x_{i+1}) = Q^{(1)}_{ab}(λ_ax_i, λ_bx_{i+1})`. Equal colours: `0 = 0`.
  Adjacent: `Q^{(p)}_{ab} = t_{ab}x_i + t_{ba}x_{i+1}`, `Q^{(1)} = x_i + x_{i+1}`, so **`ν(a,b)ν(b,a) = λ_a/t_{ab} = λ_b/t_{ba}`** — the
  same condition for `(b,a)`; in particular `λ_b/λ_a = t_{ba}/t_{ab}`. Black `k` with red `k`, either order:
  **`ν(k,W)ν(W,k) = λ_k/u_k`**. Other pairs: `Q = 1` on both sides, **`ν(a,b)ν(b,a) = 1`** (take both 1).
* triple points: in `ψ_iψ_{i+1}ψ_i` and in `ψ_{i+1}ψ_iψ_{i+1}` on `(a,b,a′)` each pair of strands crosses once with the
  initially left strand on the left (pairs `(a,b),(a,a′),(b,a′)`), so both words get `ν(a,b)ν(a,a′)ν(b,a′)`, and the
  defects must satisfy `ν(a,b)ν(a,a′)ν(b,a′)C^{(p)} = C^{(1)}`. `(c,c′,c)`, `c ∼ c′`: `(λ_c/t_{cc′})·μ_c·r_ct_{cc′} = 1` —
  **automatic** from the previous conditions. `(k,W_k,k)`: `(λ_k/u_k)·μ_k·r_ku_k = 1` — automatic. All other triples
  (including `(c,c,c)`, `(c,c,c′)`, `(c,W_k,c)` for `c ≠ k`) have `C = 0` on both sides; triples with two red strands
  involve a forbidden red–red crossing and carry no relation.

So the solutions are: a function `λ` on colours with `λ_{c′}/λ_c = t_{c′c}/t_{cc′}` on every edge — on a forest, determined
by its values at one root per component (40's `λ_ρ = 1`; any unit would do) —, `μ_c = 1/(λ_cr_c)`, and for each edge and
each red colour **any** factorisation of `A_{cc′} = λ_c/t_{cc′}` (resp. `B_k = λ_k/u_k`) into the two orientations; the
other crossings get scalars with product 1 (40 takes 1, 1). This is **exactly** 40's Theorem 40.5(a),(b) (40 puts `A` on
`a < b` and `B` on (black, red); any other split works). The units needed: every `r_c`, every `t_{cc′}` with `c ∼ c′` —
both orientations, since `λ` uses their ratio and `A` uses `t_{cc′}` —, and `u_k` for every colour `k` carrying a red strand.
`u_c` for colours without a red strand, and `t`'s of non-adjacent pairs (there are none in `R`), never occur. No square
roots, no characteristic assumption, no condition on `S` beyond these units. **The inverse** `G` (inverse scalars) is
well defined by the same identities read backwards (it is the map of the same form from the point `p` to the point `1`,
with `λ′ = λ^{−1}`, etc.); `GF = id`, `FG = id` on generators. Over a ring, the alternative argument of 40 §3.1 (surjective
`S`-linear map between free modules of the same finite rank in each graded piece `e(s)·_d·e(t)` is bijective) is also
valid.

*Images of the standard elements.* A divided-power factor `e_{c,k} = r_c^{−ℓ}x^δψ_{w_0}` on a run of `k` strands of colour `c`
(`ℓ = k(k−1)/2`, `deg_x x^δ = ℓ`, `ψ_{w_0}` with `ℓ` letters, all of colour `c`): `F(x^δψ_{w_0}) = λ_c^ℓμ_c^ℓ x^δψ_{w_0} =
r_c^{−ℓ}x^δψ_{w_0}`, which is `e^{(p)}_{c,k}` — so `F(g^{(1)}_s) = g^{(p)}_s` whatever `δ` and reduced word are used, as long as the
same are used at both points. For `Φ_D = g_sψ_dψ_{w^t}g_t`: a reduced word of `d` crosses each inverted pair exactly once,
the strand starting on the left being on the left before the crossing, and no other pair; so its scalar is
`Π_{p<q inverted} ν(s_p, s_q)`, independent of the reduced word; `ψ_{w^t}` contributes `Π μ_c` over its letters. This is 40's
`m_D(p)`. (The element `Φ_D` itself may depend on the reduced word of `d` when `d` has same-colour inversions — 32 R11,
38 Prop. 38.8 — but `F` maps the element built with a given word at `1` to `m_D` times the element built with the same
word at `p`; 40.5(c) says exactly this.)

*Gradings.* `deg λ_c = δ_ρ − δ_c` (induction along the tree); the multidegree of `m_y·y` for each generator is
`n(y)(q + ½δ_ρ) + J`, with `J = ±(½δ_ρ − ε_e)` for a crossing that changes `N_e` by `∓1`, as 40 says; re-derived for all six
kinds of generator. Note that `½δ_ρ` is a half-integral vector: `deg_T` takes values in the grading group `⊗ ℤ[½]`; on each
`e(s)A_1e(t)` the half-integers cancel (`n(a) ≡ Σ_e |N_e(s) − N_e(t)|` mod 2), so `deg_T` is in fact integral, but the text
does not say so (cosmetic). The consequence ("every homogeneous element of `e(s)A_{R^±}e(t)` is a Laurent monomial times
`F(a)` with `a` integral") follows, using linear independence of the parameter degrees on a forest — the flow argument is
correct (coefficients of `r`, `u` vanish by the `σ_c`, `ε_{kW}` components; those of `t` form an antisymmetric
divergence-free flow, 0 on a forest). One imprecision: for a colour `c` without a red strand of colour `c`, `u_c ∈ R^±`
has no degree in CONVENTIONS §4 (there is no `ε_{cW}`); such `u_c` occur in no relation and should be left out of `R^±`.

### 4.2 Independent test [computed]

Script `checks/R40_rescale_indep.py` (my own code, written from §4.1 before reading `40_rescale.py`; imports `alg.py` and
applies `glue/patches.py` at runtime). klrw is run with `invertible_parameters=True`: the coefficient ring is the Laurent
ring `ℤ[r^{±1}, t^{±1}, u^{±1}]`, all parameters kept — so the target is the universal unit point and every test covers
all unit points of all commutative rings by base change; no denominators are cleared. Prediction (docstring, written
before the first run): every positive test passes for the splits `split40` (40's), `flip` (A on `a > b`, B on (red,
black)), `asym` (`ν(c,c′) = λ_c`, `ν(c′,c) = 1/t_{cc′}`, `ν(k,W) = λ_k`, `ν(W,k) = 1/u_k`) and for every root; every
control fails wherever it changes a scalar that occurs. Modes:
* `selftest`: my own enumeration of the relation instances of CONVENTIONS §3 at every state, checked with `F = id`
  against klrw at symbolic parameters (validates my relation list, defect signs included).
* `rel`: the image under `F` of every relation instance of `A_1` vanishes in `A_p`.
* `expand` — **a global test that does not depend on any relation list**: for random words `w` in dots and crossings
  (length 3–9, from random states), expand `w` in the basis of `A_1` (klrw product at symbolic parameters, then
  parameters → 1), apply `F` term by term (each dot `x_{c,n}` scaled by `λ_c`, each basis braid by the product of the `ν`
  along its stored reduced word) and compare with `scalar(w)·w` computed in `A_p`. A well-defined homomorphism must pass;
  this uses every relation that klrw needs to bring `w` to normal form.
* `pushpull`: `F(g^{(1)}_s) = g^{(p)}_s` (runs of length 2 and 3, `r_c^{−ℓ}x^δψ_{w_0}`), and for sampled pairs of states `(s,t)` and
  every run-minimal colour-preserving bijection `d: s → t`, with two reduced words of `d` (bubble sort from the left and
  from the right), `F(Φ^{(1)}_D) = m_D(p)·Φ^{(p)}_D` with 40's formula for `m_D` (term-by-term `F` as in `expand`).
  Controls: `m_D` without the `μ`-factor of `w^t`; `m_D` with `ν(s_q,s_p)` in place of `ν(s_p,s_q)`.
* Controls of `F` (with split40): `ctl_ratio` (edge ratio inverted in `λ`), `ctl_mu` (`μ = 1/r`), `ctl_B` (`B = 1/u`),
  `ctl_sign` (`ν(c,c) = −μ_c`), `ctl_double` (`A` on both orientations), `ctl_Apair` (`A_{cc′} = λ_{c′}/t_{cc′}`).

Cases (Sage labels; `D_4`: node 2 is the trivalent node): A3a `1 2 W2 1 3` (root 1), A3b `2 2 W2 1` (root 2), A3c
`2 2 2 W2 3` (root 3; a run of three next to a red of the same colour), A3d `W1 1 2 3 2 W3` (two red strands, 6
strands, root 2), D4a `1 3 W2 2 4` (red on the trivalent node, all three edges, root 2), D4b `2 1 W1 2 3` (red on a
leaf, triples `(2,1,2)`, `(1,W1,…)`, root 1), D4c `W1 2 1 2 4 W3` (two reds, 6 strands, root 4), D4d `1 1 W1 2`
(run next to a red of its colour, root 2). Further roots: D4a root 1, D4c root 2 (asym), A3d root 1 (flip).

### 4.3 Results [computed; logs `checks/R40_logs/<case>_<mode>_<split>.log`, every one ending "# watchdog: exit 0"]

Runs 18:47–18:56 (machine clock), each 5–40 s, ≤ 0.2 GB. Batch scripts `R40_parts/run_batch{1,2,3}.sh` in the scratchpad.

*Relations* (`selftest` and `rel`: instances passed / failed; controls: number of failing instances, "vac." = the control
changes no scalar that occurs in the case):

| case | states | selftest | rel split40 | rel flip | rel asym | ratio | mu | B | sign | double | Apair |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A3a | 60 | 1560/0 | 1560/0 | 1560/0 | 1560/0 | 72 | vac. | 24 | 54 | 78 | 78 |
| A3b | 12 | 180/0 | 180/0 | 180/0 | 180/0 | 14 | vac. | vac. | 16 | 14 | 14 |
| A3c | 20 | 520/0 | 520/0 | 520/0 | 520/0 | 24 | 60 | 30 | 60 | 30 | 30 |
| A3d | 180 | 5712/0 | 5712/0 | 5712/0 | 5712/0 | 252 | vac. | 120 | 144 | 264 | 264 |
| D4a | 120 | 3120/0 | 3120/0 | 3120/0 | 3120/0 | 144 | vac. | vac. | vac. | 144 | 144 |
| D4b | 60 | 1560/0 | 1560/0 | 1560/0 | 1560/0 | 102 | 60 | vac. | 60 | 108 | 108 |
| D4c | 180 | 5712/0 | 5712/0 | 5712/0 | 5712/0 | 252 | 144 | 60 | 144 | 264 | 264 |
| D4d | 12 | 180/0 | 180/0 | 180/0 | 180/0 | 12 | 16 | 14 | 16 | 14 | 14 |

Other roots: D4a root 1 (split40) 3120/0, D4c root 2 (asym) 5712/0, A3d root 1 (flip) 5712/0. The vacuous controls
are exactly the predicted ones (`μ`: the repeated colour is the root, or no repeated colour; `B`: the red colour is the
root; `sign`: no repeated colour). Every control is detected in at least four cases.

*Global homomorphism test* (`expand`, 150 random words per run, seed 7; "non-trivial" = the expansion has several basis
braids or a non-monomial coefficient, i.e. relations were used; "zero" = the word is 0 in `A_1`):

| case | non-trivial / zero | split40 | asym | controls (failing words of 150) |
|---|---|---|---|---|
| A3a | 38 / 9 | 0 fail | 0 fail | — |
| A3b | 56 / 17 | 0 | 0 | — |
| A3c | 42 / 27 | 0 | 0 | ratio 35, mu 22, B 32, sign 22, double 35 |
| A3d | 42 / 5 | 0 | 0 | — |
| D4a | 44 / 0 | 0 | 0 | ratio 44, double 44; mu, sign, B vacuous (0) |
| D4b | 52 / 14 | 0 | 0 | — |
| D4c | 42 / 5 | 0 | 0 | ratio 38, mu 6, B 10, sign 6, double 38 |
| D4d | 61 / 26 | 0 | 0 | — |

*Standard elements* (`pushpull`, batch 3 = logs `*_pushpull2_*`; 120 sampled pairs of states per run, half with a run
in the source; every run-minimal `d`; two reduced words of `d` each):

| case | split40: Φ tested (same-colour inv.) | asym | `F(g_s) = g_s^{(p)}` | `F(Φ^{(1)}) = m_DΦ^{(p)}`, both words | control `m_D` without `μ` | control `ν` reversed |
|---|---|---|---|---|---|---|
| A3a | 155 (35) | 156 (36) | pass | 0 fail | 25/25 ; 24/24 detected | 139/139 ; 135/135 |
| A3b | 151 (31) | 151 (31) | pass | 0 | 29/29 ; 29/29 | 131/131 ; 126/126 |
| A3c | 206 (86) | 204 (84) | pass (runs of 3) | 0 | 99/99 ; 99/99 | 195/195 ; 179/179 |
| A3d | 162 (42) | 157 (37) | pass | 0 | 18/18 ; 23/23 | 152/152 ; 148/148 |
| D4a | 60 (0) | 60 (0) | (no runs) | 0 | vacuous | 52/52 ; 50/50 |
| D4b | 155 (35) | 159 (39) | pass | 0 | 25/25 ; 21/21 | 143/143 ; 142/142 |
| D4c | 162 (42) | 157 (37) | pass | 0 | 18/18 ; 23/23 | 152/152 ; 142/142 |
| D4d | 151 (31) | 152 (32) | pass | 0 | 29/29 ; 28/28 | 130/130 ; 131/131 |

(Batch 2's `*_pushpull_*` logs are earlier, smaller runs of the same test, also all passing; for D4a they test nothing
— no runs — which is why batch 3 also samples run-free sources.) **Prediction held in every run.**

*Verdict of the test.* Theorem 40.5(a), (b), (c) hold in all eight cases at the universal unit point, for three splits
and several roots, including the trivalent node of `D_4` with a red strand on it (D4a) and on a leaf (D4b, D4c), runs
of three next to a red strand of their colour (A3c), two red strands (A3d, D4c), and push–pull elements with
same-colour inversions. The `expand` test confirms well-definedness independently of any relation list.

### 4.4 `40_rescale.py` read after my own test

* What it tests: `selftest` (its relation list against klrw at symbolic parameters, plus the two run idempotents) and
  `image` (the image of each relation instance of `A_1` vanishes in `A_R`, Laurent scalars cleared by one common
  monomial — legitimate, a monomial is a non-zero-divisor on the free `R`-module `A_R`). This does test Theorem 40.5(a)
  for the listed relations; completeness of the list relative to 01 Def. A.1′ rests on reading (mine agrees with it,
  and my `expand` test does not depend on a list). It does **not** test (c) (the images of `g_s` and `Φ_D`) — 40 proves
  (c) by hand; my `pushpull` test covers it. The `grading` mode is pure combinatorics (multidegree bookkeeping), adequate
  for (d).
* **The controls.** `ctl_split` is a **positive** control (the other orientation of `A`, `B`; Theorem 40.5(b) says it
  must pass) — it passes in all five cases, correctly. `ctl_mu`, `ctl_ratio`, `ctl_B`, `ctl_sign` are **negative**
  controls; the logs `rescale_A3a_ctl_mu`, `rescale_D4a_ctl_mu`, `rescale_D4a_ctl_sign`, `rescale_A3b_ctl_ratio`,
  `rescale_D4c_ctl_B` end in "RESULT: PASS" because the control changes no scalar that occurs there (A3a: the repeated
  colour 1 is the root, `λ_1 = 1`; D4a: no repeated colour; A3b: no adjacent pair; D4c: `B_1` at the root and no black 3).
  40's table records these five as "vacuous", not as passes, which is correct; I re-derived each vacuity. Every
  negative control is non-vacuous and detected in at least two of 40's cases (ratio 4, B 4, mu 3, sign 4), so the
  negative controls are adequate. A reader of the logs alone would see "PASS" for a negative control; the script could
  print "vacuous" (cosmetic).
* Its cases overlap mine in kind (trivalent node, red on the node, run of three, two reds) but not in the states; the
  two codes share only `alg.py`.

## §5 Lemma 40.8 and Theorem 40.9 (the explicit form)

Read: 40 §4; 38 §0 (definitions), Lemma 38.1 (statement), Cor. 38.7′ (with R38's note "holds for arbitrary states"),
Prop. 38.8; 37 Thm 37.3′; 32 Lemma 32.1, Prop. 32.4 (statements); 33 Thm 33.0; STATUS rows 32–38; R35's resume notes
(save point still 15:40 at 18:52).

### 5.1 Lemma 40.8 — verdict: **correct** [proved]

* (a) with the relaxation `δ ≥ k − 1`: correct. `dim Hom(P′_s, P′_t)_k = Σ_D [q^{k−δ(D)}]H_D` (26 Lemma 26.2, any two states);
  since `H_D ∈ 1 + q²ℕ[[q²]]`, a coset with `δ = k−1` contributes `[q¹]H_D = 0`, cosets with `δ > k` nothing, cosets with
  `δ = k` exactly 1 — so `dim = #{δ = k}`. The `Φ_D` with `δ(D) = k` lie in degree `k` (38 Lemma 38.1(c)) and are
  independent by the `≼`-triangularity of 38 Lemma 38.1(a),(b) (a `≼`-maximal `D` with non-zero coefficient is detected at
  the class `[d]`; classes of different double cosets are disjoint). The relaxation is genuinely new (38 Cor. 38.7′
  needs all `δ ≥ k`) and correct: a `δ = k−1` coset contributes nothing in degree `k` because `H_D` has no `q¹` term. (In
  degree `k` the products of a `δ = k−1` push–pull with dots do not occur since dots have degree 2.)
* (b) correct: `C′_{TU} = G_{st}` for whole states (balanced = self-dual normalisation), `∈ qℕ[[q]]` for `T ≠ U` (30.8(a))
  with no cancellation in `Σ_D q^{δ(D)}H_D`, hence all `δ ≥ 1`; then (a) with `k = 1, 2`. `B_1(T,T) = 0`: for `s = t`, `δ(D)` is
  even (26 Lemma 26.4; I re-derived the parity: for a colour-preserving self-bijection the inversions between two colour
  classes come in pairs, since the pattern of the two classes is preserved). The `B_2(T,T)` clause is 38 Thm 38.2.
* (c) correct: the matrix `N_{D″D′} = c_{[d″]}(Φ_{D′})` is `≼`-triangular with non-zero diagonal; for `T = V` the run sums
  act at the identity class only and the `e_1(R)` are independent. *Citation precision:* faithfulness of the polynomial
  representation is cited as 01 Thm A.5(v), which is over `R = ℤ[r,t,u]`; at a non-zero point over a field it follows
  from the same leading-term argument over `κ(y)` (it needs the parameters non-zero), or by transport along Theorem 40.5
  (the polynomial representation at `p` pulls back to a rescaled polynomial representation at `1`, faithful by R36's
  reading of 01's proof). One sentence (repair).
* Attribution and "Consequences": accurate. "(c) removes (H-b)" is right in the sense that `R(T,V)` is the kernel of
  `⊕_U B_1(T,U) ⊗ B_1(U,V) → B_2(T,V)` computed in push–pull bases of any size; it is not 37's local *sign* rule with
  (H-b) removed (37 Thm 37.3′ is stated for one arrow per middle). Wording only.

### 5.2 Theorem 40.9 — verdict: **statuses correct**, one table cell to qualify

* (i-1) terms; (i-2) whole types (26 Prop. 26.2, Lemma 26.4, Prop. 26.3 — the last uses positivity, now a theorem);
  (i-3) leading states for Kleshchev–Ram's natural order in every minuscule case (33 Thm 33.0(b)(ii): types A, D, `E_6`,
  `E_7` — all minuscule cases; R33: "correct modulo KR §8"); (i-4) Lemma 40.8(b); (i-5) Lemma 40.8(c). Each is a theorem
  modulo the stated literature. Correct. "Not in (i)" is accurate.
* (ii): (W) verified in exactly six cases (five of 26 and `D_6 ω_1`) — correct; the failing counts follow from the
  whole-class numbers (`D_6 ω_6`: 32 948 − 22 764 = 10 184 ✓). (H1)/(H2) row: marked provisional because R35 is not
  finished — correct (R35's save point is still 15:40; its main open items E1–E3 are those 40 §5.3 lists). Maps at
  complement types: Lemma 40.8(a) with `k = 1` under "all summands of the source states in degree 0" — correct, and the
  hypothesis added by R38 to 38 Prop. 38.9 is carried. (HI) row: matches R38 (false in `E_7 ω_7`; probabilistic
  evidence at 40 random points, two primes — R38's own qualification). `[q¹]C′ ≤ 1` row: matches R38 (53 501 arrows,
  no counterexample). Last row (Cor. 40.4 "verified in the eight objects"): the eight objects were certified through
  26.15 with (F1)–(F4) computed (26.16, R26b; R36), not through Cor. 40.4; the four conditions are verified there and
  the families are self-dual (§1.3), so the cell is true, but "certified via 26.15/26.16 (R26b, R36); Cor. 40.4 also
  applies" would be exact.
* (iii) computed rules — `λ = 1`, Rule SHORT, the shape rule, Rule G, `dim A_3 = [q³]C′`, `B_2 = B_1B_1`, joint
  propagation, `[q¹]C′ ≤ 1`: all marked computed/observed, none presented as proved; the extents quoted agree with STATUS
  rows 31–38. "(HI) and P32.2 in general (false)" listed under (iii) is a slip of category (they are refuted
  statements, not computed rules) but it is labelled **false**. Nothing computed is presented as proved.

### 5.3 The table of the eight objects (§4.4) — **correct**, one ambiguity

Types, summands and files agree with 26 (§0, §1.4, §9.1, §12′), R26b (§5–6, as quoted in 26 §7.1′) and R36. The
statements: "minimal resolution at every non-zero point of every field `⊇ ℚ`" (26.16 for the seven 26 files — R26b
recomputed every idempotent, arrow, `d² = 0` and Koszul block for exactly these seven files, with klrw's products; R36
for `D_6 ω_1` at `p = 1` without klrw for `d²`), "a resolution over `ℚ[params^{±1}]`" (Cor. 40.7(c)/(b)). *Ambiguity:*
rows 2–7 say "same" in the statement column, which reads as including the first row's "exact at all 180 states
checked directly (R26)"; that direct check exists only for `sl_4 ω_2` (R26 E2 closed its last two states). For the other
cases the direct fibre checks covered only 8 sampled non-support states (`D_5 ω_1`, `sl_6 ω_2`; STATUS row 26, R26b).
Exactness there is a consequence of the certificate, not a direct check; the table should say so. The "rests on" column
is accurate ("klrw's products" for the seven 26 files; not for `D_6 ω_1`'s `d²`).

## §6 The dependency table and the inconsistencies

### 6.1 Spot checks of 40 §5.1 (31 entries checked against the sources)

| entry (40 §5.1) | checked against | verdict |
|---|---|---|
| presentation, basis theorem over `ℤ[r,t,u]`, faithful polynomial rep. — 01 Def. A.1/A.1′, Thm A.5, R01 | 01 Thm A.5 (i)–(v); STATUS row 01 | ✓ (faithfulness is over `R`; at a point see §5.1(c)) |
| klrw = the algebra of 01 — computation only | CONVENTIONS §6; 01 §A.2 | ✓ |
| only the `q`-grading survives at a point — 21 Rem. 1.1, R21 | 21 lines 353–360 | ✓ |
| `A_p ≅ A_1` — 40.5; 36.6; 21 Rem. 1.2 (sketch); CONVENTIONS §1 | read all four | ✓ |
| `A_1 ≅ T̃` — 21 Rem. 1.2, 24 §1.1, 30 §1.1/§1.5; R21, R24, R30 | 24 §1.1, R24 E1, 30 §1.1 | ✓ (see §3.1 on the shape of Webster's relations) |
| cup = unique simple killed by `Γ_+ + Γ_−` — 24 Prop. 24.1, R24, KIHRT Lemma 7.3 | 24 lines 296–315; R24 §5 | ✓ (steps 1–3; steps 5–6 use KTWWY only for counts) |
| positivity in Webster's normalisation — 24 Thm 24.2, R24, base change | R24 table (E5) | ✓ |
| `A → T^+` homological epimorphism — 24 Thm 24.4, R24, R24b | R25 §4.1 table | ✓ |
| `T^±` Koszul — 24 Thm 24.5 (1409.4461 Thm 5.5), R24 | R24 table | ✓ |
| `pd L < ∞` — 25 Prop. 25.5 = 24 Lemma 24.23, R25, R24b, Brundan 11.1 | 25 §0.0; R25 §8 | ✓ |
| self-duality — 25 Thm 25.6, R25 | 25 §0.0; R25 §8 | ✓ |
| (CY), length, end terms — 25 Cor. 25.7, R25 | 25 §0.0 | ✓ |
| `κ[L] = (−q)^Nx` — 27 Thm 27.1(I)(b), R27, KIHRT 4.36 | 30.10's after-R30 note | ✓ (KIHRT 4.36 missing from §2.6, §2 L4) |
| self-dual shifts, positivity — 30.1(b),(d′), 30.8, R30, R30b | 30 §§0, 6, 7; R30, R30b | ✓ |
| projectives = canonical basis — 30.1(c), Prop. 30.7′ | 30 §0; R30b | ✓ |
| Cor. 30.10 — R30, R30b | R30 line 186–197; R30b Part C | ✓ for (a)–(e); **the cover's leading tensor (remark after 30.10) is R29's, not R30's** (§2) |
| linear ⇒ Koszul complex at a vertex — 21 Lemma 4.4, R21; 40.2 | this report §1.1 | ✓ |
| certificate — 26 Lemma 26.15, "refereed R26b" | 26 §7.1′ | **imprecise**: 26.15 *is* R26b's Lemma R26b.2 (written by the referee, checked line by line by 26's fixer); it has had no independent referee — until this report, which re-derives its core as Lemma 40.2(c) (§1.1). Same for 26.16 (R26b's specialisation paragraph); I re-read its proof (s1)–(s6) ⇒ conditions 1–4 at `p` and find it correct |
| specialisation of the stored Laurent files — 26.16, R26b | 26 §7.1′ | ✓ (with the remark above) |
| exactness over the Laurent ring — 40.7(b),(c), 40.7′, "rests on 40.5, 26.16" | this report §3.3 | ✓; (c) rests on 26.16 + 40.7′ only, (b) on 40.5 |
| series `G`, whole states, iso criterion — 26 Lemmas 26.1, 26.2, 26.4, Props 26.2, 26.3, R26 | 26 §1; 32 Lemma 32.1's use | ✓ |
| leading-state rule — 33 Thm 33.0, R33 | 33 Thm 33.0; STATUS row 33 | ✓ |
| `dim B_2(T,T)` → basis — 32 Lemma 32.0 → 38 Thm 38.2 | STATUS rows 32, 38 | ✓ |
| the move — 32 Lemma 32.1, "positivity and (F5)" | 32 line 382 | ✓ |
| Rule 32.8 — full-operator form a theorem; identity form needs (HI) | STATUS rows 32, 38; 40.8(c) | ✓ |
| identity components suffice — 38 Thm 38.4, (HI), false in `E_7 ω_7` | STATUS row 38 | ✓ |
| word independence — 38 Prop. 38.8 given `[q¹]C′ = 1` | 38 line 739 | ✓ |
| off-diagonal relations — 37 Thm 37.3′, R37 (+ R38) | 37 lines 390–411; STATUS row 37 | ✓ |
| complement idempotents — 35, "R35 running, provisional" | R35 resume notes (save point 15:40) | ✓ |
| which sandwiches vanish — 38 Prop. 38.9, R38 hypothesis added | STATUS row 38 | ✓ |
| `D_6 ω_1` at `p = 1` — 36 §§1–4, R36 | STATUS row 36 | ✓ |

Missing rows (cosmetic): 24 Lemma 24.3 is also used by 30 Cor. 30.8(c) (the table says "old 26.12(b) only", true for
40.1); the abstract theorem's row should also list 24 Prop. 24.1, 27 Thm 27.1(I)(b) and 21 Rem. 1.2 under "rests on"
(they enter through 30.10 and the definition of `L`).

### 6.2 The inconsistencies 40 reports (§5.2, §5.3, §3.4)

1. **Two meanings of "(F1)"** — confirmed: README_FOR_PROVERS lists the standing facts (F1) basis theorem, (F2)
   grading, (F3) Matsumoto (and 01, 05, 18 use this sense: e.g. 05 line 9 "The basis theorem (F1)"); 26 §7.1 uses
   (F1)–(F6) for the hypotheses of Thm 26.12, (F1) = positivity of the family. Affects no proof (context decides), but
   an outside reader of 40 meets "(F1)" in 26's sense only.
2. **`B_0` for two things in 30** — confirmed: 30 Cor. 30.8(a) (line 761) writes `B_0 = Π_T κ` for the degree-0 part of
   the basic algebra; Cor. 30.10's hypotheses (lines 785–788), Cor. 30.11(a) and Remark (iii) write `b_T ∈ B_0` for the
   canonical basis at `μ = 0` (`B_μ`). Affects no proof.
3. **21 Rem. 1.2 and 24 §1.1 "homogeneous for the full multigrading"** — confirmed and correctly diagnosed. `A_1 ⊗ R^±`
   carries no grading in which the generators have their CONVENTIONS §4 degrees (e.g. `x_1ψ − ψx_2 = 1` would have degree
   `σ_c + δ_c` on the left and `0` on the right), so the only true reading is 40.5(d)'s transported grading `deg_T` — for
   which every isomorphism is homogeneous by construction. The content 21 draws from it ("the parameters only re-enter as
   the monomials forced by the multidegree") is 40.5(d)'s consequence and is correct. Wording slip; no proof affected.
4. **CONVENTIONS §1 remark** — 40's verdict ("correct as written", three imprecisions) agrees with my re-derivation
   (`r̃ = λμr`, `t̃_{cc′} = At_{cc′}/λ_c`, `ũ = Bu/λ`, defects change by `μA`, `μB`, ratios by `λ_{c′}/λ_c`).
5. **25 §0.0 out of date** — confirmed: its conclusion 1 says "only `k = 0` is computed rather than proved (E2)" and its
   "not claimed" list includes "the type-by-type symmetry `h ↔ 2N − h`" and "`k = 0`"; both are now 30 Cor. 30.10(a),(d)
   (30.8(b) for (S)). 25 itself notes this further down (line 578) but §0.0, the statement an outsider would read, does
   not. Affects no proof (Theorem 40.1 cites 30 for these).
6. "38 Prop. 38.8 and 32 Lemma 32.1 are stated with `[q¹]C′ = 1`, which Lemma 40.8 shows is not needed for bases" —
   correct as far as bases go; 38.8 (word independence of `Φ_{TU}`) genuinely needs a single `δ = 1` coset.

None of the six affects a proof. Two further inconsistencies found by me: (7) 40's own tag for Theorem 40.1(2) (R30,
R30b instead of R29, §2); (8) 40.5(c)'s "any dot monomial of degree `ℓ`" (§3.1).

## §7 Readability for an outsider

The mathematics of §§1–3 is presented carefully; the obstacles for a reader outside the project are notation and
conventions that live in other files, and project-internal provenance mixed into the statements.

*Undefined at first use, or defined only by reference to another file:*
1. "KIHRT", "WebCB" are used from §1.1 on and expanded only in §2.6.
2. `⊛` on projective modules (§1.4 defines `M^⊛ = D(M)` through `⋆`, which is the duality of finite-dimensional
   modules; for projectives the theorem needs `P^⊛ = Hom_A(P, A)` made a left module through `⋆`, 30 Prop. 30.3(iii)).
3. The canonical basis `𝔹_0`: the bar involution `Ψ` of `U⁻ ⊗ V(ω) ⊗ V(ω*)` (30 Def. 30.0: antilinear, fixing every
   `m_s`; equivalently `Θ ∘ (‾ ⊗ Ψ)`) and the characterisation `Ψ(b) = b`, `b ≡ e mod v^{−1}ℒ` are not stated; nor is the
   map `κ: K_0(A) → 𝕍_0` (`[Ae(s)] ↦ m^{full}_s`, the state read left to right, a black `i` applying `F_i`, a red letter
   tensoring a highest weight vector) or the coproduct (`Δ(F_i) = F_i ⊗ K̃_{−i} + 1 ⊗ F_i`). Clause (6) is meaningless without
   these and without `q = v^{−1}` and the normalisation of `v_λ`, `v′_{−λ}` (the 0/1 canonical basis vectors of the
   minuscule modules — the signs `(−q)^{ht}` depend on it).
4. "cover vertex" in §0 before §1.5; "minuscule heap" in §1.3 (the parenthesis "a reduced word of the minimal coset
   representative of `w_0`" suffices — say it first).
5. `x_{q,s}` in Theorem 40.5 uses `q` as a position index, `q` being the grading variable; `p` is the parameter point,
   a position (`p′ < q′` in `m_D`) and a prime (`𝔭`). Rename positions.
6. §1.5 defines `K_0 := B_0`; Theorem 40.1(4) says `K_0 = κe_c` (meaning `K_0e_c`).
7. Internal tags ("[proved in 30, refereed R30, R30b]", "R26b's verdict", "26 (F1)") are meaningless outside; the
   dependency table already carries them.

*Conventions the statement depends on that are stated:* product order (bold in §1.1 — good), relations with signs
(§1.1), the `q`-grading (§1.2), shifts and Hom degrees (§1.4), the grading of `L` (§1.3). *Stated only elsewhere:* the
identification with Webster's `T̃` (cited; one sentence on why signs do not matter would help, §3.1), and that the
parameters `u_c` of colours without a red strand play no role.

*A cleaner statement.* I would separate the statement from its provenance and state the quantum-group data. Suggested
wording (same content as 40.1(1)–(7), nothing added):

> **Theorem.** Let `g` be simple of type A, D or E, `ω` a minuscule fundamental weight, `ω* = −w_0ω`, and
> `N = dim G/P_ω = 2⟨ρ^∨, ω⟩`. Let `κ` be a field of characteristic 0 and `A` the KLRW algebra over `κ` with red strands
> labelled `ω` (left) and `ω*` (right) and black strands of total weight `ω + ω*`, with the relations of §1.1 at parameter
> values `r_c`, `t_{cc′}`, `u_ω`, `u_{ω*}` all in `κ^×`, graded by the `q`-grading. Let `L` be the unique simple graded
> `A`-module annihilated by every `e(s)` having a black strand outside the red strands, graded so that `e(s_c)L` is in
> degree 0 for a cup state `s_c`. Let `𝕍 = U_v^−(g) ⊗ V(ω) ⊗ V(ω*)`, `𝔹_0` Lusztig's canonical basis of its weight-zero
> space, and `κ: K_0(A) → 𝕍_0`, `[Ae(s)] ↦ m^{full}_s`, with `q = v^{−1}`.
> 1. For every `b ∈ 𝔹_0` there is an indecomposable graded projective `P_b`, unique up to isomorphism, with
>    `κ[P_b] = b`; `P_b` is self-dual, and every indecomposable graded projective is `P_b⟨k⟩` for a unique pair `(b, k)`.
>    `Hom(P_b, P_{b′})` vanishes in negative degrees and is `δ_{bb′}κ` in degree 0. Hence `B := End_A(⊕_b P_b)^{op}` is
>    non-negatively graded with `B_0 = ∏_b κe_b`, and `A`-gmod `≃` `B`-gmod.
> 2. `L` is self-dual and is the head of `P_c` in degree 0, where `c ∈ 𝔹_0` has leading term `1 ⊗ v_{w_0ω} ⊗ v′_{ω*}`.
> 3. The minimal graded projective resolution `P_• → L` has `P_h ≅ ⊕_b P_b⟨h⟩^{m_b(h)}` (it is linear), length `2N`,
>    `P_0 = P_c`, `P_{2N} = P_c⟨2N⟩`, `m_b(h) = m_b(2N−h)`, and `Σ_h m_b(h)(−q)^h` is the coefficient of `b` in
>    `Σ_{λ ∈ wt V(ω)} (−q)^{ht(λ − w_0ω)} 1 ⊗ v_λ ⊗ v′_{−λ}`.
> 4. Let `V = B_1`, `R = ker(V ⊗_{B_0} V → B_2)`, `K_0 = κe_c`, `K_1 = Ve_c`, `K_h = (V ⊗ K_{h−1}) ∩ (R ⊗ V^{⊗(h−2)})`.
>    Then `P_•` is isomorphic, as an augmented complex, to `P_h = ⊕_b P_b⟨h⟩ ⊗ e_bK_h` with `d(x ⊗ v ⊗ k) = xv ⊗ k`
>    (`v ∈ e_bVe_{b′}` acting by right multiplication); in particular `m_b(h) = dim e_bK_h`.
> 5. For two parameter points `p, p′`, the isomorphism `A_p → A_{p′}` of Theorem 40.5 fixes every `e(s)`, preserves the
>    grading and carries `L`, the `P_b`, `B` and `P_•` at `p` to those at `p′`.
>
> No hypothesis on `dim B_1`, on quadraticity or on generation of `B` in degree 1 is made.

followed by "Sources" (the table of §2 above) and "Not claimed" (40's list).

## §8 Errors ranked

No fatal error. No statement of 40 is false as a mathematical claim except the phrase in E2. Ranked:

* **E1 (moderate — provenance, matters for outside readers).** Theorem 40.1(2) is tagged "[proved in 30 (Cor. 30.10(a)
  and the remark after it), refereed R30, R30b]"; the remark identifying the cover's class by its leading tensor was
  added to 30 by the R29 fixer on 2026-12-01, after R30/R30b, from R29's own argument (R29 table V12, §3.1–3.3). It is
  correct (re-derived here, §2). Likewise the dependency table and Cor. 40.4 call 26 Lemma 26.15 / Cor. 26.16
  "refereed R26b"; they are R26b's own statements, checked by 26's fixer, and are independently checked for the first
  time in this report (§1.1, §6.1).
* **E2 (minor — a false phrase).** Theorem 40.5(c): "`e_{c,k} = r_c^{−ℓ}x^δψ_{w_0}` (`x^δ` any dot monomial of degree `ℓ` …)"
  presented as the divided-power idempotent. False for general `x^δ`: `(x_2ψ)² = −r·x_2ψ` on `(c,c)`. The transport identity
  `F_p(r^{−ℓ}x^δψ_{w_0}) = r^{−ℓ}x^δψ_{w_0}` holds for every monomial, so nothing downstream is affected.
* **E3 (minor — literature list incomplete).** §2.6 omits KIHRT Lemma 4.36 (used through 27 Thm 27.1(I)(b) in 30.10) and
  the unresolved inclusion in KIHRT §5's standard-filtration proposition (listed only in §6). §2.1's "clauses 1 (without
  the indexing), 3, 4, 5, 7 do not [use 30.1(c)]" is right, but they do use Lusztig's bar-involution facts (restated)
  through 30.10(a) (Lemma 30.9); say so.
* **E4 (minor — misattribution).** §0 "Results in brief" (2) and the dependency table attribute the exactness of the
  stored Laurent complexes over the Laurent ring to Theorem 40.5; Cor. 40.7(c) uses only 26.16 and Lemma 40.7′.
* **E5 (minor — undefined notation).** `⊛` on projective modules is not defined in 40 (§1.4 gives only the duality of
  finite-dimensional modules); the quantum-group data of clause (6) (`Ψ`, `κ`, the normalisation of `v_λ, v′_{−λ}`, the
  coproduct, `q = v^{−1}`) are given only by reference to 30 (§7).
* **E6 (minor — precision).** §4.4 rows 2–7 "same" reads as including `sl_4 ω_2`'s direct exactness check at all 180
  states, which exists only for `sl_4 ω_2`. Theorem 40.9(ii)'s last row says the eight objects verify Cor. 40.4; they
  were certified through 26.15/26.16 and R36 (Cor. 40.4 also applies). Cor. 40.7(a)'s side remark on
  `kosz26p1_A5_w3` inherits that file's sample-only referee check of `d² = 0`.
* **E7 (minor — citation).** Lemma 40.8(c) cites 01 Thm A.5(v) (faithfulness over `R`) at a non-zero point over a field;
  needs one sentence (the leading-term proof over `κ(y)` with non-zero parameters, or transport along 40.5).
* **E8 (cosmetic).** `Q_h ⊗_B B_0` for `B_0 ⊗_B Q_h` in the proof of 40.2; `K_0 = κe_c` vs §1.5's `K_0 := B_0`; `½δ_ρ` in
  40.5(d) (half-integral, unstated); `u_c` for colours without a red strand in `R^±`; `x_{q,s}` with `q` a position;
  "(c) removes (H-b)" in Lemma 40.8's consequences (it removes it for the kernel computation, not for 37's sign rule);
  §4.3(iii) lists the refuted (HI)/P32.2 among "computed rules"; 40_rescale.py prints "PASS" for vacuous negative
  controls (the text correctly calls them vacuous).

## §9 Repair list (for the author; I edited nothing in 40)

1. Theorem 40.1(2) and the dependency-table row for 30.10: tag the cover's leading-tensor identification "R29 (§3.1–3.3,
   V12), written into 30 after R30b; re-checked in R40 §2" (E1).
2. Dependency table and Cor. 40.4: describe 26.15/26.16 as "R26b's lemmas, checked by 26's fixer; independently checked
   in R40 §1.1, §6.1" (E1).
3. Theorem 40.5(c): replace "`x^δ` any dot monomial of degree `ℓ`" by "a dot monomial `x^δ` of degree `ℓ` (the identity
   `F_p(r^{−ℓ}x^δψ_{w_0}) = r^{−ℓ}x^δψ_{w_0}` holds for every such monomial; the divided-power idempotent is the case
   `δ = (k−1, …, 1, 0)`, 26 Def. 26.1)" (E2).
4. §2.6: add KIHRT Lemma 4.36 (read by 30, R27) and the unresolved inclusion in KIHRT §5 (from §6); in §2.1 add that
   clauses 2–5 use Lusztig's bar involution as restated (Lemma 30.9, 30.10(a)) (E3).
5. §0 (2) and the dependency-table row "exactness over the Laurent ring": Cor. 40.7(c) rests on 26.16 + Lemma 40.7′, not
   on Theorem 40.5; only (b) uses 40.5 (E4).
6. §1.4: define `P^⊛ := Hom_A(P, A)` made a left module through `⋆` for finitely generated projective `P` (30 Prop.
   30.3(iii), WebCB Lemma 1.3); §1.5 or a new §1.6: state `Ψ`, `κ` (`[Ae(s)] ↦ m^{full}_s`), the coproduct, `q = v^{−1}` and
   the normalisation of `v_λ`, `v′_{−λ}` used in clause (6) (E5).
7. §4.4: replace "same" by the actual statement in rows 2–7 ("minimal resolution at every non-zero point (26.16); a
   resolution over `ℚ[params^{±1}]` (40.7(c)); direct exactness checks only at sampled states"); Theorem 40.9(ii) last row:
   "certified via 26.15/26.16 (R26b) and R36; Cor. 40.4 also applies"; Cor. 40.7(a): qualify the `kosz26p1_A5_w3` remark
   (E6).
8. Lemma 40.8(c): add the sentence on faithfulness at a non-zero point (E7).
9. §2.5 (the row "30 Thm 30.1 … through `A_p ≅ T̃`"): add that by Theorem 40.5 any sign convention of Webster's relations
   is covered, provided `T̃` is the project's algebra at some unit point (the braid defects being forced) (§3.1).
10. Cosmetic (E8): `B_0 ⊗_B Q_h`; `K_0e_c = κe_c`; note that `deg_T` is integral on each block though written with
    `½δ_ρ`; restrict `R^±` to the `u_k` of red colours; rename position indices in 40.5; move (HI)/P32.2 from (iii) to a
    "refuted" line; make 40_rescale.py print "vacuous" for a negative control that changes no occurring scalar.
11. For outside readers (§7): separate the statement of Theorem 40.1 from its provenance tags; consider the suggested
    wording in §7; expand "KIHRT", "WebCB" at first use; replace internal file references in the statement by the
    dependency table.

## §10 What I verified and what I could not check

**Verified by hand [proved]:** Lemma 40.2 (every step), Lemma 40.3, Cor. 40.4 (against 26.15's proof), Theorem 40.1
clause by clause against the cited statements of 30, 25, 24, 21 (read in the files), the cover's leading-tensor
argument, Theorem 40.5(a)–(d) (my own derivation, §4.1), Cor. 40.6, Cor. 40.7(a)–(c), Lemma 40.7′, 26 Cor. 26.16's proof,
36 §6′ (Prop. 36.6, the formula for `m_TU(p)`, Cor. 36.7, Remark 36.8), the CONVENTIONS §1 remark, Lemma 40.8(a)–(c),
the statuses of Theorem 40.9 against STATUS rows 32–38 and R33's verdict, the eight-object table's numbers, 31 entries
of the dependency table, the six reported inconsistencies.

**Computed** [`checks/R40_rescale_indep.py`, logs `checks/R40_logs/`, all "# watchdog: exit 0"]: Theorem 40.5(a),(b),(c)
at the universal unit point (Laurent ring, all parameters kept) in eight cases of types `A_3`, `D_4` with one or two red
strands (4–6 strands): 18 544 relation instances for each of 3 splits (plus the selftest of the list), 1 200 random
words per split (two splits) in the global expansion test, 2 398 push–pull elements with two reduced words each; six
negative controls of `F` and two of `m_D`, all detected wherever non-vacuous; three splits and three non-default roots
pass. Prediction recorded in the script's docstring before
the first run; it held. (The probe `checks/R40_probe.py`, log `R40_logs/probe.log`, only explored the klrw API.)

**Read, not re-run:** `40_rescale.py` and its logs (`40_logs/`), final lines; 36's test was not re-run (40 did not either).

**Not checked by me:** any literature source (I relied on the project's records of who read what; I made no web
request); Theorem 40.9's underlying results beyond their statements and statuses (32–38 were refereed separately; R35
is unfinished); the correctness of klrw's products (the seven 26 files depend on it, as 40 says); the stored data files
themselves (I re-checked none of the eight complexes); the multigrading test of 40.5(d) by computation (I re-derived it
by hand only); BGS's numbering (cited from memory, nothing depends on it).

**Rules.** I wrote only `proofs/R40_referee.md`, `proofs/checks/R40_probe.py`, `proofs/checks/R40_rescale_indep.py`,
`proofs/checks/R40_logs/`, and the scratch folder `R40_parts/` (three batch scripts and their outputs). Every
computation ran under the watchdog with `caffeinate -i`; the largest used 0.21 GB for under a minute. I edited my own
test script twice between runs with small scripted replacements (the report itself was edited only with the Edit
tool). Two trial logs (`A3b_expand_try*.log`, `A3b_pushpull_try.log`) were deleted by me after the script was improved;
the runs they recorded were repeated in the batches. No git command, no file of another agent touched, no process of
another agent touched.
