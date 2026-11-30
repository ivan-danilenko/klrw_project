# R24 — Referee report on `24_literature_koszul.md`

## RESUME NOTES (saved after every finished step)

* 2026-11-30, start. Read README_FOR_PROVERS and 24 in full.
* Step 1 DONE (data test, `checks/R24_types_test.py`, log `checks/R24_logs/types_test.log`): Irr(T^±) read off the
  supports of the characters (23_data/chars_*): counts 6/6/∩1/∪11 (A3 ω2), 10/10/1/19 (A4 ω2), 8/8/1/15 (D4 ω1) = Prop.
  24.1; Ext polynomials of Irr(T^±) = t^codim IP(Schubert of G/P) from own KL code — exact match in all three, incl. D4;
  characters all palindromic, centre = c_T for all types (offsets of 21 = self-dual normalisation exactly). Rep-state
  criterion works on the left only (6 vs 12 on the right in A3) — supports must be used.
* Step 2 DONE (sources read from TeX, scratchpad, never executed): 1611.06541 v6 (2026-08), 1409.4461 v3, 1309.3796 v3,
  1806.07519 v3, 1209.2463, 1407.0964, 2203.12429, 1010.2001, 1312.7357, 1904.05415, 2011.06029, 2001.07584 (v 2026-07),
  2105.06039, 2406.04258, Brundan 2305.05122. Project: 20 Lemma 1.1, 21 Remarks 1.1/1.2, 21 §12.0.
* Step 3 DONE: literature search (generic terms only). Nothing proves Koszulity of a non-cyclotomic KLRW block.
* Step 4 DONE: `checks/R24_counts.py` (log `R24_logs/counts.log`): all #types and 2|W/W_P|−1 of the table under
  Prop. 24.6 confirmed; E_7 ω_7 = 15 302 509 types.
* Step 5 DONE: `checks/R24_chambers.py` (logs `R24_logs/chambers.log`, `R24_logs/chambers_post.log`): the steadied quotients
  for 20 000 random stabilities ξ give exactly |W| = 24 / 192 / 120 distinct quotients. Each has |W/W_P| types, each with
  the Schubert (codim, IP) multiset. The union is 33 / 113 / 131 types; the 1 / 11 / 12 types outside it are the "extra"
  types of 23 (for sl_4 ω_2 it is {12|34} = ℙ¹×ℙ¹, as in 23).
* Step 6 DONE: report written (this file). Nothing left to do.

## 0. Summary

The report is accurate where it matters. Its one general theorem, **Prop. 24.6 (linearity of the cup's minimal resolution
at the 2|W/W_P| − 1 types of Irr T^+ ∪ Irr T^-), is correct.** The citations it rests on exist with the labels given and
say what 24 says. Their hypotheses hold in our setting. The chain behind Theorem 24.4 needs to be stated more precisely
(E2 below), but it holds. The project's data were not used by the author, and they pass a sharp test (§3):
* the counts of Prop. 24.1;
* the Ext polynomials of Cor. 24.7, also for D_4 ω_1, which is outside type A;
* linearity in Webster's normalisation *on the nose*. The constant of Lemma 24.3 is 0.

A new test of Remark 24.8 [expected] also passes exactly: chamber by chamber, all W-translates appear, and exactly the
"extra" types are left over. No fatal error was found. The verdict "Koszulity of the cup's block is open" is supported:
no source I read or found proves it, nor the condition (K) to which 1409.4461 Thm. 2.19 reduces it.

## 1. Verdict per claim

| claim | verdict | note |
|---|---|---|
| §1.1: at non-zero r, t, u, `A ≅ T̃ ⊗ κ`, graded | **correct with repair** (E1) | true by the explicit rescaling of 21 Remark 1.2 (over ℚ and over the Laurent ring); 20 Lemma 1.1 does not give this over ℚ or over R. The q-grading is Webster's grading (checked) |
| §1.2–1.3: dictionary (KTWWY, KWWY, 1209.2463) | correct | quotes verified (§4) |
| Thm. 24.2 (positivity, purity, formality) | correct with repair (E5) | stated over ℂ in 1611.06541; base change to κ ⊇ ℚ needs one sentence |
| Prop. 24.1 (cup = L_co; Irr T^+ ∩ Irr T^- = {L}; count 2|W/W_P| − 1) | **correct** | proof checked against KIHRT `lem:Lco-simple` and its proof; counts confirmed by data in 3 cases |
| Lemma 24.3 (offsets unique up to a constant per component) | correct | application: correct with repair (E6); data: constant = 0 |
| Thm. 24.4 (Ext over T^± = Ext over T̃) | **correct with repair** (E2) | citation chain to be restated; (†′) is not needed; Brundan's Lemma 7.4 alone gives less than claimed, Lemma 7.3 closes it |
| Thm. 24.5 (T^± Koszul in the quotient grading) | correct | 1409.4461 unnumbered Thm. after Cor. `tensor-equivalence`; the Koszul normalisation is the self-dual one (data confirm) |
| **Prop. 24.6** (linear at the T^± types) | **correct** (repairs E2, E5) | data: holds exactly, j = h in the self-dual normalisation, at 11 / 19 / 15 types (in fact at all computed types) |
| Table under 24.6 (#types, 2|W/W_P|−1) | correct | recomputed independently; E_7 ω_7: 15 302 509 |
| Cor. 24.7 (type A, given (α)) | correct as a conditional statement | its predictions match the data for sl_4 ω_2 and sl_5 ω_2, and also for D_4 ω_1 |
| Remark 24.8 [expected] | correct as an expectation; now strongly supported by data (§3.3) | (†′) is needed for the Koszulity input, not for `lem:stratification` (E7) |
| Remark 24.9 (T̃ not Koszul in weight α_i) | correct with repair (E8) | "in Webster's grading" (halving the grading makes κ[x] Koszul) |
| Thm. 24.10 (`B^!-gmod ≅ \widetilde{pO}`) | correct; last bullet needs a qualifier (E4) | `(B^!)e_L = ⊕Ext^*(L, L_T)` holds iff the resolution is linear |
| Lemma 24.11 (SS ⊂ Λ) | correct (standard) | needs κ algebraically closed (or Γ split) for the generalized weight decomposition |
| §3.4 verdict (c) open; (K) is the missing step | **correct** (notation repair E9) | Thm. 2.19 quoted correctly, (✠) holds via `alg-bla` + `dagger-implies-maltese` |
| §3.4 "for the cup alone", the reduction via `sta-res` + `pro-res` | heuristic (E10) | to be labelled [expected] |
| §5 plan L1–L6 | correct as a plan | statuses are honest; see §6 for one route the author did not list |

## 2. Errors, ranked by severity

None is fatal. None changes a stated theorem.

**E1 (moderate; §1.1 bullets 1–2, §0 item 1 bullet 1, §5 L1).** "By 20 Lemma 1.1 and 21 Remark 1.2, over any field with
non-zero parameters `A` is isomorphic to `T̃` … The same holds over the Laurent ring."
* 20 Lemma 1.1(a) needs (H1), a divisible unit group, e.g. κ algebraically closed. Its post-referee remark says that over ℚ
  "the algebras `A_c` need not be isomorphic to `A_1`" (G/Λ has 2-torsion, so the *character* method fails).
* 20 Lemma 1.1(b) over R is a gradewise identification of vector spaces, not an algebra isomorphism.
* The statement *is* true. 21 Remark 1.2 gives an explicit generator-wise rescaling, which needs no roots:
  * `ψ_cc ↦ ψ_cc/r_c`;
  * dots rescaled along the Dynkin tree with `λ_c/λ_c′ = −t_c′c/t_cc′`;
  * one crossing direction per coloured pair, and one red–black direction, absorb the remaining scalars.
* This works because the project's algebra is literally the KLRW algebra with `Q_cc′(u,v) = t_cc′u + t_c′c v`, nilHecke
  constant r and red bigon u x. The braid defects `r t`, `r u` of README_FOR_PROVERS are the ones these force.
* *Repair:* cite 21 Remark 1.2 for ℚ and for R; cite 20 Lemma 1.1 only for κ = ℚ̄; note that 20's caution is superseded.
* *Grading (task item 3):* after specialising the parameters, the only surviving gradings are multiples of the q-grading
  (21 Remark 1.1). The q-degrees used by the project (`checks/F21c_positivity.py`, table `cd`) are:
  * dot 2, same-colour crossing −2, adjacent crossing 1, non-adjacent 0;
  * red–black 1 if the colours match, else 0.
  These are exactly Webster's KLRW degrees for minuscule fundamental red labels. So Webster's positivity and Koszulity
  are statements in the project's grading. "Koszul" over R itself is undefined; only the field statement is meant.

**E2 (moderate; Thm. 24.4, steps 1–2).** The conclusion is right, but the justification as written is partly beside the
point.
* (a) Neither `lem:stratification` nor the first sentence of `thm:steadied` needs (†′). `thm:steadied` says "the ideal
  `I_{>0}` coincides with the kernel of the quotient map … to its steadied quotient" unconditionally. (†′) only identifies
  this kernel with `I_ξ`. Step 2 can be deleted.
* (b) "A … is Morita equivalent to T̃: by Theorem 24.2 both are Ext-algebras of semisimple objects with the same simples,
  under (†)" is not the clean argument. Use instead:
  * `thm:wKLR`: the Steinberg algebra `A_{I′_φ}` is isomorphic to the weighted KLR algebra. Take `G = PGL_{(v,1)} ≅ GL_v`
    (the framed form allowed in 1611.06541 §examples). Then there is no `K[t]` factor; with the CB group it is
    `T̃ ⊗ K[t]` (1209.2463 intro Thm.), which is harmless by Künneth (Poincaré series multiplied by `1 + s q²` on both
    sides);
  * 1409.4461 §5.1 (WebwKLR 3.5): the reduced algebra is `T̃^λ_ν`, and the unsteady (= violating) loadings are those with a
    black strand left of all reds;
  * then `thm:steadied` and `lem:stratification` at β = 0.
* (c) `lem:stratification` rests on Brundan arXiv:2305.05122 Lemma 7.4 (= `mercedes`; I read it). That lemma only gives
  `Ext^n_A(V, iW) ≅ Ext^n_Â(i^*V, W)` for V with a Δ-flag. The statement for *all* `A/I`-modules, which Prop. 24.6 uses
  for M = L, needs `Tor^A_{>0}(Â, Â) = 0`. This follows from Brundan Lemma 7.3 (`previousl`), because `Â1_j` (the
  Λ̂-part of the Δ-flag of `A1_j`) has a Δ-flag.
* (d) Orientation: Brundan's axiom (A3) reads `X(s,t) ≠ ∅ ⇒ ṡ > ṫ`, while Webster states `X(σ,τ) ≠ ∅ ⇒ β_τ ≥ β_σ`. So
  Brundan's poset is the *opposite* of the Kirwan–Ness order. Brundan's Â kills the idempotents of a Brundan-lower set,
  i.e. of a KN-upper set, which is exactly `I_{>β}`. At β = 0 nothing depends on this, since 0 is the unique KN-minimal
  stratum.
* *Repair:* replace steps 1–2 by the chain in (b), and add (c) in two lines.

**E3 (minor; Prop. 24.6 and the Status).** "Nothing was computed." The data test of §3 below is a genuine test of 24.1,
24.6 and 24.7 and should be recorded. It also sharpens Prop. 24.6: the fitted offsets of 21 *equal* the self-dual (pure)
normalisation. The constant of Lemma 24.3 is 0, so in Webster's normalisation the cup's computed resolutions have
`j = h` at every type.

**E4 (minor; Thm. 24.10, last bullet).** "So `(B^!)e_L = ⊕_T Ext^*_A(L, L_T)`" follows only where the resolution is linear
(21 Lemma 4.4). In general `B^!e_L` is the diagonal part `⊕ Ext^h(L, L_T⟨h⟩)`. *Repair:* add "iff the minimal resolution
of L is linear".

**E5 (minor; Thm. 24.2, Thm. 24.4, last paragraph).** 1611.06541 §dual-canonical-bases assumes `K = ℂ`. Positivity over
κ ⊇ ℚ needs:
* that the primitive idempotents and simples of T̃ are defined over ℚ and absolutely irreducible (KLR-type simples are);
* that graded Hom dimensions are invariant under base change.
*Repair:* one sentence. Also note that the project's data are mod p ≈ 2³¹, whereas Prop. 24.6 is a characteristic-0
statement, so the data test is a consistency check.

**E6 (minor; Lemma 24.3, Application, bullet 1).** "Verdier duality gives … since each IC is self-dual." This needs the IC
sheaves to have self-dual local systems. *Repair:* either cite trivial local systems (Lusztig–Li sheaves), or use the
degree-preserving diagram-flip anti-involution of T̃ together with "simples are determined by their characters". The data
show that every `L_T` has palindromic characters at all 180 / 5040 / 5040 states.

**E7 (minor; Remark 24.8, second bullet).** "(†′) holds, so that `lem:stratification` applies to the Kirwan–Ness
stratification of ξ." `lem:stratification` is unconditional for every ξ. (†′) for ξ is needed for
`thm:O-fully-faithful`, i.e. to identify `A/I^ξ_{>0}` with the Koszul dual of the Higgs O for M_ξ, which is the
Koszulity input. *Repair:* move (†′) to the Koszulity sub-bullet.

**E8 (minor; Remark 24.9).** κ[x] with deg x = 2 is not Koszul in Webster's grading. It is Koszul after halving the
grading, which is allowed in that weight space (all degrees are even). *Repair:* add "in Webster's grading" to the
conclusion "A general `T̃^λ` is Koszul theorem cannot exist". The point stands: Koszulity must use ν = ω + ω^*.

**E9 (minor; §3.4 (K)).** "`v = w = ω + ω^*`" conflates the dimension vector with the framing. The dimension vector is
v = ν, the simple-root coordinates of ω + ω^*. The framing is w_i = ⟨ω + ω^*, α_i^∨⟩. For sl_4 ω_2: v = (1,2,1),
w = (0,2,0). Also, 1611.06541's (†) has an extra clause ("every weakly unsteady σ is unsteady") that 1409.4461's (†) lacks.
What is used is 1409's (†) ⇒ 1611's (†′).

**E10 (minor; §3.4 "For the cup alone", bullet 1).** "KIHRT `sta-res` + `pro-res` + Theorem 24.4 reduce it to linearity,
over T̃, of the minimal resolutions of the standard modules of T^+." This is not a proof of a reduction. The standards in
`M_j` carry grading shifts, and linearity of the total complex needs those shifts to line up with j. *Repair:* label it
[expected] or "heuristic".

## 3. What I verified independently (data; scripts `proofs/checks/R24_*.py`, logs `proofs/checks/R24_logs/`)

### 3.1 Prop. 24.1 / 24.6 / Cor. 24.7 against the computed data (`R24_types_test.py`, `types_test.log`)

Inputs: `23_data/chars_CASE.json`, computed before 24 and verified there: graded multiplicities of `P_T⟨k⟩` in `Ae_s` for
every state s of the block, i.e. the characters of all simples. Also `21_data/types.json` and `21_data/top_CASE.json`.

* **Membership is read off the supports, not off representative states:** `L_T ∈ Irr T^+` iff `e_sL_T = 0` at every
  state s with a black strand left of the first red strand, and likewise for T^-.
  * Results (Irr T^+ / Irr T^- / ∩ / ∪): sl_4 ω_2 **6 / 6 / 1 / 11**; sl_5 ω_2 **10 / 10 / 1 / 19**; D_4 ω_1
    **8 / 8 / 1 / 15**. The intersection is the cup (codim 0) in all three. This matches Prop. 24.1.
  * The representative-state criterion gives the right set on the left (also 6 / 10 / 8). On the right it gives 12 / 29 / 43,
    so the observation quoted from 23 §2 is right only because supports and representatives happen to agree on the left.
* **Ext polynomials.** I wrote independent Kazhdan–Lusztig code (generic Weyl group from the Cartan matrix; sanity checks:
  the divisor of Gr(2,4) has IP 1 + 2q + 2q² + q³, and the D_4 KL polynomials occur). With it I computed
  `IP(X_w) = IP(X_{w_max}) / P(W_P)` for the |W/W_P| Schubert varieties.
  * The multiset `{(codim, Ext/t^codim)}` of Irr T^+, and also of Irr T^-, **equals** the Schubert multiset
    `{(codim X_w, IP(X_w))}` in all three cases. This includes D_4 ω_1 (the quadric Q⁶, two middle P³'s), where Cor. 24.7
    is only "expected".
  * In particular `Ext^*(L, L) = H^*(G/P)`: (1,1,2,1,1), (1,1,2,2,2,1,1), (1,1,1,2,1,1,1).
  * The labels were cross-checked against `types.json` (34 / 143 / 124 of 34 / 143 / 124 agree) and against the rows of
    the minimal resolution.
* **Normalisation.** Every character of every type at every state is palindromic, i.e. self-dual. The centre of the
  multiplicities of type T equals the offset `c_T = j − h` of 21 for **all** types: 34 / 143 / 124, including the 8 types
  with `c_T = ±1`.
  * So `P_T^{sd} := P_T⟨c_T⟩` is Webster's normalisation, and the computed resolutions have `j = h` exactly in it.
  * This is Prop. 24.6 on the nose at the 11 / 19 / 15 types. It also shows that the constant of Lemma 24.3 is 0. The
    opposite sign convention would give offsets `2c_T`, which are not constant on the (connected) block and so are
    excluded by Lemma 24.3.
* **Linearity** itself is no test here: `nonlinear_types = {}` in all three top files, so every type is linear.

### 3.2 The table under Prop. 24.6 (`R24_counts.py`, `counts.log`)

I recomputed `#types = Σ_{μ∈Wω, μ′∈Wω^*} P_Kostant(μ+μ′)` from scratch (own root systems and partition function) and
`2|W/W_P| − 1`.
* All ten values of 24 are confirmed: 34, 143, 561, 124, 449, 1120, 1630, 97301, 32948, 50604; and 11, 19, 29, 15, 19,
  39, 31, 139, 63, 53, 111.
* The missing entry: **E_7 ω_7 has 15 302 509 types.**

### 3.3 Remark 24.8 [expected] (`R24_chambers.py`, `chambers.log`, `chambers_post.log`)

Model. Following `thm:steadied` with charge `c(j) = ξ_j + i` and the Crawley-Boevey vertex at `ξ_∞ = −Σξ_iv_i`:
* e(s) is unsteady iff one of the following holds:
  * some initial black segment of s, left of W_L, has dimension vector d with ξ·d < 0;
  * some final black segment, right of W_R, has ξ·d′ > 0.
* ξ > 0 and ξ < 0 give T^- and T^+.
* For each ξ, `Irr(A_ξ)` = the types whose support avoids the unsteady states.

Results, from 20 000 random ξ per case:

| case | distinct quotients | each of size | (codim, IP) multiset | union | types outside |
|---|---|---|---|---|---|
| sl_4 ω_2 | **24 = \|W(A_3)\|** | 6 | Schubert, every chamber | 33 | 1: {12\|34} = ℙ¹×ℙ¹ |
| D_4 ω_1 | **192 = \|W(D_4)\|** | 8 | Schubert, every chamber | 113 | 11 |
| sl_5 ω_2 | **120 = \|W(A_4)\|** | 10 | Schubert, every chamber | 131 | 12 |

These are exactly the numbers of 23 (table at 23 l. 550: "33 / 131 / 113 … extra types {12|34} (sl_4), 12 (sl_5), 11
(D_4)"). For sl_4 the extra type is identified by name. The cup lies in every quotient.

This is strong evidence for the expectation of Remark 24.8: one Coulomb O per Weyl chamber, each a Schubert category of
some Borel, with union = all W-translates. It also localises the open part of Conjecture 23.2.1(iii) to **1 / 11 / 12
types**, provided two inputs hold for every ξ:
* (†′);
* Koszulity of `A/I^ξ_{>0}`.
`lem:stratification` already holds for every ξ unconditionally.

## 4. Citation table (all read in the TeX source unless marked)

| cited as in 24 | found? | statement (quoted / checked) | hypotheses in our setting |
|---|---|---|---|
| 1611.06541 `prop:ext-algebra` (+ Remark after it) | yes (v6 = 2026-08, the current version) | "isomorphism of dg-algebras `A_P ≅ Ext^•(L_P,L_P)^op`"; Remark: also `≅ Ext^•(L_P,L_P)` "applying Verdier duality" | K = ℂ (section assumption) — E5 |
| `cor:pos-grading` | yes | "graded Morita equivalent to an algebra … semi-simple commutative in degree 0, and non-negatively graded" | K = ℂ |
| Lemma in §cons-hodge-theory; `thm:formal` | yes | "Tate and pure of weight 0"; "If the Hodge structure … pure of weight 0, then the dgg-algebra … is formal" | holds (the Lemma gives the hypothesis) |
| `lem:stratification` | yes, §KN | "`Ext^i_{A/I_{>β}}(M,N) ≅ Ext^i_A(M,N)`", "a standard argument (see [Brundan, Lem. 7.4])" | unconditional given `lem:E-filtration`; see E2(c),(d) |
| Brundan 2305.05122 Lem. 7.4 (not read by the author) | yes (= `mercedes`, §7 "Truncation to upper sets") | Ext comparison for V with a Δ-flag; Lem. 7.3: `Tor^A_m(1_iÂ, V) = 0` for V with a Δ-flag | gives the full statement via `Tor^A_{>0}(Â,Â) = 0`; poset orientation reversed (E2d) |
| `thm:steadied`, `rem:steady` | yes | "`I_{>0}` coincides with the kernel of … steadied quotient … if (†′) holds, this kernel is `I_ξ`" | first part unconditional |
| `thm:O-fully-faithful`, `th:O-ff` | yes | "`RHom^*(red L, red L)^op ≅ A_ξ` as a formal dg-algebra"; "equivalences `A_ξ^!-gmod ≅ Õ_g` and `A^{+!}-gmod ≅ \widetilde{pO}`" | under (†′), which holds (1409 `alg-bla`) |
| `thm:Coulomb-O` (+ Remark after it) | yes | "`O_ρ` is equivalent to … modules over `A/I_{−ξ}`"; ξ = 0: finite-dimensional modules | — |
| Thm. A, Koszul § | yes | "fully faithful functor `Õ^!_Coulomb → Õ_Higgs` … equivalence … if `M_{H,ξ}` smooth"; Koszul dual := quadratic dual; no Koszulity claim for W̃ or pO | confirms "no Koszulity statement for W̃" |
| Remark after the Koszul-duality Proposition (V = 0) | yes | "`A` is the cohomology of `BG_ρ` … ⟨L⟩ is equivalent to the category of vector spaces" | — |
| `thm:wKLR` | yes | Steinberg algebra ≅ weighted KLR algebra; framed case via `PGL_{(v,1)} ≅ GL_v` | used in E2(b) |
| 1409.4461 Prop. (§2.4), `maltese-koszul` (Thm. 2.19), Cor. after it | yes | "inclusion `D^b(pO) → D_{pO}` is a quasi-equivalence iff `pO` is Koszul"; "fixed points … isolated and (✠) ⇒ `O_g` Koszul" | (✠) from `dagger-implies-maltese` + `alg-bla` |
| `alg-bla` (Thm. 5.1), `tensor-equivalence` (Cor. 5.4) | yes | "(†) holds" for tensor product actions; "`D_{O_g} ≃ T^λ-dgmod`, `D_{pO} ≃ T̃^λ-dgmod`" | tensor product action with separated weights = red strands far apart |
| "Thm. 5.5" | yes (unlabelled theorem right after Cor. 5.4) | "If all the weights λ are minuscule, then the algebra `T^λ` is Koszul" | ω and ω^* both minuscule; T^λ = cyclotomic (black strand left of all reds = violating, quoted) |
| 1409.4461 §5.1 | yes | "`W̄^ϑ_ν` is isomorphic by [WebwKLR 3.5] to … `T̃^λ_ν`. The steadied quotient … positive powers … is `T^λ`" | — |
| 1309.3796 `tilde-iso`, `tilde-SS`, `lem:Lco-simple` (+ proof), `sta-res`, `pro-res`, `equiv`, `trans-act`, `sln-Koszul`, "never be Koszul", r_N | yes, all | as in 24; proof of `lem:Lco-simple`: "there is exactly one simple module over `T^{λ,λ*}_0` killed by all `E_i`"; `κ(2) < 2ρ^∨(λ)` ⇔ a black strand right of the 2nd red | cyclotomic `T^{λ,λ*}`, weight 0 — as used |
| 1806.07519 `co:tilde-main`, `co:main`, `ex:parity`, `th:intro1`, `lem:tildeP-crystal`, `th:non-integral`, ±-conventions | yes, all | quotes exact; `_+P` kills `κ(1) > 0` (black left of first red), `_-P` kills `κ(ℓ) < n` | integral R with red strands far apart: `P̃ = T̃` (ex:parity) |
| 1209.2463 intro Thm. | yes | "isomorphic to `T̃^λ ⊗ K[t]` … steadied quotient … `T^λ ⊗ K[t]`"; "If char K = 0 then Y is semi-simple"; no "Koszul" | — |
| 1407.0964 Prop. 5.17 `ghw`, §9.1 (3)–(6) | yes | "For any choice of quantization, `O_g` is highest weight and `D^b(O_g) → D_{O_g}` is an equivalence"; (5) "equivalent by Soergel's functor to a regular infinitesimal block of parabolic BGG category O [BGS 3.5.1] … standard Koszul" | BLPW standing assumption: finitely many fixed points |
| 1010.2001 Lemma 5.6, Lemma 8.25, Thm. 3.6, Thm. 4.9 | yes (numbers agree with the section counters) | `C_{0,α} = supp(gr L_α)`; "A is Koszul and B is its Koszul dual" (A = the algebra without the boundedness relation, B finite-dimensional) | ω_1 only |
| 2203.12429 (KWWY) | yes | title "Lie algebra actions on module categories for truncated shifted Yangians"; 0 occurrences of "Koszul"; `co:wKLR`, `thm:O-steady`, `lem:real-reduction`, `prop:non-integral irrep` exist; bound "`|φ_e − φ_e′| > Σ v_i`" exists (its number "8.15" not checked) | — |
| 1904.05415, 2011.06029, 2001.07584 | yes | no Koszulity theorem. 2001.07584 (2026-07) Thm. A: `D^b(GT̃_χ) ≅ D^b(T^χ-gmod) ≅ D^{b,mix}_{G_χ}(V)`, with `D^{b,mix} := T^χ-dggmod`, and (1′) linear complexes ≅ (3) `P_χ`-equivariant perverse sheaves, "Koszul dual in a certain sense" — not a Koszulity statement | different Coulomb branch (full flag quiver) |
| 2105.06039 l. 3921; 2406.04258 | yes | "Parameters u and ħ may be set to 1 by rescaling the algebra generators" (exact); ADLSZ over `ℂ[ħ, η]`, smoothness assumed, no "Koszul" | peripheral |
| BGS 1996 3.3, 3.5.1, 2.5.2; Ovsienko; Webster–Weekes–Yacobi; Li | **not accessed** (not on arXiv or not fetched) | 1312.7357 confirms the use of BGS 3.5.1 and that the equivalence "is *not* simply taking sections of the D-module" | — |

## 5. Line-by-line notes on the new proofs

* **Prop. 24.1.**
  * Steps 1–4 are correct. Step 2 matches KIHRT: the proof identifies `Hom(P^κ, L_co) = 0` for `κ(2) < 2ρ^∨(λ)` with
    `E_iL_co = 0`.
  * The equivalence "killed by Γ_- ⇔ killed by all E_i" holds because a black strand right of W_R forces the rightmost
    strand to be black.
  * Step 5: |Irr T^+| counts graded simples up to shift. `dim(V(ω)⊗V(ω^*))_0 = |Wω|` since the weights of V(ω^*) are
    −Wω. Correct.
  * Step 6: KTWWY `co:main` is about the parity algebra; `ex:parity` gives `P = T` in our regime.
* **Lemma 24.3.** The proof is correct as written (positivity forbids regraded degree ≤ 0 between distinct types). The
  conclusion is "constant on components of the degree-1 quiver of the c-grading". The data make the question moot
  (constant 0).
* **Prop. 24.6.**
  * Step 1 needs positivity (minimal resolutions exist by graded Nakayama) and End(L_T) = κ. Both are fine.
  * Steps 2–4: L and every L_T in question are T^+-modules (resp. T^-), so Thm. 24.4 applies to them.
  * The Koszul grading of T^+ is the quotient grading, by `thm:O-fully-faithful`. Its simples are the self-dual ones:
    the multiplicity spaces in `Y_s = ⊕ IC_ν ⊗ V_{ν,s}` are palindromic because `Y_s` is a proper pushforward of a
    shifted constant sheaf. So "j = h" is literally Webster's normalisation, and §3.1 confirms it.
  * Step 5 is correct.
* **Remark 24.9.** Correct (E8). Choosing i with `⟨ω+ω^*, α_i^∨⟩ = 0` is essential: for i adjacent to a red strand the
  basic algebra is an oriented 2-cycle, which is Koszul (cf. the example in 1611.06541 §Koszul).
* **Lemma 24.11.** Correct: `z^p m_a ∈ F_{(p−1)d} ⊂ F_{pd−1}` and `gr U` is commutative. It needs a split Γ-action, and
  the symbols of Γ must cut out the GT zero fibre (the definition of Λ_0).

## 6. Literature (task item 4)

Searched with generic terms: Koszulity of non-cyclotomic KLRW / tensor product algebras; Gelfand–Tsetlin categories;
quiver Schur algebras; affine highest weight. Found:
* Webster 1209.2777 and 1312.7357 (type A, cyclotomic);
* Hu–Mathas, cited in KIHRT `sln-Koszul` (cyclotomic);
* Maksimau 1307.6013 (cyclotomic quiver Schur);
* Brundan–Losev–Webster 1310.0349 (Koszul graded lifts of category O for gl(m|n): highest-weight tensor product
  categorifications);
* Brundan–Stroppel arc algebras (two-block parabolic O, which is the *cyclotomic* T^+ for Gr(k,n) via KIHRT `equiv`);
* Kleshchev 1405.3328, BKM, Murata 2412.12903 (affine quasi-hereditary structure of KLR algebras, no Koszulity);
* Mathas–Tubbenhauer (cellularity);
* Maksimau–Minets 2504.17430 (stratification).

None covers the non-cyclotomic block of `T̃^{(ω,ω^*)}_{ω+ω^*}`. For Gr(k,n) the non-cyclotomic block is a category of
integral GT-type modules over `U(gl_n)/J` (KTWWY Cor. 6.x, Mirković–Vybornov). The closest theorem, 2001.07584, treats
all integral GT modules of gl_n (a different Coulomb branch) and proves derived equivalences with mixed sheaves, but not
Koszulity. **The verdict "open" stands.**

One route the author did not list, suggested by §3.3: the W-symmetry of the chamber quotients. Saito/Kato reflection
functors on KLR algebras, or Lusztig–Maffei–Nakajima reflections `M_ξ ≅ M_{wξ}`, made compatible with `thm:steadied`,
would give Koszulity of every `A/I^ξ_{>0}`. With `lem:stratification` (unconditional for every ξ) and (†′) per chamber,
this would extend Prop. 24.6 to 33 / 113 / 131 types and Cor. 24.7 to all W-translates. That leaves exactly the 1 / 11 / 12
extra types open.

## 7. Repair list for the fixer

1. §1.1, §0, §5 L1: cite 21 Remark 1.2 (explicit rescaling, valid over ℚ and over the Laurent ring) instead of
   20 Lemma 1.1 (needs H1; (b) only gradewise). Add: the q-grading = Webster's KLRW grading (F21c `cd` table) (E1).
2. Thm. 24.4: replace steps 1–2 by `thm:wKLR` (framed group, or Künneth for K[t]) → WebwKLR 3.5 / 1409 §5.1 →
   `thm:steadied` (unconditional part) → `lem:stratification` at β = 0. Add the Tor argument (Brundan Lem. 7.3) and the
   orientation remark (E2). Drop (†′) from this theorem.
3. Thm. 24.2 / 24.4: one sentence on base change from ℂ to κ ⊇ ℚ, and on the char-p data (E5).
4. Lemma 24.3 Application: justify self-duality of each IC_ν (E6). Record that the constant is 0 (§3.1).
5. Prop. 24.6 / Cor. 24.7 / Status: add the data test of §3.1 (scripts `checks/R24_types_test.py`; log
   `checks/R24_logs/types_test.log`) and the sharpened form "j = h in the self-dual normalisation". Note that
   Cor. 24.7's prediction also holds for D_4 ω_1 (E3).
6. Remark 24.8: move (†′) to the Koszulity input (E7). Add the chamber test of §3.3 as [computed] evidence
   (`checks/R24_chambers.py`; logs `chambers.log`, `chambers_post.log`), with the steadiness model stated.
7. Thm. 24.10, last bullet: "iff the resolution is linear" (E4).
8. Remark 24.9: "in Webster's grading" (E8). §3.4 (K): fix v / w (E9). §3.4 "for the cup alone": label [expected] (E10).
9. Table under Prop. 24.6: fill E_7 ω_7 = 15 302 509 (`checks/R24_counts.py`).
10. 23 §2's observation about representative states holds on the left only; on the right, supports are needed (§3.1).

## 8. Not verified

* BGS 1996 (3.3, 3.5.1, 2.5.2), Ovsienko, Webster–Weekes–Yacobi, Li's thesis: not accessed.
* Webster's `lem:E-filtration` (the graded triangular basis): read, not re-proved.
* That the 11 / 12 types left outside in D_4 / sl_5 are, by name, the "extra" types of 23: counts agree; names checked
  only for sl_4.
* Theorem numbers inferred from counters: 1409.4461 "Thm. 2.19, 5.1, 5.5, Cor. 5.4" and KWWY "8.15" (labels and
  statements verified, numbers not).
