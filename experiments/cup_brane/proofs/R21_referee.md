# R21 — Referee report on `21_koszul_route.md` (first round)

## REVIEW NOTES (kept at the top; saved after every claim)

* 2026-11-29. Refereed text: the committed version only (`git show HEAD:experiments/cup_brane/proofs/21_koszul_route.md`,
  commit fa65cc7, 486 lines), read from a scratch copy. The second round the author is appending is not refereed.
* Background read: README_FOR_PROVERS, PROOFS §1–§2, 02 (all), 20 §§0–1, 5, 7, 15 §1. Scripts read: 21_top, 21_dual,
  21_block, 21_branes. Logs read: `21_logs/*`.
* Done:
  * Claim 1 (ω_1): every step by hand. The model of `B` was checked against klrw (`R21_omega1.py klrw`, n ≤ 4). The
    Ext formula was recomputed from a minimal resolution over `B`, without the I-brane (n ≤ 4), and the Euler identity
    was checked (n ≤ 8).
  * Claim 2: own exact reproduction (`R21_sl4.py`, over ℚ, parameters 1, plus random rationals for sl_4 ω_2) of **all
    five** stored branes. sl_4 ω_2 includes the whole block. Every number of 21 §2.2 / §4 is reproduced; what goes
    beyond them is listed below.
  * Claim 3: Koszul-theoretic status settled by Lemma R1 (§B.3).
  * Claim 4: literature, from the sources (a delegated reader quoted the LaTeX sources and arXiv pages; the decisive
    passages of BLPW 2012 and Aganagic were re-read by me).
* Report complete. sl_4 ω_2 log `R21_logs/sl4_one.log` holds all its checks (`--extra --block`).

## Summary verdict

**No fatal error.** The proved ω_1 statements (Prop. 2.1, 2.2, §3.1) are correct. All the computed numbers of §2.2
and §4 are **correct**. I reproduced them **exactly over ℚ**, so the mod-p caveat no longer applies to them. The
reproduction covers sl_4 ω_2, D_4 ω_1, D_4 ω_3 and sl_5 ω_2 with both chain sets, and uses an independent algorithm.

There are five repairable points.

1. **The Koszul-space comparison (§4, §0 "so the cup's minimal resolution is the Koszul complex") is not independent
   evidence.** For any non-negatively graded `B` with `B_0` semisimple, the diagonal multiplicities of the minimal
   resolution of `L` *are* the Koszul spaces `e_T K_h e_c` (Lemma R1(a); MOS Prop. 17 for Ext). So "Koszul spaces =
   multiplicities" is *equivalent* to "the minimal resolution is linear", which §2.2 had already computed. Conversely,
   a linear minimal resolution *is* the Koszul complex with the Koszul differential (Lemma R1(b)). This needs neither
   generation in degree 1 nor quadraticity.
   * This repairs the "Consequence" of §4.2′, which cites BGS from memory with a hypothesis that was not checked.
   * It also proves Prop. 2.3(1) and (2′) for **every** n.
2. **A literature omission.** BLPW, *Hypertoric category O* (arXiv:1010.2001, Adv. Math. 231 (2012)), Lemma 8.25,
   proves Koszulity of exactly the GDKD algebra **with relation A1 deleted**. By Prop. 2.1(3) this is the ω_1 basic
   algebra. So the whole ω_1 block is Koszul by the literature.
   * "That `B` is Koszul is … not proved here" and "Koszulity proved only in the cyclotomic case" (§0(4), §5, Status,
     commit message) must be corrected.
3. **An observation that is false.** "Every type's Ext polynomial is `t^z` times the Poincaré polynomial of a product of
   projective spaces, quadrics or Grassmannians" (§0, §2.2) fails.
   * Counterexample: 8 types of D_4 ω_1 (and of D_4 ω_3) have Ext polynomial `t·(1+s)(1+s²)²`, `s = t²`.
   * Since `b_2 = 1`, such a product would have a single factor of dimension 5 with 8 cells, and no projective space,
     quadric or Grassmannian has that.
   * The same argument refutes the Status conjecture "Ext polynomials = shifted cohomology of products of partial flag
     varieties": no `G/P` with `P` maximal has dimension 5 and 8 cells.
4. **The exchange-term interpretation (§3.2, §6) is wrong in its stated reason and false beyond sl_4 ω_2.**
   * In sl_4 ω_2 the 8 exchange components restrict to single arrows ✓. Both their endpoints are *indecomposable*
     vertex projectives, so they are not "arrows between Serre summands", and they are not "needed because `P_I` is a
     sum of two indecomposables".
   * In D_4 ω_1 (8 of 96) and sl_5 ω_2 (20 of 136), exchange components also restrict to isomorphisms and to
     degree-2 maps.
5. **An overstated verdict.** "No higher-order corrections" holds automatically for every linear complex over a
   non-negatively graded algebra, so it adds nothing to linearity. "Closed form" is a restatement: `B` and `B^!` have
   no description beyond ω_1, as the author concedes.

There are also several cosmetic points (§C). The verdict "viable for generic parameters" is supported, but only as
*computed for the minimal model of the cup module*:
* ω_1: proved;
* sl_4 ω_2, D_4 ω_1, D_4 ω_3, sl_5 ω_2: exact computation.

Koszulity of the algebra beyond ω_1 is not tested.

## A. Claim 1 (ω_1, all n) — **correct**; one under-claim, one omission

* **Remark 1.1** — correct for gradings induced by functionals on the (F2) grading group.
  * I re-derived it: `φ(δ_c) = 2φ(ε_{cc'}) = 2φ(ε_{cW})` on a connected diagram, hence `φ(dot) = 2a`,
    `φ(ψ_{cc}) = −2a` and `φ(adjacent or red crossing) = a`.
  * The §0 / §3.1 phrase "the only grading with parameters in degree 0" is too strong. Inner regradings (shifting the
    idempotents) also have parameters in degree 0, and §2.2 uses one (the type offsets). Cosmetic (C3).
* **Remark 1.2** — fine as a sketch. The rescalings can be chosen asymmetrically, so no square roots of parameters
  are needed; 20 Lemma 1.1 is the complete version over an algebraically closed field.
* **Prop. 2.1** — correct. Checked step by step:
  * **(1)** If `o(s) = o(s')`, then `β(s,s')β(s',s) = e(s)`, by 02 Lemma 2.3 with no edge flipped twice. If not,
    every element of `e(s)Ae(s')Ae(s)` has `q`-degree ≥ 2. This rules out isomorphisms with *any* shift, not only
    degree 0.
  * `End(P_s) = S`, and `S_0 = κ` is local.
  * An orientation `b` of the path is realised with 0 before `n+1` iff `b ≠ 0…0`. For `b` neither all 0 nor all 1, the
    endpoints are incomparable.
  * **(2)** Generation in degree 1:
    * every `a_{bb'}` is a product of single flips (flip the edges `0 → 1` first, so that `0…0` is never hit);
    * `S_1 e_b` is spanned by the ≥ n available 2-cycles, because any n of the `Q_x` are independent.
  * The kernel of `B_1 ⊗ B_1 → B_2` is as stated. A length-2 path flips 0 or 2 edges; the 2-flip paths go to `a_{bb''}`
    with coefficient 1; the 2-cycles go to `Q_x e_b`.
  * **(3)** The identification with GDKD Def. 3.1 without A1 is correct. The quiver on all feasible chambers of `n+1`
    generic affine hyperplanes in an `n`-space has `Σ_{i≤n} C(n+1,i) = 2^{n+1} − 1` vertices. Two feasible chambers
    whose sign vectors differ in one place are adjacent (convexity).
    * `B` satisfies A2 and A3 with `t_x ↦ Q_x`, so the algebra Ã defined by A2, A3 surjects onto `B`.
    * In Ã, `e_α Ã e_β` is free of rank one over Sym. BLPW 2012, §8.6 (proof of Thm. 8.24, before Lemma 8.25), states this for the A1-deleted
      algebra. `e_b B e_{b'}` is free of rank one over `S` (02 Lemma 2.6), so the surjection is an isomorphism.
    * Caveat (cosmetic): "chambers" need a real arrangement. Take real nonzero parameters (e.g. all 1) and fix the
      coordinate orientations so that the missing sign vector is `0…0`. Then transport to arbitrary nonzero parameters
      by 20 Lemma 1.1.
  * **Omission (repairable, R2).** BLPW, *Hypertoric category O*, Lemma 8.25 (v5 corrects its proof), proves that this
    A1-deleted algebra `A^!_pol(η^!,−)` is **Koszul**, with Koszul dual the finite-dimensional `A(−,ξ) ≅ A_ext`. So the
    whole ω_1 block is Koszul, and Prop. 2.3(3) is superseded.
* **Prop. 2.2** — correct. Checked step by step:
  * (1) With 02 Lemma 1.4 (`o_x = α_{x+1}γ_x`) I checked all six term types (int L, int R, (i), (ii), (iii) both
    cases). Each flips exactly one edge: `c−1`, `c`, `l`, `k`, `c−1`, `c` respectively.
  * (2) `Σ o_x = n+1 − |A| − |C|`, since `x+1 ∈ A` and `x ∈ C` exclude each other. Hence `Δ_q = hdeg + n + 1`.
  * (3) The bijection `v ↔ (b, k)` with `b_k = 1` holds, and `hdeg = 2·#{x<k : b_x = 1} + z(b)`.
  * Cosmetic (C4): over the Laurent ring `R`, "local", "minimal" and "dim Ext" need a field; read "over generic κ".
  * **Independent check** (`R21_omega1.py`):
    * (A) klrw, polynomial parameters, n ≤ 4: the realised order bits are exactly the `b ≠ 0`; 5 / 45 / 329
      isomorphisms between states with equal bits (n = 2, 3, 4); all 2-cycles equal `Q_x` (4, 18, 56, 150 of them for
      n = 1…4); all non-backtracking length-2 paths equal the long diagram (2 / 30 / 156 / 580).
    * (B) A minimal graded resolution of `L = L_{1…1}` over the model `B`, computed from scratch with exact ℚ arithmetic
      and random rational parameters, in internal degrees ≤ 2n+2, without the I-brane:
      * for n = 1, 2, 3, 4: 4, 12, 32, 80 generators;
      * **no off-diagonal generator**;
      * `Ext^*(L, L_b) = t^{z(b)}(1 + t² + … + t^{2(|b|−1)})` for all 3 / 7 / 15 / 31 types.
    * (C) The Euler identity `Σ_b E_b(−t) t^{d(T,b)} = δ_{T,c}(1−t²)^n` holds for n ≤ 8.
    * Logs: `R21_logs/omega1_klrw.log`, `omega1_res.log`, `omega1_res_n4.log`, `omega1_euler.log`.
* **Prop. 2.3** — correct as computed, but under-claimed.
  * Items (1) and (2′) hold for **all n**, by Prop. 2.2 and Lemma R1: a minimal linear resolution is the Koszul
    complex, and `dim e_b K_h e_c` equals the minimal multiplicity.
  * The "Reading" paragraph argues "both complexes are minimal linear resolutions, hence isomorphic". This presupposes
    that the Koszul complex is exact, which was not shown. Lemma R1(b), or Koszulity by BLPW, fills this (C9).
* **§3.1** (polynomial parameters) — correct.
  * The functionals making all terms of degree 1 are exactly those with `φ(E_x) = 1`.
  * With `φ(t), φ(u) > 0`, every admissible polynomial rescaling `g` has `g(1) ≥ f(1) ≠ 1` (02 Cor. 6.5 minimality),
    so the rescaled brane is not linear.
  * For n = 1, `x_1 ∉ ℤ[r,u]·u_1x_1` at `b = 01`, so the algebra is not generated in degree 1 over `R_pol`.

## B. Claim 2 (computations) — **all numbers correct (now exact over ℚ)**; two interpretive errors

### B.1 Method of 21_top / 21_dual, as asked

* **Minimal model.** No Gaussian elimination is done. The multiplicity of `P_T⟨a⟩` in degree `h` of the minimal model
  is computed as `dim H_h(Hom(P_•, L_T⟨a⟩))`, the "top complex".
  * This is valid for any bounded complex of finitely generated graded projectives over a locally finite graded
    algebra. It needs graded Krull–Schmidt and `End(P_T)_0 = κ`; the latter is asserted for every representative.
  * It gives the *terms* of the minimal model. The minimal differential itself is never built.
  * Because positivity holds, linear terms make the complex linear: every component then has normalised degree 1. So
    "the minimal model is linear" is a statement about the minimal model, not only about the vertex projectives.
    `Δ_q = h` is the separate, weaker vertex-level statement.
* **Summands and types.**
  * Primitive idempotents of `(e_sAe_s)_0` are the right objects for graded projectives.
  * Divided powers appear as shifted summands, e.g. `P(…22…) = P'⟨h+1⟩ ⊕ P'⟨h−1⟩`. The shift scan `ρ ∈ [−4, 4]` is
    complete in all five cases, because the minimal braid degree is ≥ −4.
  * Locality of the non-representative corners is only checked heuristically in 21_top (random minimal polynomials).
    R21 certifies it: every final corner is one-dimensional, in all five branes and in the sl_4 block.
* **A gap in the positivity check (repairable, R5).**
  * 21_top scans normalised degrees `m ∈ [−4, 0]` only. With type offsets ±1 (D_4, sl_5) normalised degrees down to
    `−6` are possible, so the check was incomplete there.
  * R21 scans the complete range (from the minimal braid degree) in all five cases. Positivity holds.
* **The mod-p proxy.**
  * Random nonzero parameters mod p give, over `F̄_p`, an algebra and brane isomorphic to parameters 1. The argument of
    20 Lemma 1.1 works in any characteristic, since the parameter degrees are independent. So only "char p vs char 0"
    matters.
  * For data that are integral at parameters 1, ranks can only drop mod p. Fewer cancellations would make the minimal
    model *larger* and look *less* linear. The mod-p computation therefore errs toward non-linearity, not toward false
    linearity.
  * The idempotent decomposition has no such monotonicity. It can differ only at finitely many primes.
  * All of this is moot now: the exact computation reproduces every mod-p number.

### B.2 Independent reproduction (`R21_sl4.py`; exact over ℚ, parameters 1; logs `R21_logs/*_one.log`, `sl4_rand_block.log`)

Algorithm (different from 21_top):
* q-degrees come from my own crossing table.
* There is **no per-vertex decomposition**:
  * the multiplicity of `P_T⟨a⟩` in `P_v` is the rank of the pairing
    `(e_{s_T}Ae_v)_{a−Δ(v)} × (e_vAe_{s_T})_{Δ(v)−a} → ℚ`, `(x,y) ↦ φ_T(xy)`, where `φ_T(z)` is the coefficient of
    `g_T` in `g_T z g_T`;
  * the rank of the top differential is the rank of `(x,y) ↦ φ_T(x d y)`.
* Types are found by exact splitting over ℚ, with corners certified one-dimensional and shift ranges complete.
* A completeness check holds at every vertex: the sum of the pairing ranks equals the number of primitive idempotents.

| | sl_4 ω_2 | D_4 ω_1 | D_4 ω_3 | sl_5 ω_2 (dump) | sl_5 ω_2 (canonical) |
|---|---|---|---|---|---|
| vertices / components, all of `q`-degree 1, `Δ_q = h` | 96 / 452 ✓ | 512 / 4048 ✓ | 512 / 4048 ✓ | 640 / 5381 ✓ | 640 / 5405 ✓ |
| states (1/2/3/4 summands) | 56 (32/24) ✓ | 288 (90/110/58/30) ✓ | same ✓ | 372 (115/139/74/44) ✓ | 368 (118/138/70/42) |
| summands / minimal / cancelled | 132 / 100 / 32 ✓ | 1018 / 554 / 464 ✓ | same ✓ | 1284 / 692 / 592 ✓ | same ✓ |
| types; one offset per type (linear) | 34; yes ✓ | 124; yes ✓ | 124; yes ✓ | 143; yes ✓ | 143; yes ✓ |
| normalised offsets of all summands | {0: 116, ±1: 8} ✓ | {0: 774, ±1: 116, ±2: 6}, 102 vertices ✓ | same ✓ | {0: 972, ±1: 148, ±2: 8}, 128 vertices ✓ | same ✓ |
| terms by `h` | 1,6,10,24,18,24,10,6,1 ✓ | 1,9,26,35,83,76,94,76,83,35,26,9,1 ✓ | same ✓ | 1,10,21,57,77,129,102,129,77,57,21,10,1 ✓ | same ✓ |
| cover `Ext^*(L,L)` | `H^*(Gr(2,4))` ✓ | `H^*(Q⁶)` ✓ | same ✓ | `H^*(Gr(2,5))` ✓ | same ✓ |
| positivity, complete degree range | ✓ | ✓ | ✓ | ✓ | ✓ |
| `dim B_1(T,T')` ≤ 1; arrows | 180 ✓ | 948 ✓ | 948 ✓ | 1126 ✓ | 1126 ✓ |
| `B_2` spanned by products of arrows | ✓ (980 paths, 425 rel.) | ✓ (7526, 3565) — *not checked in 21* | ✓ | ✓ (9196, 4364) — *not checked in 21* | ✓ |

Further checks:
* The multisets of Ext polynomials are identical to `21_data/top_D4_w1.json` and `top_A4_w2.json`, identical between
  the two sl_5 chain sets, and identical between D_4 ω_1 and D_4 ω_3.
* sl_4 ω_2:
  * random rational parameters give the same numbers;
  * the **whole block** has 180 states, 288 summands and **34 types** ✓;
  * the vertices split as 60 / 28 / 8 (one summand / two at the same shift / `P'⟨h±1⟩`) ✓;
  * in all 14 blocks `(T, a)` with cancellation, only Serre-type and adjacent-twin vertices occur, and the number
    cancelled is twice the number of adjacent-twin summands. All 16 adjacent-twin summands cancel, and nothing at a
    one-summand vertex does. This matches "every summand of every adjacent-twin vertex cancels against a Serre-type
    summand; nothing else cancels".
* The type offsets `s_T` depend on which summand is taken as representative. Mine are {0: 118, ±1: 3} for D_4 ω_1, the
  author's {0: 118, +1: 4, −1: 2}. They are not invariants (C7).
* **Not reproduced:** the §3.2 table of restriction counts by component origin, and the example "type 8 at position 7".

### B.3 Lemma R1 (what the Koszul-space comparison does and does not show)

**Lemma R1.** Let `B = ⊕_{m≥0}B_m` be locally finite with `B_0 = ∏_T κe_T` and `L = L_c`. Put `V = B_1`,
`R = ker(V⊗_{B_0}V → B_2)`, and `K_h = ⋂_{i+j=h−2} V^{⊗i}⊗R⊗V^{⊗j}`.

**(a)** In the minimal graded projective resolution `P_• → L`, `P_h` is generated in degrees ≥ h, and its generators
in degree exactly `h` at `T` number `dim e_T K_h e_c`.

**(b)** If `P_•` is linear, then `P_• ≅ B⊗_{B_0}K_•e_c` with `d(b⊗k) = Σ_a ba⊗(a^∨⌟k)`.

*Proof.*

(a) `P_h⊗_BB_0 ≅ Tor_h(B_0,L)`, which is computed by the normalised bar complex `B_+^{⊗h}⊗L`.
* Its part in internal degree `h` is `V^{⊗h}e_c`.
* The bar term of homological degree `h+1` has no part in internal degree `h`.
* The bar differential multiplies adjacent factors; the last factor acts on `L` by 0.
* So `Tor_h(B_0,L)_h = K_he_c`. Internal degrees below `h` vanish.

(b) Let `E_h` be the degree-`h` generators of `P_h`.
* `d(E_h) ⊂ (P_{h−1})_h = V⊗E_{h−1}`.
* `d` is injective on `E_h`: a cycle of internal degree `h` would be a boundary from `(P_{h+1})_h = 0`.
* Iterating, `E_h ↪ V^{⊗h}e_c`. Then `d² = 0` puts the first two letters in `R`, and induction gives `E_h ⊂ K_he_c`.
* By (a) this is an equality, and the differential on generators is the Koszul one. ∎

(a) is MOS Prop. 17 in Tor form. Neither part needs `B` to be generated in degree 1 or to be quadratic.

**What was shown**, for each case where the minimal resolution is linear and positivity holds (ω_1: proved; the four
other cases: computed exactly):
* `L` is a Koszul module;
* its minimal resolution **is** the Koszul complex `B⊗K_•e_c` with the Koszul differential.

The §4 match of Koszul spaces with multiplicities, and its negative control, test the *code*. They add no mathematical
evidence beyond linearity.

**What was not shown:**
* Koszulity of `B` (the other simples), except ω_1, where it follows from BLPW 2012;
* quadraticity of `B` (relations in degree ≥ 3);
* generation in degree 1 beyond degree 2;
* any description of `B`, `B^!`;
* any case beyond the five branes (no cyclic word, no sl_6 ω_2, D_5, E).

### B.4 Two interpretive errors in §2.2 / §3.2

* **(R3) Ext polynomials.** I factored all of them (`s = t²`).
  * sl_4 ω_2 and sl_5 ω_2 are as stated.
  * D_4 ω_1 and D_4 ω_3 contain **8 types with `t·(1+s)(1+s²)²`**. This is `b_2 = 1`, dimension 5, 8 cells.
    * A product of positive-dimensional varieties has `b_2` equal to the sum of the factors' `b_2`, so `b_2 = 1` allows
      only one factor.
    * No projective space, quadric or Grassmannian of dimension 5 has 8 cells; neither does any `G/P` with `P` maximal.
      The candidates are `ℙ⁵`, `Q⁵` and `G_2/P_i`, all with 6 cells.
  * So the observation of §0 / §2.2 is false as stated. The Status conjecture "products of partial flag varieties" is
    contradicted.
  * Other D_4 polynomials:
    * `t(1+s)³(1+s²)` = `ℙ¹×ℙ¹×ℙ³` ✓ as the author says;
    * `t²(1+s)²(1+s²)` = `ℙ¹×ℙ³` ✓.
* **(R4) Exchange terms.** I computed the restrictions to summands of every envelope component that carries an `r`:

  | case | exchange components | restricting only to arrows | other restrictions | endpoints |
  |---|---|---|---|---|
  | sl_4 ω_2 | 8 | 8 | none | **both endpoints indecomposable** in all 8 |
  | D_4 ω_1, D_4 ω_3 | 96 | 88 | 4 of degree 0, 16 of degree 2 | mixed |
  | sl_5 ω_2 (both chain sets) | 136 | 116 | 12 of degree 0, 36 of degree 2 | mixed |

  * "Every exchange term restricts to an arrow" is true for sl_4 ω_2 (claimed only there) ✓.
  * The explanation that `r t` is "needed because `P_I` is a sum of two indecomposables" is not supported: in sl_4 both
    ends are indecomposable.
  * §6 ("the exchange terms … are just arrows between Serre summands") is false as a general statement.

## C. Claim 3 (interpretation / verdict)

* **"cup = `B⊗(B^!)^*e_cover` with the Koszul differential".**
  * Supported for the **minimal model**: ω_1 (proved), sl_4 ω_2, D_4 ω_1, D_4 ω_3, sl_5 ω_2 (exact computation),
    by §B.2 and Lemma R1(b).
  * Untested beyond these.
  * Not a closed form: `B` and `B^!` are only computed (≤ 143 types).
* **"No higher-order corrections"** is automatic for any linear complex over a non-negatively graded algebra (degree-1
  components lie in `B_1`), so it carries no information beyond linearity (R6). The complexity of the brane sits in the
  passage from the basic presentation back to the cube presentation (idempotents, isomorphisms `P_v ≅ P_T`, the
  contractible part). Nothing closed is offered for that passage.
* **"Exchange terms, dots and homotopy freedom come from the non-basic presentation and the contractible pieces."**
  * *Exchange terms:* see R4 — true only in sl_4 ω_2, and for a different reason.
  * *Homotopy freedom:* **true, and provable**, though the text does not argue it. In a linear minimal model with
    positivity, `Hom^{−1}(P_min,P_min)_0 = ⊕Hom(P_T⟨h⟩, P_{T'}⟨h+1⟩)_0` sits in normalised degree −1, so it vanishes.
    Every degree-0 homotopy of the brane therefore involves the contractible part.
  * *Dots, `r^{±1}`:* plausible (zig-zag terms of Gaussian elimination; dots also appear when an arrow between types is
    written in the cube idempotents) but not computed.

## D. Literature verification (sources read: arXiv LaTeX / HTML, ams.org PDF of BGS)

| citation in 21 | what the source states | verdict |
|---|---|---|
| Webster, arXiv:1409.4461 (v3; Math. Ann. 368 (2017) 483–536) Thm. 2.19 | Under hypothesis **(✠)**, `D^b(O_g) → D_{O_g}` is a quasi-equivalence iff `O_g` is Koszul; "similarly" for `pO_g` (from MOS Thm. 30). | Correct, but the hypothesis is (✠), not (‡) (C1). |
| … Thm. 4.6, Cor. 4.7, Cor. 5.4 | `Ext(L_ν,L_ν) ≅` the reduced weighted KLR algebra. Under (†), `D_{O_g} ≃` (steadied quotient = `T^λ`)-dg-mod and `D_{pO_g} ≃ T̃^λ`-dg-mod. "Violating loadings correspond to slices with a black strand left of all reds." | Correct (Cor. 4.7 needs (†)). |
| … Thm. 5.5, Thm. B | "If all the weights λ are minuscule, then the algebra `T^λ` is Koszul." Cyclotomic only. No statement on Koszulity of `T̃^λ` / `pO_g` (text searched). Parameters are geometric; "only covers certain special parameters". | Correct. Applies to the non-cyclotomic algebra only through the unverified criterion. |
| Webster, arXiv:1209.2777 | v1: `T^λ` Koszul for sl_n, fundamental weights, via `T^λ ≅ Ext(S,S)` over a block of parabolic O. v2 (2016) withdrawn, "superceded by" 1409.4461. | Correct. |
| BLPW, arXiv:0806.3256 (Adv. Math. 225 (2010) 2002–2049) | Def. 3.1: quiver on `F`, relations A1/A2/A3 as quoted in 21, nothing else. Thm. 5.24: `A(V)`, `B(V)` Koszul and Koszul dual for a polarized arrangement (genericity built into the definition). Proof via cube resolutions `Π_α = ⊕_{S⊂a}P_{α^S}` of standard modules and Ágoston–Dlab–Lukács. | Correct. "Needs a generic polarization" misplaces the obstruction: it is A1 (C6). |
| *(not cited)* BLPW, *Hypertoric category O*, arXiv:1010.2001 (Adv. Math. 231 (2012) 1487–1545), proof of Thm. 8.24, **Lemma 8.25** | `A^!_pol(η^!,−)` "coincides with … [GDKD 3.1] … with the relation A1 deleted"; `e_αAe_β` free of rank one over the centre; "**A is Koszul** and B is its Koszul dual. In particular, A has finite global dimension." | **Omitted, and decisive for ω_1** (R2). |
| Aganagic, arXiv:2105.06039 §1.2.4, §5.4 | "`A` and `A^∨` are related by Koszul duality"; `A^∨ = A^!` "by works of BGS"; the theorem is "really an expectation"; "Koszul property is important to understand". Cap = right thimble = simple `A`-module; cup = complex of thimbles. §5.4 also: the thimble bases are defined in a fixed chamber of the equivariant parameters `λ_a`, and moving `λ` to the opposite chamber exchanges them, "the geometric origin of the derived equivalence". | Correct, except "equivariant parameters are not discussed in connection with the duality": they are, as a chamber choice, though not as a deformation (C2). |
| Kato arXiv:1203.5254; BKM arXiv:1210.6900; Webster arXiv:1611.06541 | Kato Thm. A: finite global dimension, no Koszul statement. BKM: affine quasi-hereditary structure; "Koszul-like" resolutions of standard modules for multiplicity-free roots. 1611.06541: abstract as stated. | Correct as summarised. |
| BGS 1996, MOS 2009 ("from memory") | BGS Thm. 2.10.1 (`Ext = (A^!)^{op}`) is for **Koszul** rings only; Prop. 2.14.5 (Koszul complex of a module) needs a quadratic module over a quadratic ring. The general "diagonal Ext = quadratic dual" is **MOS Prop. 17**, for positively graded categories not necessarily generated in degree 1. | The §4.2′ paraphrase adds a hypothesis that was not checked. Replace by MOS Prop. 17 + Lemma R1(b) (C5). |
| Brundan–Losev–Webster | Not verified (the author also marks it unverified). | — |

Search for a Koszulity theorem for non-cyclotomic tensor product / weighted KLR algebras, or for `pO_g`, or for
parameter-deformed versions: **none found**. The nearest results are BLPW 2012 Lemma 8.25 (hypertoric), Maksimau
(cyclotomic quiver Schur algebras) and Mazorchuk arXiv:0812.4120 (a criterion for standardly stratified algebras).

## E. Errors, classified

* **Fatal:** none.
* **Repairable:**
  * **R1.** Present the §4 Koszul-space match as a consistency check. State Lemma R1. Derive §4.2′'s "Consequence" and
    Prop. 2.3(1),(2′) for all n from it.
  * **R2.** Add BLPW 2012 Lemma 8.25: the ω_1 block is Koszul. Correct §0(4), §5, the Status and the commit message
    ("Koszulity only cyclotomic").
  * **R3.** The Ext-polynomial observation is false (D_4 ω_1, ω_3: 8 types `t(1+s)(1+s²)²`). Restrict it. Drop or
    restate the "partial flag varieties" conjecture.
  * **R4.** The exchange terms: replace the reason given in §3.2 (in sl_4 the endpoints are indecomposable). Restrict §6
    to sl_4 ω_2; in D_4 and sl_5 they have degree-0 and degree-2 pieces.
  * **R5.** Positivity in 21_top was checked only for `m ≥ −4`. Complete range: done here, holds.
  * **R6.** Tone down "no higher-order corrections" and "closed form" (§6(i)).
* **Cosmetic:**
  * C1: Webster's hypothesis is (✠), not (‡); Cor. 4.7 needs (†).
  * C2: the Aganagic sentence on equivariant parameters.
  * C3: "the only grading" holds only among gradings induced from (F2).
  * C4: over `R`, local / minimal / Ext dims need a field.
  * C5: BGS vs MOS citation.
  * C6: the BLPW obstruction is A1, not the polarization.
  * C7: the offsets per type are not invariants.
  * C8: "not minimal once a colour repeats" generalises from three cases.
  * C9: the "Reading" paragraph presupposes exactness of the Koszul complex.

## F. What I tested independently, and the outcome

| test | script / log | outcome |
|---|---|---|
| ω_1 model vs klrw (realised bits, isomorphisms, 2-cycles = `Q_x`, squares), n ≤ 4 | `R21_omega1.py klrw 4` / `R21_logs/omega1_klrw.log` | all pass |
| ω_1 minimal resolution over `B`, no I-brane, internal degrees ≤ 2n+2, n ≤ 4 | `R21_omega1.py res` / `omega1_res.log`, `omega1_res_n4.log` | formula confirmed, nothing off the diagonal |
| ω_1 Euler identity, n ≤ 8 | `R21_omega1.py euler 8` / `omega1_euler.log` | holds |
| sl_4 ω_2 exact (params 1, and random rationals), whole block | `R21_sl4.py` / `sl4_one.log` (all checks incl. `--extra --block`), `sl4_rand_block.log` | every number of 21 reproduced; block 34 types |
| D_4 ω_1, D_4 ω_3, sl_5 ω_2 (two chain sets), exact | `R21_sl4.py … --extra` / `D4w1_one.log`, `D4_w3_one.log`, `A4_w2_one.log`, `A4_w2_canon_one.log` (+ `.json`) | every number of 21 reproduced; positivity on the full range; `B_2` generated (new); R3, R4 found |
| literature | sources quoted above | §D |

Each run took under a minute and about 1 GB, under a 12 GB / timeout guard. No file of the author was modified.
