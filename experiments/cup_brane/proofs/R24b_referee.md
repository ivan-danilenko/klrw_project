# R24b — Referee report on `24_literature_koszul.md`, round 2 (§§6–8, revised Status)

## RESUME NOTES (saved after every finished step)

* 2026-11-30, start. Read README_FOR_PROVERS, 24 in full (1039 lines), R24 in full.
* Plan: (1) Prop. 24.19 / Lemma 24.21 line by line + data tests + independent self-duality test (sl_4 ω_2, D_4 ω_1 if
  feasible); (2) Thm. 24.13 against TeX sources (1611.06541, 1409.4461, Brundan 2305.05122 §7); (3) Thm. 24.16, (†b)_ξ;
  (4) §7 counts with own code; (5) §8.1; (6) R24 repair list applied?
* 02:15 Step 1a DONE (math of 24.19/24.21, §2 below). Step 1b DONE: `checks/R24b_sdfiber.py` (fibre criterion, own ⋆,
  no Singular): sl_4 ω_2, all 180 states, original and dual complex: 178 acyclic (⇒ exact), the 2 cup states give
  Λ^•(ℚ⁴) in internal degrees 0,2,…,8 (orig) / −8,…,0 (dual) ⇒ (SD) holds with R^⋆ ≅ L⟨−8⟩ (log
  `R24b_logs/sdfiber_A3_w2.log`, 35 s); negative control (`--neg`) d² ≠ 0 at 122 / 134 states.
* Step 2 (literature) DONE: fresh TeX of 2305.05122, 1611.06541 (v 2026-08), 1409.4461, 1209.2463, 1309.3796 in the
  session scratchpad `R24b_lit/`. Brundan §7 counters: workout 7.1, **previousl 7.2**, previousc 7.3 (Cor.), mercedes 7.4,
  extvanishingt 7.5 — the author is right, R24 mis-numbered.
* 02:40 Step 4 DONE: `checks/R24b_counts.py` (log `R24b_logs/counts.log`): all 13 rows of the §7 table reproduced; C also
  by brute force (distinct W-translates of Schubert fixed-point sets) for |W| ≤ 1920.
* 02:50 Step 3a DONE: `checks/R24b_regions.py` (logs `R24b_logs/regions_*.log`): EXHAUSTIVE enumeration of all regions of
  the refined steadiness + Weyl arrangement (62 / 3300 / 3300 regions): |Irr T^ξ| = |W/W_P| in every region, quotient
  constant on Weyl chambers, exactly |W| quotients, union 33 / 113 / 131, extras as named in 24 §8.1.
* 03:05 Step 1c DONE: `checks/R24b_palin.py` (log `R24b_logs/palin.log`): the multiplicity tables of all 34 / 143 / 124
  types are symmetric under h ↦ 2N − h (sd normalisation) — the numerical shadow of (SD) holds in all three cases.
* 03:10 D_4 ω_1 (SD) by the fibre criterion: 2 cup states ✓ (`sdfiber_D4_w1_cup.log`), random states in 6 chunks of 16
  (`sdfiber_D4_w1_s11..16.log`; one process per chunk: klrw caches exceed 4 GB after ~40 states).
* Report written (this file). Remaining: D_4 chunk results → §2.4; rerun of the author's script (copy with redirected
  output paths, `checks/R24b_selfdual_rerun.py`).
* 03:30 D_4: 90+ random states done, all pass (both complexes acyclic, d² = 0, controls positive). Started the chain (one
  job at a time): sl_5 ω_2 (`23_data/kosz_A4_w2.json`, 5 cup states + 2×16 random states,
  `R24b_logs/sdfiber_A4_w2_*.log`), then the rerun of 24_selfdual (`R24b_logs/rerun24_selfdual_A3_w2.log`).
* 04:00 ALL DONE. D_4: 96/96 random + 2 cup states pass. sl_5: 5/5 cup + 32/32 random pass. Rerun of 24_selfdual
  identical to the author's output. (A first chain stalled on a self-matching `ps | grep`; it was stopped and rerun by hand;
  no job overlapped with another >1 GB job.) `sdfiber_D4_w1_r20.log` and `…_r100.log` are runs killed by the 4 GB
  watchdog (klrw caches); their states are superseded by the chunk logs. Nothing left to do.

## 0. Summary

The new part of 24 is sound. No fatal error. The two results that now carry the programme — **Prop. 24.19** (positivity +
a Calabi–Yau duality of the cup ⇒ linearity at a type) and **Lemma 24.21** (self-dual resolution ⇒ that duality) — are
correct. I checked every inequality, the grading bookkeeping and the shifts (§2). Lemma 24.21 needs one repair: the
resolution must be **finite**. This is a hypothesis, not a consequence of (SD). Two simplifications are worth adopting:
* the shift in (SD) is forced: "R^⋆ ≅ L up to shift" suffices;
* (SD) gives the symmetric multiplicity table directly, and positivity of L's own resolution then gives linearity. No
  Tor/Ext adjunction is needed, and no positivity of the resolutions of the other simples.

**(SD) for sl_4 ω_2 is confirmed independently.** I used a different method: a fibre criterion with exact linear algebra
over ℚ, my own implementation of ⋆, no Singular. The method is proved in §2.3. It checks all 180 states. The same method
gives (SD) for **D_4 ω_1** (both cup states, 96 random states) and for **sl_5 ω_2** (all 5 cup states, 32 random
states) at every state tested (§2.4). Neither case had been tested before. The Ext polynomials of all 34 / 143 / 124 types are palindromic about t^N, which is the numerical shadow of
(SD).

**Theorem 24.13 is correct.** The quotes match the sources. On Brundan's numbering, **the author is right and R24 was
wrong**: `previousl` is Lemma 7.2, and 7.3 is Corollary `previousc`.

**Theorem 24.16 is correct given (†b)_ξ.** The split (†) = (†a) + (†b)_ξ matches the two clauses of 1409.4461's (†).
Lemma 24.15 is a correct and useful reformulation. The author's reduction of (†b)_ξ to one unchecked step in Webster's
proof is accurate. I sharpen it (§4.3) but cannot close it. The finite verification had two gaps:
* "all chambers" rested on 20 000 random ξ. I close this with an exhaustive enumeration of all regions.
* mod p was used for characteristic 0. I give the argument that closes it, modulo one standard input: char-0 characters
  of the simples are linearly independent.

The §7 table is reproduced exactly; §8.1 is correct. All ten repairs of R24 were applied.

## 1. Verdict per claim

| claim | verdict | note |
|---|---|---|
| R24 repair list (E1–E10 + table + 23 §2 note) | **all applied** | checked item by item (§7) |
| Lemma 24.12 (steadiness condition) | correct with repair (E5) | the criterion characterises the *split* loadings (generators of `I_c`); isomorphic idempotents need not satisfy it; downstream unaffected |
| Remark after Def. (quotient depends on the Weyl chamber; `\|W\|` quotients) | **now verified exhaustively** (R24b) | 62 / 3300 / 3300 regions of the refined arrangement; constant on Weyl chambers; 24 / 192 / 120 quotients |
| Thm. 24.13(a) | correct | `thm:steadied` first sentence; its proof is for arbitrary ξ (charge ξ_j + i) |
| Thm. 24.13(b) | correct | `lem:E-filtration` + `lem:stratification`; full statement via Brundan Lemma 7.2 (`previousl`) ⇒ `Tor^A_{>0}(Â,Â) = 0`; orientation remark correct |
| Thm. 24.13(c) | correct | |
| Thm. 24.13(d) (`τ = θ∘μ`, `τ(I^ξ) = I^{w_0ξ}`) | correct | relations checked under μ (one same-colour crossing in each braid-defect word) |
| Brundan 7.2 vs 7.3 | **author right** | TeX counters: shared theorem counter per section; §7 = `tuper`: 7.1 `workout`, 7.2 `previousl`, 7.3 `previousc` (Cor.), 7.4 `mercedes` |
| Lemma 24.14(1) (†a) stability-free | correct with repair (E4) | 1409 `alg-bla`'s proof is "only a sketch" in the source |
| Lemma 24.14(2) (✠) | correct | `dagger-implies-maltese` uses only "simples are summands of L" + `formal-pure` |
| Lemma 24.14(3) (†b) only for ±C_+ in the literature | correct with repair (E3) | 1611.06541 *asserts* (†) "for the ADE quiver case" citing 1409 Thm 5.1, with no restriction on ξ; the cited proof covers (†a) and (†b) for one chamber only |
| Lemma 24.15 (`\|Irr T^ξ\| ≥ \|W/W_P\|`, equality ⟺ (†b)_ξ) | **correct** | each step checked against 1611 (unsteady ⇒ unstable), 1409 `red-functor`/`preO-quotient`, BLPW 5.17, 1409 §4.4 (Maffei, H×𝕊-equivariant) |
| Thm. 24.16(i),(ii) given (†b)_ξ | correct | `thm:O-fully-faithful`, `rem:steady`, 1409 Cor. after `maltese-koszul`, 1409 Prop. §2.5 (quadratic dual) |
| Thm. 24.16(iii) | correct | BGS Cor. 2.5.2 (read: "artinian ring: any two Koszul gradings give isomorphic graded rings") + 1409 §4.4 Prop. |
| "(†b)_ξ verified in all 24/192/120 chambers (mod p)" ⇒ Cor. 24.17.2 | correct with repair (E2) | "all chambers" now exhaustive (R24b); mod p → char 0 needs the decomposition-map argument of §4.4 |
| §6.3 reduction of (†b)_ξ to one step | accurate; sharpened (E6) | only the *framed* Levi factor needs the pO check; unframed factors are automatic (Lusztig) |
| §6.3 item 5 (type A: `Φ_ξ(L) = L`) | correct (conditional) | degree bound `Ext^m(IC_x, IC_y) = 0` for `m > d_x + d_y` re-derived |
| Lemma 24.18 + §7 table | **correct** | all 13 rows, totals, % and extras reproduced; brute force agrees for `\|W\| ≤ 1920` |
| §8.1 extra types | correct | descriptions match the names in the data (1 / 11 / 12); Richardson construction checked |
| §8.1 sl_4 ω_2: extra type in no chamber quotient | **correct** | in fact *every* support state of `L_Q` (12 states) begins and ends with colour 2 |
| **Prop. 24.19** | **correct** | inequalities, shifts, normalisation checked (§2.1); only dimension equalities are used |
| Cor. 24.20 | correct | KIHRT `serre` and the Theorem in §Functoriality quoted correctly; `fin-dim` gives perfectness |
| §8.2(b1),(b2) | correct as [expected]; one sentence to relabel (E7) | "Strong form: then RHom_{T̃}(L,T̃) ≅ …" does not follow; [heuristic] |
| §8.2(c) | correct as a reduction | needs `S ↪ ∇_S` (true: S simple, eS ≠ 0) |
| §8.2(d) | correct | |
| **Lemma 24.21** | **correct with repair (E1)** | finiteness of the resolution must be a hypothesis; the shift is forced; simpler proof available (§2.2) |
| §8.3 computation | **confirmed independently** (R24b) | different method; all 180 states; ⋆ tested on random products; the author's script, rerun, reproduces its output exactly |
| Conj. 24.22 | fine as a conjecture | add finiteness; now supported for D_4 ω_1 and sl_5 ω_2 at all tested states (§2.4) |
| Revised Status | correct with repairs E1–E3 | |

## 2. Question 1: Prop. 24.19 and Lemma 24.21

### 2.1 Prop. 24.19, line by line

*Conventions.* `M⟨j⟩_d = M_{d−j}`, so `P_T⟨j⟩` is generated in degree j. Then:
* the multiplicity of `P_T⟨j⟩` in `P_h` is `dim Ext^h(L, L_T⟨j⟩)` (degree-0 graded Ext);
* "linear" means j = h;
* positivity for a simple S placed in degree 0 of the positively graded basic algebra (`B_0 = ∏κ`) means
  `Ext^h(S, S'⟨j⟩) ≠ 0 ⇒ j ≥ h` (graded Nakayama, induction on h).

These are the conventions of Prop. 24.6, so the statements are consistent.

*Which positivity.* The positivity used is Theorem 24.2 = 1611.06541 `cor:pos-grading`: "graded Morita equivalent to an
algebra which is semi-simple commutative in degree 0, and non-negatively graded". It is proved over ℂ and transferred to
κ ⊇ ℚ (R24 E5). It is stated in Webster's grading, which is the project's q-grading (R24 E1). Its normalisation is the
self-dual one c^{sd} (Lemma 24.3 + (S); equal to 21's offsets on the nose, R24 §3.1).

The algebra statement gives positivity of the minimal graded projective resolution of every graded simple, by graded
Nakayama over the locally finite, bounded-below basic algebra of `T̃_ν`. Prop. 24.19 uses this for L and for S. Both are
simple; no other modules are involved.

*Proof.*
1. `Ext^h(L, S⟨j⟩) ≠ 0 ⇒ j ≥ h`: positivity for L.
2. (CY_S) gives `Ext^{2N−h}(S⟨j⟩, L⟨2N⟩) = Ext^{2N−h}(S, L⟨2N−j⟩) ≠ 0`.
3. Positivity for S gives `2N − j ≥ 2N − h`, i.e. `j ≤ h`.

Both inequalities point the right way. What the proof uses:
* only *dimension equalities* `dim Ext^h(L,S⟨j⟩) = dim Ext^{2N−h}(S⟨j⟩,L⟨2N⟩)`; no naturality, no functoriality;
* no self-duality of S;
* that both L and S sit in degree 0 of the positive normalisation. (CY_S) is invariant under simultaneous shifts of L and
  of S, so this is no restriction.

*The shift is forced.* If (CY_S) held with `L⟨m⟩` in place of `L⟨2N⟩`, the argument would give `j ≤ h + (m − 2N)`.
Taking S = L, h = j = 0 gives `Ext^{2N}(L, L⟨m⟩) ≠ 0`. Linearity at the type of L (Prop. 24.6; the cup is in `Irr T^+`)
then forces m = 2N. So "(2N, 2N) diagonal" is not an extra assumption once Prop. 24.6 is known.

*Finiteness.* Prop. 24.19 itself needs no finite global dimension. All Ext groups involved are finite-dimensional, since the
minimal resolutions are by finitely generated projectives.

*Verdict:* **correct.**

### 2.2 Lemma 24.21, line by line

1. **Finiteness (E1).** "Let P_• → L be the minimal resolution (finite, …, length 2N)" is asserted, not proved.
   * It is needed. If P_• is infinite, `Hom(P_•, T̃)` is no longer a projective resolution of R, and the Tor step fails.
   * (SD) does not imply it. Over a self-injective algebra `Ext^{>0}(M, A) = 0` while pd M = ∞.
   * Length 2N does follow from (SD) once P_• is finite: for a minimal finite resolution of length ℓ, `Ext^ℓ(L, T̃) ≠ 0`
     by graded Nakayama.
   * *Repair:* make "pd L < ∞" a hypothesis of Lemma 24.21 and part of Conj. 24.22. It holds in the computed cases.
     Alternatively prove it from Brundan arXiv:2305.05122 Thm. `birdie` (§11), which I read: "A unital, both left and right
     graded Noetherian, each A_λ of finite graded global dimension ⇒ A has finite graded global dimension". `T̃_ν` is unital
     and Noetherian (finite over its central polynomial ring). The finite global dimension of the Cartan algebras of
     Webster's graded triangular basis (`lem:E-filtration`) would have to be checked.
2. **Tor step.** `Hom(P_h, Y) = Hom(P_h, T̃) ⊗_{T̃} Y` holds for f.g. projective P_h and any Y. With P_• finite and (SD),
   `Hom(P_•, T̃)` is a graded projective resolution of R placed in degree 2N. So `EXT^h(L, Y) ≅ Tor_{2N−h}(R, Y)` as graded
   spaces, the grading being by the degree of the maps. ✓
3. **Duality step.** The graded adjunction `HOM_A(Y, R^∨) ≅ HOM_κ(R ⊗_A Y, κ)` is degree-preserving. Duals of projective
   right modules are injective. So `Tor_k(R,Y)^∨ ≅ EXT^k(Y, R^∨)`. ✓
4. **Bookkeeping, done explicitly.**
   * The degree −j part of `EXT^h(L,Y)` is `Ext^h_0(L, Y⟨j⟩)`.
   * Its dual is `EXT^{2N−h}(Y, R^∨)_j = Ext^{2N−h}_0(Y⟨j⟩, R^∨)`.
   * `(M⟨k⟩)^⊛ = M^⊛⟨−k⟩`, so `R^∨ = (R^⋆)^⊛ = (L⟨−2N⟩)^⊛ = L^⊛⟨2N⟩`.

   This is exactly (CY). The identity `R^∨ = (R^⋆)^⊛` as left modules is right: `(a·f)(r) = f(r·⋆⋆a) = f(ra)`.
5. **`L^⊛ ≅ L`.** `L^⊛` is simple and killed by `Γ_+ + Γ_-` (⋆ fixes every e(s)), so `L^⊛ ≅ L⟨k⟩` by Prop. 24.1 (graded).
   The palindromic character gives k = 0.
6. **The shift is forced.** Suppose only `R^⋆ ≅ L⟨k⟩` for some k.
   * R is the cokernel of a minimal map into `Hom(P_{2N}, T̃)`. A simple R forces `P_{2N} = P_L⟨−k⟩`.
   * Linearity at the type L (Prop. 24.6) gives −k = 2N.

   So (SD) may be stated "up to shift", and step 5 is not even needed.
7. **A shorter proof** (no Tor/Ext, no positivity of the resolutions of other simples).
   * Under (SD), `Hom(P_•, T̃)^⋆` is a *minimal* projective resolution of `R^⋆`: its components are again radical
     elements.
   * By uniqueness of minimal resolutions it equals `P_{2N−•}⟨−2N⟩`. Hence `m_{h,T,j} = m_{2N−h,T^⋆,2N−j}`.
   * Positivity of L's resolution gives j ≥ h, and applied at `T^⋆`, `2N − j ≥ 2N − h`. So j = h.
   * In the normalisation of 24, where `T^⋆ = T` (R24 §3.1), (SD) is *equivalent*, numerically, to the symmetry of the
     multiplicity table.

*Verdict:* **correct with repair E1.** Steps 6–7 are improvements, not repairs.

*A remark on what (SD) is.* `T̃_ν` is free of finite rank over the central ring Z of colour-symmetric polynomials in the dots
(Krull dimension |ν| = 4 for sl_4 ω_2). So `RHom_{T̃}(L, Hom_Z(T̃,Z)) = RHom_Z(L,Z)` is concentrated in degree |ν| = 4.
(SD) puts `RHom_{T̃}(L, T̃)` in degree 2N = 8. So `Hom_Z(T̃, Z) ∉ add T̃`: T̃ is not a Gorenstein Z-order, and (SD) is not
a formal consequence of an order-theoretic Frobenius structure. pd L = 8 > dim Z, as for quasi-hereditary orders. This is consistent
with route (b1): 2N is the dimension of the Coulomb branch, |ν| that of its Gelfand–Tsetlin subalgebra.

### 2.3 The fibre criterion (my method for (SD); proof)

**Lemma R1.** Let `S = κ[y_1, …, y_n]` with `deg y_i = 2`, `C` a bounded complex of f.g. graded free S-modules, and
`F := C ⊗_S κ`.
* (a) `H(F) = 0 ⟺ H(C) = 0`.
* (b) If every `H_q(C)` is finite-dimensional and `H_j(F) = 0` for all j > n, then `H_q(C) = 0` for q ≥ 1.
* (c) If moreover `H_k(F)` has dimension `binom(n, k)`, concentrated in internal degree `d_0 + 2k`, then
  `H_0(C) ≅ κ⟨d_0⟩`.

*Proof.*
* (a) ⇐: a bounded exact complex of projectives is split. ⇒: by graded Nakayama, `C = C_min ⊕ (contractible)` with
  `C_min ⊗ κ` having zero differential. So `0 = H(F) = C_min ⊗ κ`, and `C_min = 0`.
* (b) Use the Künneth spectral sequence `E²_{p,q} = Tor^S_p(H_q(C), κ) ⇒ H_{p+q}(F)`, with `d^r: E_{p,q} → E_{p−r,q+r−1}`.
  * Suppose `q_max ≥ 1`. The corner `E²_{n,q_max} = Tor_n(H_{q_max}, κ)` is the (shifted) socle of a non-zero
    finite-dimensional module, so it is non-zero.
  * No differential leaves it (target row q > q_max) and none enters it (source column p > n).
  * So `H_{n+q_max}(F) ≠ 0`, a contradiction.
* (c) By (b), `H(F) = Tor_•(H_0(C), κ)`. Then:
  * `Tor_0` is 1-dimensional, so `H_0(C)` is cyclic, generated in degree `d_0`;
  * `Tor_1` is n-dimensional in degree `d_0 + 2`, so the annihilator is minimally generated by n independent linear forms.
    These are a basis of `S_2`, so `H_0(C) = S/m`. ∎

*Application* (`checks/R24b_sdfiber.py`). Fix a state s and put `S_s = κ[dots at the left end, state s]`.
* By the basis theorem in klrw's normal form (dots at the left), `e_sT̃e_t` is S_s-free on the dot-free basis braids
  s → t. So `e_sT̃⋆(g_a)`, a graded summand, is free.
* `e_sQ` (Q = the ⋆-dual complex) is a bounded complex of free S_s-modules.
* Its fibre F_s is a finite complex. Its basis is the dot-free braids. A component is computed as a klrw product followed
  by dropping every term that carries a dot.
* `H(Q) = Ext^{2N−•}(L,T̃)^⋆` is finite-dimensional. It is finitely generated and killed by the positive part of Z: a
  central element acts on `Ext(L, −)` through L, and on L by 0.

So Lemma R1 applies at every state, separately. At a state outside the cup's support, "F_s acyclic" ⟺ "e_sQ exact".
At the cup states, the pattern `Λ^•(κ^n)` in degrees `d_0 + 2k` with nothing above n ⟺ "e_sQ exact in degrees ≥ 1 with
`H_0 = κ⟨d_0⟩`".

For the *original* complex P the same test is a control. If F_s is acyclic at every non-support state, then `H_{≥1}(P)` is
supported on the cup states. It is then a `T^+`-module (killed by Γ_+), hence finite-dimensional (T^+ is finite-dimensional),
and (b) applies there too. *(This upgrades 23's coinvariant criterion, Lemma 18.5 there, whose support-state pattern was
recorded only as a necessary condition: once all non-support states are acyclic, it is sufficient.)*

### 2.4 Results

* **sl_4 ω_2, all 180 states** (log `R24b_logs/sdfiber_A3_w2.log`, 35 s, 0.6 GB).
  * ⋆ test, independent of the data: on 300 random pairs of basis elements with dots, `⋆⋆ = id` and
    `⋆(xy) = ⋆(y)⋆(x)` hold in all cases.
  * All components are homogeneous of degree 1; the shifts are σ_a = h(a) (the file is in the sd normalisation).
  * **Original complex:** 178 states acyclic; the two cup states `W2 2 1 3 2 W2`, `W2 2 3 1 2 W2` give
    `H(F_s) = [1,4,6,4,1]` in internal degrees 0, 2, 4, 6, 8. By Lemma R1 and the T^+ argument, P is a resolution of L
    (this reproduces 23 §16.1 by another method).
  * **Dual complex:** 178 acyclic; the two cup states give `[1,4,6,4,1]` in degrees −8, −6, −4, −2, 0. So
    `Ext^i(L,T̃) = 0` for i ≠ 8 and **`R^⋆ ≅ L⟨−8⟩`**: (SD) holds, with the shift of Lemma 24.21.
  * d² = 0 on every fibre.
  * Controls: dropping the top map creates homology at 180/180 states. Doubling one component (`--neg`, log
    `sdfiber_A3_w2_neg.log`) gives d² ≠ 0 at 122 / 134 states (orig / dual).
* **Rerun of the author's script** (`checks/R24b_selfdual_rerun.py` = `24_selfdual.py` verbatim, with only the output paths
  moved to `R24b_logs/rerun24_*`; log `R24b_logs/rerun24_selfdual_A3_w2.log`, 39 s, 0.6 GB). It reproduces 24 §8.3 line by
  line:
  * ⋆⋆ = id on 438 + 100; anti-multiplicative on 1886 pairs;
  * d² = 0, exact in degrees ≥ 1 at 180/180 states;
  * `H_0` 1-dimensional exactly at the two cup states;
  * control non-zero at 180/180.

  The dual complex it writes is identical to the author's `24_logs/selfdual_dual_A3_w2.json` (all summands and components
  equal).
* **sl_5 ω_2** (complex `23_data/kosz_A4_w2.json`, 692 summands, 5164 components, 2N = 12, n = 6): at all **5 cup states**
  both the original and the dual complex give `[1,6,15,20,15,6,1]`, in degrees 0, …, 12 and −12, …, 0 respectively (log
  `sdfiber_A4_w2_cup.log`). **32 distinct random states** (seeds 21, 22; logs `sdfiber_A4_w2_s21.log`, `…_s22.log`, about
  3–4 min and 2.1 GB per chunk): **all acyclic for both complexes**, d² = 0, controls positive.
* **D_4 ω_1** (complex `23_data/kosz_D4_w1.json`, 554 summands, 3843 components, 2N = 12; 6 dots, so n = 6):
  * both cup states `W1 1 2 3 4 2 1 W1`, `W1 1 2 4 3 2 1 W1`: original `[1,6,15,20,15,6,1]` in degrees 0, …, 12; dual the
    same pattern in degrees −12, …, 0 (log `sdfiber_D4_w1_cup.log`);
  * **96 distinct random states** (6 chunks of 16, seeds 11–16; logs `sdfiber_D4_w1_s11…s16.log`, about 2 min and 2 GB per
    chunk): **all 96 acyclic for both the original and the dual complex**, d² = 0 on every fibre, and every control positive.

  Caveat: the dual's homology is `Ext(L, T̃)^⋆` only if the original complex is a resolution. That is proved here at the
  tested states only, so for D_4 this is evidence, not proof. A complete proof needs all 5040 states: about 7.5 s per state
  (both complexes), i.e. about 10.5 h in chunks of 16 states. This is a cheap, worthwhile follow-up.
* **Numerical shadow of (SD) in all three exact cases** (`checks/R24b_palin.py`, log `R24b_logs/palin.log`, from 21's mod-p
  tables). In the sd normalisation, every one of the 34 / 143 / 124 types is linear, and its multiplicity table is symmetric
  under h ↦ 2N − h. That is, all Ext polynomials are palindromic about t^N. In the raw degrees of the files, 8 types have
  offset c_T = ±1 (2 in sl_5, 6 in D_4); the symmetry holds after the offset, as it must.

### 2.5 The rest of §8.2

* **(b1).** Auslander–Gorenstein + Cohen–Macaulay ⇒ `Ext^i_𝒜(L,𝒜) = 0` for i ≠ 2N is standard (grade 2N for GK-dimension 0).
  However, "(CY) in D(𝒜-mod) given pd L < ∞" needs pd L < ∞ over the singular 𝒜. And the "Strong form: then
  `RHom_{T̃}(L, T̃) ≅ L^⊛[−2N]`" does not follow from a statement in the weight category, because T̃ is not a weight module.
  *Repair:* relabel the sentence [heuristic] (E7).
* **(b2)** is [expected]; fine.
* **(c)** is correct as a reduction. One point needs stating: S ↪ ∇_S, which holds since S is simple with eS ≠ 0.
* **(d)** is correct.

## 3. Question 2: Theorem 24.13 against the sources

Read from the TeX sources (arXiv e-prints downloaded afresh into the scratchpad; not executed).
* **Brundan 2305.05122 §7.** Theorem, lemma, corollary, proposition, definition, remark and example share one counter,
  numbered within sections; equations have their own counter.
  * §7 ("Truncation to upper sets", `tuper`) contains, in order: `workout` = Lemma 7.1, **`previousl` = Lemma 7.2**
    ("`Tor^A_m(1_iÂ, V) = 0` for all m ≥ 1", V with a Δ-flag), `previousc` = **Corollary** 7.3 (i^* preserves short exact
    sequences of Δ-flagged modules), `mercedes` = Lemma 7.4 (the lemma Webster cites), `extvanishingt` = Theorem 7.5.
  * **The author is right; R24's "Lemma 7.3" was a slip.**
  * The author's derivation of `Tor^A_{>0}(Â, Â) = 0` is correct: `Â1_j = i^*(A1_j)` has a Δ-flag by 7.1 + 7.3, then
    apply 7.2. So is the step from there to all Â-modules: `Â ⊗^L_A M = M` for Â-modules M.
  * Brundan's standing assumptions (Def. 1.1 `raspberries`: locally finite-dimensional, bounded below, lower finite poset)
    hold. Webster's `lem:E-filtration` asserts the graded triangular basis.
* **Orientation.** Brundan (A3): `X(s,t) ≠ ∅ ⇒ ṡ > ṫ` ("we have reversed the partial order … lowest weight"). Webster: X
  can be non-empty only if `β_τ ≥ β_σ`, and `ξ^∨` is the unique maximal element (`lem:xi-maximal`, new in v 2026-08). So the
  orders are opposite, as both 24 and R24 say. At β = 0 nothing depends on it.
* **`thm:steadied`** (1611 v 2026-08): first sentence unconditional. The proof treats an arbitrary ξ: charge
  `c(j) = ξ_j + i`, `ξ_∞ = −Σξ_iv_i`. So 24.13(a) holds for every generic ξ. ✓
* **`lem:stratification`**: "`Ext^i_{A/I_{>β}}(M,N) ≅ Ext^i_A(M,N)`", "a standard argument (see [Brundan, Lem. 7.4])". ✓
* **1209.2463 §2.6.** Unsteady is defined for *modules* (summands of `M_1 ∘ M_2` with `wt M_1 >_c wt M_2`); `I_c` consists of
  the elements factoring through unsteady projectives. "Visually: a horizontal slice whose induced loading is `i_1 ∘ i_2`
  with `|i_1| >_c |i_2|`."
  * Lemma 24.12 characterises the loadings that *split* unsteadily. A projective `T̃e(s)` can be unsteady without s
    splitting: `(1 3 | W_L …) ≅ (3 1 | W_L …)` through the invertible crossing, when `ξ_3 < 0 < ξ_1 + ξ_3`.
  * Since `I^ξ` is defined as the ideal generated by the split ones, nothing downstream changes. Only the word "iff" in
    Lemma 24.12 should be qualified (E5).
  * The real ∞-strand crosses black strands invertibly. So its position is immaterial and the case analysis of step 2 is
    complete. One sentence should say so.
* **Sign convention (E8, cosmetic).** In Lemma 24.12, ξ ∈ −C_+ gives T^+. 1409.4461 §5.1 says "positive powers of the
  determinant characters" give T^λ. Both signs are covered, so this is harmless.
* **24.13(d).** Under μ, `x_1ψ − ψx_2 = r ↦ x_2ψ − ψx_1 = r`, repaired by `ψ_cc ↦ −ψ_cc`. Each braid-defect word on
  `(c,c',c)` or `(k,W_k,k)` contains exactly one same-colour crossing, so the defect signs are preserved. θ is a diagram
  automorphism; degrees are symmetric. My check of the steadiness transfer: `(w_0ξ)·θd = ξ·(w_0θd) = −ξ·d`. ✓

## 4. Question 3: Theorem 24.16 and (†b)_ξ

### 4.1 The split
1409.4461's (†) (§2.6) reads, verbatim: "we have chosen a set B of rational lifts such that each simple module in pO is a
summand of a shift of L, and every simple with unstable support is a summand of `L_ϑ` for `ϑ ∈ B` unsteady."
* These two clauses are exactly (†a) and (†b)_ξ.
* 1611.06541's (†) adds "every weakly unsteady σ is unsteady"; its (†′) is (a)+(b) restricted to `Ext(L,M) ≠ 0`.
* pO is stability-free (1409, l. 1043: "the natural category whose reductions lie in O_g for any different choice of GIT
  stability condition").

**The split is correct.**

### 4.2 What the literature has
* 1409 Thm 5.1 (`alg-bla`):
  * its proof is a "sketch" (pullback to a larger framing, `lem:red-zero`) and yields (†a) only;
  * (†b) for the tensor-product stability is Li 8.2.1(4) (quoted in §5.1);
  * the other extreme chamber follows from that one by τ and Lemma 24.15 (or by Li for the reversed datum).
* **However, 1611.06541 (l. 2630) states "(†) holds for the ADE quiver case in [Webqui, Th. 5.1]" with no restriction on ξ.**
  So (†b)_ξ for all chambers is *claimed* in the literature but not *proved* there. *Repair E3:* say so.

### 4.3 The reduction to one step
I read the Proposition after (†′) in 1611 and its proof.
* The (†b)-part uses Conjecture `cuspidal` only to make the Levi-level sheaf M′ of `lem:unstable-induce` a summand of an
  induction from `𝕍_{β''} = 0`.
* After that, transitivity `Ind_{β'} ∘ Ind_{γ''} ≅ Ind_{kβ'+γ''}` with `⟨ξ, kβ'+γ''⟩ > 0` gives an unsteady `L_σ`.
* (†a) for the Levi datum plus "M′ ∈ pO(Levi)" replaces the conjecture. **The author's reduction is accurate.**

Sharpened (E6):
* For the framed group, `(G_β, 𝕍_β)` = ∏_{k≠0} (unframed ADE datum on `V_{•,k}`) × (framed datum on `V_{•,0}` with the
  same framing W and the tensor-product flavour).
* On the unframed factors (†a) holds for *every* simple equivariant D-module: finitely many orbits, connected stabilisers,
  and every IC is a Lusztig sheaf in finite type.
* So the only unchecked point is: the framed factor of M′ is 𝕋-regular with singular support in its relative precore.
  `T^*𝕍_β ∩ precore(V) ⊆ precore(𝕍_β)` is immediate. What is missing is a singular-support estimate for the hyperbolic
  restriction that produces M′.
* Also used, as by Webster: the chamber of `kβ'+γ''` indexes an idempotent in `I'_φ`.

I could not close the step. I found no reason it should fail: M is a summand of L by (†a), so M′ comes from a Lusztig-type
sheaf.

### 4.4 Is the finite verification enough for characteristic 0?
Two gaps, both closable.
1. **"All chambers."** R24 sampled 20 000 random ξ and found |W| distinct quotients. That every chamber was met, and that
   the quotient depends only on the Weyl chamber, were inferences.
   * `checks/R24b_regions.py` enumerates *all* regions of the common refinement of the steadiness arrangement (all prefix
     and suffix weights, 11 / 35 / 35 hyperplanes) and the Weyl arrangement: 62 regions (sl_4), 3300 (D_4), 3300 (sl_5).
     Exact rational arithmetic, sage `HyperplaneArrangements`.
   * In **every** region `|Irr T^ξ| = |W/W_P|`. The quotient is constant on Weyl chambers. There are exactly 24 / 192 / 120
     quotients, the cup is in all of them, and the union is 33 / 113 / 131. The extras are exactly 24 §8.1's names: sl_4
     `K[12|34]`; D_4 the 11 listed; sl_5 the 12 listed.
2. **mod p → char 0.** Use reduction modulo p of a T̃_ℤ-stable lattice in a char-0 simple. Dimensions of `e(s)`-parts are
   preserved, so `supp(L_T^{(0)}) ⊇ supp` of every composition factor of the reduction.
   * Hence the decomposition map sends `K_0(T^ξ_ℚ-fd)` into `K_0(T^ξ_{𝔽_p}-fd)`.
   * If it is injective, then `|Irr_0 T^ξ| ≤ |Irr_p T^ξ| = |W/W_P|`, and Lemma 24.15 (a char-0 statement) gives equality,
     i.e. (†b)_ξ in characteristic 0. Theorem 24.16 then gives linearity at every char-0 chamber type.
   * Injectivity follows from linear independence of the char-0 characters of simples. This is standard for KLR algebras
     (Khovanov–Lauda); for T̃ it should be cited or argued (e.g. via the standard stratification, KIHRT `tilde-SS`).
   * The *count* 33 / 113 / 131 in char 0 additionally needs a support-compatible bijection of simples (unitriangular
     decomposition numbers). Otherwise the statement is "linear at all char-0 chamber types, |W/W_P| per chamber".

   *Repair E2:* add this paragraph; relabel Cor. 24.17.2 and the Status line accordingly.

### 4.5 Theorem 24.16 itself
Given (†b)_ξ, steps 1–5 are correct as written.
* I checked `thm:O-fully-faithful` and `rem:steady`, the Corollary after `maltese-koszul` ("fixed points isolated and (✠)
  ⇒ O_g Koszul"), 1409 Prop. §2.5 (under (✠) `R^!` is the quadratic dual of R), the §4.4 Prop. ("φ induces an equivalence
  `(O_g)^η_ν ≅ (O_g)^{wη}_{wν}` for any fixed cocharacter 𝕋 → H"), and BGS 2.5.2.
* Lemma 24.15 step 3 uses Maffei's isomorphism, which 1409 proves H×𝕊-equivariant (𝕋 ⊂ H). ✓

## 5. Question 4: §7 counts

`checks/R24b_counts.py` (log `R24b_logs/counts.log`; plain python3; own Cartan data, orbits, |W_J| from component types,
Kostant partition function).
* **All 13 rows agree with 24**: |W|, |W/W_P|, 2|W/W_P|−1, C, #types, C/#types and extras. That is 7, 15, 33, 131, 473,
  113, 373, 883, 1115, 44 929, 13 349, 16 363, 732 949 and 7, 15, 34, 143, 561, 124, 449, 1120, 1630, 97 301, 32 948,
  50 604, 15 302 509.
* Brute force for |W| ≤ 1920: enumerate W as permutations of Wω, take the T-fixed-point sets of the Schubert varieties
  (minuscule Bruhat order = weight order with covers μ → μ + α_i), and count distinct translates. It reproduces C in all 9
  small cases.
* Lemma 24.18's proof is correct. (a): `P_i X_v = X_v ⟺ ⟨μ,α_i^∨⟩ ≤ 0` for minuscule μ. (b): conjugacy of Borels inside
  the stabiliser. Cosmetic: the letter P is used both for the stabiliser and for `P_ω`.

## 6. Question 5: §8.1

* **Intersections of translated Schubert varieties.**
  * `{V ⊆ ℂ^{[n]∖L}}` and `{V ∩ U ≠ 0}` (U a coordinate subspace) are Schubert varieties for coordinate flags. ✓
  * Richardson claim: for disjoint blocks B, B′, the flag "B′, then the rest, then B" passes through `ℂ^{[n]∖B}`, and its
    opposite through `ℂ^{[n]∖B′}`. ✓
  * D_4: `{y_j = 0} ∩ Q` is the tangent hyperplane section at `e_{−j}`, the Schubert divisor up to translation. `{y_1 =
    y_{−1} = 0} ∩ Q = Q^4`. ✓
  * The counts 1 + 1 + 8 + 1 = 11 and 2 + 5 + 5 = 12 match the extras found by the exhaustive enumeration, by name.
* **The two-line proof for sl_4 ω_2** is correct. The character of `L_Q = K[12|34]` (`23_data/chars_A3_w2.json`) is
  supported on 12 states, **all** of the form `2 … 2`: a colour-2 strand at the far left and at the far right. Every
  support state is therefore unsteady for every generic ξ (prefix α_2 if ξ_2 < 0, suffix α_2 if ξ_2 > 0). One support state
  suffices for the proof; the full picture makes the geometric remark ("one Schubert condition for B, one for B^-") exact.

## 7. R24's repair list: applied?

1. E1, 21 Remark 1.2 ✓ (§1.1, §0, L1).
2. E2 chain ✓ (Thm. 24.4 steps 1–5, Tor argument, orientation).
3. E5 base change ✓.
4. E6 (S) / sd normalisation, constant 0 ✓.
5. E3 data tests ✓.
6. E7 ✓.
7. E4 ✓.
8. E8, E9, E10 ✓.
9. E_7 entry ✓.
10. 23 §2 left-only note ✓.

The one correction to R24 (Brundan 7.2 vs 7.3) is right.

## 8. Errors, ranked by severity

None is fatal. None invalidates a stated theorem.

**E1 (moderate; Lemma 24.21, Conj. 24.22, Status).** The finiteness of the minimal resolution is asserted, not proved, and
it is needed (§2.2.1).
* *Repair:* add "pd L < ∞" as a hypothesis, or prove it via Brundan Thm. `birdie` + finite global dimension of the Cartan
  algebras of `lem:E-filtration`.
* Optional: state (SD) up to shift (the shift is forced by Prop. 24.6), and add the short proof §2.2.7.

**E2 (moderate; Cor. 24.17.2, §0, §6.3 "Status of (†b)_ξ", Status).** "verified mod p in all 24/192/120 chambers" had two
gaps:
* the sampling;
* char p ≠ char 0.

*Repair:* cite the exhaustive enumeration (`checks/R24b_regions.py`, `R24b_logs/regions_*.log`) and add the
decomposition-map argument of §4.4, with its input (linear independence of char-0 characters of simples of T̃) labelled.

**E3 (minor; Lemma 24.14(3), §6.3).** "(†b)_ξ … in none of the sources read" should say that 1611.06541 *asserts* (†) for the
ADE quiver case for its arbitrary ξ by citing 1409 Thm 5.1. The cited proof covers (†a), and (†b) only for the tensor-product
chamber (the opposite chamber by symmetry).

**E4 (minor; Lemma 24.14(1)).** 1409 `alg-bla`'s proof is explicitly "only a sketch" (including the descent from `p^*M` to M).
Say so.

**E5 (minor; Lemma 24.12).** "s is unsteady iff (i) or (ii)" characterises the *split* loadings. Idempotents isomorphic to
them, e.g. via an invertible crossing of non-adjacent colours, are in `I^ξ` without satisfying (i)/(ii). Reword. Add one
sentence on the ∞-strand.

**E6 (minor; §6.3, reduction).** Sharpen as in §4.3: only the framed Levi factor needs the pO check.

**E7 (minor; §8.2 (b1)).** "Strong form: then `RHom_{T̃}(L,T̃) ≅ L^⊛[−2N]`" → [heuristic]. Optionally add the remark of §2.2
(T̃ is not Gorenstein over its centre: degree |ν| vs 2N).

**E8 (cosmetic; Lemma 24.12 Consequences).** Note the sign convention versus 1409 §5.1's "positive powers".

**E9 (cosmetic; Lemma 24.18).** P is used for two different parabolics.

## 9. Citation table (read in the TeX, fresh download, this round)

| cited in 24 (new part) | found? | statement checked | remark |
|---|---|---|---|
| Brundan 2305.05122 §7: `workout`, `previousl`, `previousc`, `mercedes` | yes | 7.1, **7.2**, 7.3 (Cor.), 7.4; statements as used | author's numbering correct |
| Brundan Def. 1.1, Thm. `birdie` (§11) | yes | assumptions; finite graded gl.dim criterion | for E1 |
| 1611 `thm:steadied`, `rem:steady`, `lem:unsteady-unbounded`, Def. (weakly) unsteady | yes | as quoted; proof for arbitrary ξ | |
| 1611 `lem:E-filtration`, `lem:xi-maximal`, `lem:stratification` | yes | graded triangular basis for the KN stratification of the given ξ | orientation opposite to Brundan |
| 1611 (†), (†′), Proposition after (†′) + proof, Conj. `cuspidal`, `lem:unstable-induce` | yes | as described in 24 §6.3 | 1611 l. 2630 claims (†) "for the ADE quiver case" (E3) |
| 1611 `thm:O-fully-faithful` | yes | "If (†′) holds, `RHom^*(red L, red L)^op ≅ A_ξ` as a formal dg-algebra" | |
| 1409 (†) §2.6, `dagger-implies-maltese` | yes | two clauses; proof uses only clause (a) | |
| 1409 Prop. §2.5, `maltese-koszul`, Cor. after it | yes | quadratic dual under (✠); isolated fixed points + (✠) ⇒ O_g Koszul | |
| 1409 pO definition, `red-functor` | yes | "natural category whose reductions lie in O_g for any … stability" | |
| 1409 `alg-bla` + proof, Li 8.2.1(4) lemma, `red-zero` | yes | proof is a sketch; (b) for the tensor-product chamber via Li | E4 |
| 1409 §4.4 Maffei Prop. (H×𝕊-equivariant) and Prop. "(O_g)^η_ν ≅ (O_g)^{wη}_{wν}" | yes | verbatim | |
| 1209.2463 §2.6 (charge, unsteady, I_c) | yes | as in §3 above | E5 |
| 1309.3796 `serre`, `fin-dim`, Theorem in §Functoriality | yes | `𝔖L_co ≅ L_co(−4⟨λ,ρ⟩)[−4ρ^∨(λ)]`; "Ext^{4⟨λ,ρ⟩}(L_co,L_co) ≅ Hom(L_co,L_co)^*"; T^λ minuscule highest weight, finite gl.dim | Cor. 24.20 |
| BGS Cor. 2.5.2 | yes (text extraction in the shared scratchpad) | "Let A be an artinian ring. Then any two Koszul gradings on A give rise to isomorphic graded rings." | Thm. 24.16(iii) |
| Tingley–Webster (MV polytopes), Björk/Levasseur, Khovanov–Lauda | not read | — | the MV-polytope sketch is now superseded by the exhaustive enumeration in the three cases |

## 10. Repair list for the fixer

1. Lemma 24.21: add the hypothesis pd L < ∞ (or the `birdie` route). State (SD) up to shift and derive the shift from
   Prop. 24.6. Optionally replace the proof by §2.2.7. Same hypothesis in Conj. 24.22 and the Status (E1).
2. Cor. 24.17.2, §0 bullet 2, §6.3 "Status of (†b)_ξ", Status: replace "R24's data verify in all chambers (20 000 random ξ)"
   by the exhaustive enumeration (`checks/R24b_regions.py`). Add the mod-p → char-0 paragraph of §4.4 with its input
   labelled (E2).
3. Lemma 24.14(3) / §6.3: "claimed in 1611 (l. 2630 of the TeX) without restriction on ξ; proved only for the
   tensor-product chamber" (E3). Lemma 24.14(1): "sketch in the source" (E4).
4. Lemma 24.12: "s splits unsteadily iff …"; note that `I^ξ` also contains idempotents isomorphic to split ones; one
   sentence on the ∞-strand; sign convention vs 1409 §5.1 (E5, E8).
5. §6.3 reduction: the Levi decomposition and that only the framed factor needs the pO check (E6).
6. §8.2 (b1): "Strong form" → [heuristic] (E7). Optional: the not-Gorenstein-over-the-centre remark.
7. §8.3: record the independent confirmation (`checks/R24b_sdfiber.py`, `R24b_logs/sdfiber_A3_w2.log`), the D_4 / sl_5
   evidence (cup states + random states) and the palindromicity of all Ext polynomials in the three cases
   (`checks/R24b_palin.py`). Conj. 24.22's "Not tested for D_4 ω_1" is now out of date.
8. Optional follow-up (cheap): run `R24b_sdfiber.py D4_w1` (and `A4_w2`) over all 5040 states in chunks of 16 (about 10.5 h
   each). With Lemma R1 and the T^+ argument this would *prove* that 23's complexes are the minimal resolutions and that
   (SD) holds for D_4 ω_1 and sl_5 ω_2.
9. Lemma 24.18: rename the stabiliser parabolic (E9).

## 11. What I verified independently

* Prop. 24.19 and Lemma 24.21: all inequalities and the graded bookkeeping (§2.1–2.2); the shift-forcing argument; a
  shorter proof.
* (SD) for sl_4 ω_2 at all 180 states, by a different method: fibre criterion (Lemma R1, proved), own ⋆ tested on random
  products, exact ℚ linear algebra, no Singular. Controls positive. Log `R24b_logs/sdfiber_A3_w2.log`, `…_neg.log`.
* (SD) for D_4 ω_1 at both cup states and at 96 random states, and for sl_5 ω_2 at all 5 cup states and at 32 random
  states (§2.4). These are the first tests of (SD) beyond sl_4.
* Rerun of the author's `24_selfdual.py` (path-redirected copy): identical output and dual complex.
* Palindromicity / symmetric tables for all types of the three exact cases (`R24b_logs/palin.log`).
* Exhaustive chamber enumeration: (†b)_ξ (in the form `|Irr T^ξ| = |W/W_P|`, mod p) in every region; |W| quotients;
  union 33 / 113 / 131; extras by name (`R24b_logs/regions_*.log`).
* The whole §7 table (`R24b_logs/counts.log`).
* Brundan's numbering; the quotes of 1611/1409/1209/1309 and BGS 2.5.2 that the new part relies on.
* The support of the sl_4 extra type (all states `2 … 2`).

## 12. Not verified

* The finite global dimension of the Cartan algebras of Webster's triangular basis (E1 route via `birdie`).
* The singular-support step of §4.3 (the remaining gap in (†b)_ξ for general chambers).
* Linear independence of char-0 characters of simples of T̃, and unitriangularity of decomposition numbers (inputs of §4.4).
* D_4 ω_1 and sl_5 ω_2 at the untested states (both are about 7.5–9 s per state with `R24b_sdfiber.py`).
* Li's thesis, Maffei's paper, Tingley–Webster: not accessed.
