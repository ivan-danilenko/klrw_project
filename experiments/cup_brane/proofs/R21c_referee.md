# R21c — Referee report on `21_koszul_route.md` §§9–11 (rounds 4–6: probes, coverage certificates)

## RESUME NOTES (kept at the top; saved after every step)

* 2026-11-29, start. Read: README_FOR_PROVERS, 21 (REVISION NOTES, RESUME NOTES, §§0–2 briefly, §4.4, §§9–11 and
  Status in full), R21 §B (not repeated), R21b outline, 01 Thm. A.5 + Remark A.5′, 23 §§9.5, 10, 14.1, scripts
  `21_probe.py`, `21_rankcert.py`, the round-6 logs and data files.
* Own scripts (plain python3 + numpy, no Sage / klrw / project code; all runs under `22_watch.py --mem-gb 6`, one at a
  time, logs in `checks/R21c_logs/`):
  * `checks/R21c_cert.py` — independent probe method + trace certificate + two independent missing-type searches;
  * `checks/R21c_logcheck.py` — consistency of the author's stored round-6 data;
  * `checks/R21c_char0.py` — exact trace-form ranks over ℚ (parameters 1) versus mod p.
* Done: sl_4 ω_2, D_4 ω_1 reproduced type by type (two primes); negative controls reproduced; dim E_0/rad confirmed by the
  regular representation (no V̄); logs of the four large cases consistent; triple-colour coincidence examined;
  characteristic-0 test on sl_4 ω_2, D_4 ω_1. Report body written (§§A–H).
* Done since: D_5 ω_1 full rerun (third prime, own `V′`): 449/449 types identical, 7390 → 2854, 2560/2560. Char-0 test
  passes on both cups (D_5 ω_1 1408/1408 states, sl_6 ω_2 2272/2272; author's Σm² = rank at every vertex).
  `checks/R21c_dumpenv.py` (Sage, reads 13_lib read-only) dumped the D_5 ω_5 stack to
  `R21c_logs/env_D5_w5_532143253.json.gz` (512 vertices, 3240 entries = author's).
* D_5 ω_5 stack: the full rerun with my code was too slow and was stopped
  (`R21c_logs/D5w5_full_p2147483629_s99_stopped_slow.log`). Replaced by `checks/R21c_stackcheck.py`:
  * per-vertex trace ranks 512/512 = author;
  * 8 states: 30/30 new types + 2;
  * all 46 states: **75/75 new types**, 172 stored types matched, 0 unknown
    (`R21c_logs/D5w5_stackcheck_all46_p2147483629.log`).
* **Report complete. No process left running.**

  Two inefficiencies / one weakness of my own code were fixed along the way (linear-only splitting; unreduced x-span);
  D_4 was rerun after each fix, 124/124.

## Summary verdict

| claim | verdict |
|---|---|
| Lemma 9.1 (probe characters; pairing and top-complex ranks) | **Correct as stated.** The proof cites "R21 §B.2", which describes an algorithm, not a lemma; the missing five lines are in §B.1 below. |
| Lemma 11.0 (Λ-linearity; `V̄` is an `A`-module of dimension `∏ n_c!`) | **Correct as stated.** |
| Lemma 11.1 (every simple `E_0(s)`-module occurs in `V̄_s`; rank of the trace form = `dim E_0/rad`) | **Correct as stated, over any field with non-zero parameters and `p > ∏ n_c!`.** All the hypotheses that a trace-form argument needs are addressed in the proof. I also confirmed the identity numerically without `V̄` (regular representation; 56/56 and 288/288 states). |
| Corollary 11.2 (trace certificate sharp) | **Correct as stated.** |
| Lemma 11.3 (Λ-rank certificate) | **Correct as stated.** "Independent second check" holds only in part: it reuses the same multiplicities and footprints. |
| Lemma 11.4 (generalised probes; degree window) | **Correct.** "A window of `N_0 + 1` values" holds only for homogeneous `U`. |
| "Linear" in §§9–11 | **Restricted.** The scripts test "one offset `a − h` per type", which is necessary but not sufficient for linearity in the sense of §1 and Lemma 4.4. Positivity of the basic algebra, regraded by the fitted offsets, is also needed; it is not checked for any of the four new cases. The test is vacuous for types with a single term in the minimal model: **230 of the 354 types** in each triple-colour stack. |
| §11.5 results (449 / 561 / 354 / 354 types, certified coverage, all one-offset) | **Correct over the stated `GF(p)`, and confirmed independently.** <br>• Two calibration cases and the **whole D_5 ω_1 cup** reproduced type by type: 34/34, 124/124, **449/449**, identical spans and survivors, with my own code and representation at another prime. <br>• Stored data of all four cases internally consistent. <br>• **For both cups the result also holds in characteristic 0 at generic parameters:** exact ℚ-ranks equal the mod-p ranks at every vertex state (§B.4). <br>• For the stacks, characteristic 0 is not tested. *D_5 ω_5 at a second prime: §E.3.* |
| Status discipline | **Mostly honest**, with five reporting defects (§F): §0 was not updated; the superseded numbers are not marked where they occur; a failing Λ-rank log is cited as passing; one count is wrong; the "lower ranks" inference is misleading. |

**No fatal error was found.** The most serious problem is the meaning of "linear" (§C). The probes and the certificate
establish that every type has a single offset. They do not establish that the minimal model is the Koszul complex of
Lemma 4.4, which also needs positivity of the regraded basic algebra. A three-vertex example (§C) shows that a
non-linear minimal resolution can pass the single-offset test. For the triple-colour stacks the test is moreover
vacuous for two thirds of the types.

On the positive side, the computations of §11 survived every independent check I could make:
* the D_5 ω_1 cup reproduced in full at another prime with another representation;
* for both cups, the decomposition is shown to be the characteristic-0 one;
* the D_5 ω_5 stack (one prime in round 6) reproduced at a second prime, at the vertex level (512/512) and in all 75 of
  its new types.

## A. Errors and weaknesses, ranked by severity

1. **(Q2; §9.1 "Linearity test", §11.5 last paragraph, Status round 6.)** "Linear" is decided by `lin = len(offs) <= 1`,
   with `offs` the multiset of `a − h` over the surviving summands of one type (`21_probe.analyse`,
   `21_rankcert.missing_types`). This is exactly "all surviving summands of type `T` sit at `a = h + c_T`", with a
   **free** `c_T` per type. §9.1 calls it "the definition of §1 / §2.2", but §1 defines "linear" only for a basic algebra
   that is non-negatively graded with `B_0` semisimple, and Lemma 4.4 needs exactly that, for the grading regraded by the
   `c_T`. The fitted offsets range over `−1…3` (D_5 ω_1), `0…3` (sl_6 ω_2), `−2…5` (D_5 ω_5) and `−3…5` (sl_6 ω_3)
   (`R21c_logs/logcheck.log`), so positivity in that grading is a real condition. It is not checked (the Status says so
   under "Not proved", but the headline sentences do not). For a type with survivors in one homological degree the test
   is empty. Such types are 10/449 and 15/561 in the cups, but **230/354 in each triple-colour stack**, all with a single
   summand. So "the minimal model is linear" means here only "every type has one offset". The step to "it is the Koszul
   complex" (Lemma 4.4(b)) is open for all four new cases. Repair: §H.1.
2. **(Q1(d); §11.5 last sentence; Status round 6 "Not proved".)** "Mod-p ranks at random parameters can only be lower
   than the generic ones" is true for the ranks of a fixed integral matrix. The types themselves are not such ranks: a
   characteristic-p indecomposable can split in characteristic 0. So the inference direction stated is not the one that
   matters. Moreover, the random parameter values are irrelevant: by the rescaling isomorphism over `F̄_p` (R21 §B.1),
   only the prime matters. "One specialisation each" should therefore read "one prime each", and a second seed at the
   same prime tests only the code. A rigorous and cheap way to pass from `p` to characteristic 0 exists (§B.4). I ran it
   for sl_4 ω_2, D_4 ω_1 and **both cups (D_5 ω_1, sl_6 ω_2): it passes at every vertex state**. So for the cups the
   characteristic-0 statement now holds as a computation, in the one-offset sense. For the stacks it is not tested.
3. **(Reporting; §11.5 D_5 ω_1, "Logs `r6_missing_D5_w1_s23.log`, `r6_final_D5_w1_s23.log`".)** The first cited log ends
   with `LAMBDA-RANK CERTIFICATE … with the new types: … at 2476 of 2560 vertices; deficits at 20 (total 27);
   inconsistent 64`. That is a *failed* certificate: at 64 vertices the found sum exceeds `dim V̄`. Only the later runs
   (`r6_final_D5_w1_s23.log`, `r6_missing_D5_w1_s23_v5.log`) give 2560/2560. The cause is visible in the Λ-rank
   histograms: in the first run the new types got Λ-ranks {1: 7, 2: 8, 4: 7}, while the stored block idempotents (and the
   later runs) give {1: 11, 2: 8, 4: 3}. Four rank-1 block types were evaluated as rank 4, presumably by the probe-state
   path of `lam_certificate`. The text should say that the first in-run Λ-rank check was wrong, why, and which run is
   valid.
4. **(Factual; §11.5 D_5 ω_1.)** "22 new types, all of Λ-rank 1 or 2" is wrong. The stored block ranks are 11 × 1,
   8 × 2, **3 × 4** (`21_data/r6_missing_D5_w1_s23.json`, `new_rows[*].block.k`), consistent with the final histogram
   `{1: 48, 2: 142, 4: 163, 8: 96}` against `{1: 37, 2: 134, 4: 160, 8: 96}` before. In the same sentence, "seen only in
   `V̄`-degrees ≥ 1 (no constant vector — hence no probe of the form `T(t)` — sees them)" is an overstatement. It shows
   that the constant vector **at the decomposed state** misses them; another state could have `T(t)` equal to them. (With
   my representation `V′` the character `χ′_t` and the author's `χ_t` pick different summands at the same state, §E.3.)
5. **(Status discipline; §0, §§9.3, 9.5, 9.7, 10.2, 10.3.)** The superseded round-4/5 totals (427, 557, 279, 296 types;
   2762, 4261, 430, 453 summands) are corrected in §11.5, the Status (round 6, "Corrected") and the resume notes. They
   are *not* marked where they occur. §9.5 even says "converging as on D_4" and "on D_4 ω_1 the same procedure was
   complete", with no forward pointer. §0 (Summary, Verdict) was not updated for rounds 4–6 at all. The Status of round 2
   still lists the D_5 ω_1, sl_6 ω_2 minimal models as "Open". Also, "palindromic at every stage" (§9.5) is no evidence of
   completeness: the incomplete round-4 counts of both cups were palindromic too.
6. **(Minor.)** §11.2 "the matrices of a basis of `E_0(s)` on `V̄_s`": the code uses a *spanning set of the image*, with
   the dot monomials restricted to Artin monomials (`basis_bar`). This is legitimate by Lemma 11.0 (`y^α ≡ Σ c_β y^β`
   mod `Λ_+`), but the text should say so. §11.4 "a window of `N_0 + 1` values": the count is `N_0 + 1 + (d_max −
   d_min)`. §11.4 proof: "tr(ezе)" contains a Cyrillic "е". The Status line "mod a 31-bit prime" no longer holds: rounds
   4–6 use `p = 268435399 < 2^28` and `134217689 < 2^27`.

## B. Q1 — the lemmas, line by line

### B.1 Lemma 9.1 — correct as stated

* `z ∈ E_0(t)` maps `1_t` to `κ·1_t`: the operators are homogeneous of degree 0 and `(V_t)_{δ(t)} = κ·1_t`. The grading
  of `V` is in 01 and is checked by `degree_check` (0 violations in every round-6 log).
* `χ_t` is multiplicative, because `V` is a right module. A character kills `rad E_0(t)`, so it factors through
  `E_0/rad = ∏_{(T,k)} M_{m_{T,k}}(K_T)`, and a unital map to `κ` exists only from a factor `M_1(κ)`. This uses graded
  Krull–Schmidt for the finite-dimensional `E_0(t)` and the fact that `P_T ≇ P_T⟨k⟩` for `k ≠ 0`, because `gA` is
  bounded below (`e_sAe_t` is bounded below by the minimal braid degree). Unstated, but true.
* `χ_t(z) = χ_t(g_tzg_t)`: write `e_t = Σ g_i` with `g_1 = g_t`. Then `χ_t(g_i) = δ_{i1}`, so
  `χ_t(g_izg_j) = 0` unless `i = j = 1`.
* (a) The missing proof, five lines. Decompose `e_v = Σ_i g_i`. Then `xy = Σ_i (xg_i)(g_iy)`, so the pairing is
  block-diagonal over `i`. The block of `g_i` factors through `(g_tAg_i)_m × (g_iAg_t)_{−m} → (g_tAg_t)_0 → κ`. This
  composite lies in the radical of the local ring `g_tAg_t` unless `g_iA ≅ g_tA⟨−m⟩`. In that case
  `(g_tAg_i)_m = u·(g_iAg_i)_0` for an isomorphism `u`, and the pairing is `(a, b) ↦ res(a)res(b)`, of rank 1. Hence the
  rank is the multiplicity.
* (b) is correct. The point the text states — rows in the left kernel vanish — holds because `d_{vw}y ∈
  (e_vAe_t)_{−m}` (degree bookkeeping `a = Δ(v) + m = Δ(w) + m′`). The same argument applies to the columns. So the
  matrix factors through the multiplicity spaces, on which the pairings are perfect.
* (c) is standard: the top functor is additive and kills contractible pairs, and on a minimal complex its differential
  is 0.
* Implementation details checked: the step of 2 in `m` (`(m − lo) % 2`) is legitimate. For fixed states the `q`-degrees
  of all bijections have one parity: the number of `c`–`c′` crossings is `≡ Σ_p L_u(p) + Σ_q L_v(q) (mod 2)`, where
  `L` counts the `c′`-strands to the left; this does not depend on the bijection. Restricting to pivot rows and columns
  is legitimate (shown above). My implementation iterates over every `m` without the parity step and agrees.

### B.2 Lemma 11.0 — correct as stated

The Leibniz rule gives `∂_i(hf) = h∂_if` for `h` symmetric in `y_i, y_{i+1}`. For crossings of different colours,
`s_i(h_s) = h_{s_is}`. Artin's basis theorem holds over `ℤ`, hence over every field. I re-derived it with a Gröbner
basis: `{h_k(y_{p_k}, …, y_{p_r})}`, leading terms `y_{p_k}^k`, the same normal forms. Self-test: 0 failures for
`r ≤ 4`.

### B.3 Lemma 11.1 — correct as stated; the four points raised

* **(a) Faithfulness + Nakayama, with `E_0(s)` not semisimple and negative degrees in `e_sAe_s`.** The argument uses
  only the following:
  1. `0 ≠ g ∈ E_0(s)` is an idempotent of degree 0.
  2. `ρ(g)` is `Λ`-linear (Lemma 11.0) and homogeneous of degree 0, so `V_s = V_sg ⊕ V_s(1−g)` as graded `Λ`-modules
     and `Λ_+V_s ∩ V_sg = Λ_+(V_sg)`.
  3. `V_sg ≠ 0`, by faithfulness.
  4. `V_sg` is bounded below and `Λ` is connected graded (`Λ_+` in degrees `≥ 2`), so graded Nakayama gives
     `V_sg ≠ Λ_+V_sg`.

  Neither semisimplicity nor the negative-degree part of `e_sAe_s` enters: only degree-0 idempotents are used, and the
  module `V_s` is bounded below. (i) and (ii) are then standard for a finite-dimensional algebra (`Hom(gE_0, −)` is
  exact; the radical is the intersection of the annihilators of the simples). **Valid.**
  *Faithfulness over `κ`*: the proof of 01 Thm. A.5(ii) uses only that the leading coefficients (`r_c/(y_i − y_{i+1})`,
  `Q ≠ 0`, `u_ky`) are non-zero, and Artin's lemma on characters of the monoid `κ[y] ∖ 0`. Both hold over `GF(p)` with
  non-zero parameter values, since `V_s` consists of formal polynomials. With two red strands (Remark A.5′, caveat: not
  checked against klrw), what is needed is that klrw's multiplication is composition in `V`. `21_probe --check` samples
  this in every run, and my `d² = 0` check in my own `V′` (§E.3) is a further consistency test. Faithfulness for klrw's
  basis then follows from the triangularity of the operators of its basis braids, an argument about operators only.
* **(b) What the trace form needs, and whether the scripts check it.**
  1. Every simple occurs in `V̄_s`: (i).
  2. `[V̄_s : S] ≢ 0 mod p`: automatic, since `[V̄_s : S] ≤ ∏ n_c! ≤ 24 < p` (3456 for sl_8 ω_4, still `< p`). The
     scripts do not test it and need not.
  3. Residue fields separable: automatic over finite fields.
  4. The kernel of `E_0 → End(V̄_s)` lies in `rad E_0`: (ii). Hence `rad Ē = image of rad E_0` and
     `Ē/rad Ē = E_0/rad E_0`.

  All four are in the proof. The scripts compute the Gram matrix on a spanning set of `Ē` (Artin dots; legitimate, see
  §A.6) at one state per commutation class (legitimate: non-interacting crossings are degree-0 isomorphisms
  `P_s ≅ P_{s′}`). **Independent confirmation:** `R21c_cert.py --regcheck` computes `dim E_0(s)/rad` a second time
  without `V̄` and without Lemma 11.1. `E_0(s)` is realised faithfully on the polynomials of degree `≤ D` (`D` raised until
  the image has dimension = number of basis elements), structure constants come from linear algebra, and the rank of the
  regular trace form is taken (`= dim E/rad` since `p > dim E`). Result: equal to the `V̄′` trace rank at **56/56**
  (sl_4 ω_2) and **288/288** (D_4 ω_1) states (`R21c_logs/sl4_near.log`, `D4w1_vertex_blocks.log`).
* **(c) `Σ m² = dim E_0/rad` and absolute simplicity.** Not presumed. Lemma 11.1(iii) carries the residue degrees `f_T`.
  Corollary 11.2 needs `f_T = 1` only for the *found* types, and that is guaranteed by construction: `χ_t` is
  `κ`-valued, and Lemma 11.4 requires rank 1 on the corner. A missing type with `f_T > 1` still contributes
  `m²f_T ≥ 1` to the deficit. Equality therefore also proves that **every** summand is absolutely indecomposable, which
  is what makes `GF(p)` versus `F̄_p` irrelevant (B.4).
* **(d) Which inferences are valid.** See B.4.

### B.4 `GF(p)`, random parameters, characteristic 0

1. *Within one run:* every statement is exact over `κ = GF(p)` at those parameter values, given correct code.
2. *Other non-zero parameter values, same `p`:* the rescaling isomorphism (R21 §B.1; 20 Lemma 1.1) identifies algebra
   and brane over `F̄_p` with those at parameters 1. Certified coverage gives `f_T = 1` for all types, so
   `GF(p) → F̄_p` changes nothing. **The seed is mathematically irrelevant; only `p` matters.**
3. *`p` versus characteristic 0.* Let `R = ℤ_p` (completion), parameters 1. `E_0(s)_R` is `R`-free (basis theorem), and
   so is `V̄_R` (Artin basis). Primitive idempotents and isomorphisms lift from `k = F_p` to `R`. Each characteristic-p
   type `T` lifts to a projective whose generic fibre is `⊕_{T′} P_{T′}^{c_{TT′}}`. Then
   `dim E_0(s)_{K̄}/rad = Σ_{T′}(Σ_T m_T c_{TT′})² ≥ Σ_T m_T²`, with equality **iff the decomposition matrix is a
   permutation matrix**. Both sides are ranks of the same integral Gram matrix, `rank_ℚ ≥ rank_{F_p}`. Hence:
   * "types", "multiplicities", "complete": transfer from `p` to characteristic 0 **iff** `rank_ℚ G(s) = rank_{F_p}
     G(s)` at every vertex state. Without this, no direction is valid; characteristic 0 can split further.
   * "one offset per type": if the decomposition matrix is a permutation matrix, the top complex of each block `(T, a)`
     is the reduction of a complex of free `R`-modules. This needs the residue map `g_TE_0g_T → K` to land in `R`, which
     holds since `R` is integrally closed. So `mult_{char 0}(h,a) ≤ mult_p(h,a)` at every `(h, a)`, with equal Euler
     characteristic per block. If the characteristic-p result has one offset per type, the characteristic-0 minimal
     model is **identical** to it. "Linear" (in the one-offset sense) thus transfers from `p` to 0; the converse
     direction is not needed.
   * `R21c_char0.py` computes `G(s)` exactly. At parameters 1 all operators and the Gröbner reduction are integral, so
     big integers suffice, with exact rank over ℚ by Fraction elimination. It compares this with the rank mod the
     author's prime and with the author's stored `Σ m²` per vertex. Results:
     * sl_4 ω_2: **56/56** states equal; author `Σ m²` = rank at 96/96 vertices.
     * D_4 ω_1: **288/288**, 512/512.
     * **D_5 ω_1 cup: 1408/1408 states, 2560/2560 vertices.**
     * **sl_6 ω_2 cup: 2272/2272 states, 3840/3840 vertices.**

     Logs `R21c_logs/char0_{A3_w2,D4_w1,D5_w1,A5_w2}.log`; 0–9 s each. The second comparison also tests the rescaling
     claim: the author's rank at random parameters equals mine at parameters 1, at the same prime.
   * **Consequence.** For the two cups, the decomposition into types (449 resp. 561, with their multiplicities) is the
     characteristic-0 decomposition. By the semicontinuity argument above, the one-offset minimal models of 21 §11.5
     (2854 resp. 4273 summands, terms by `h`) are those of characteristic 0 at generic non-zero parameters. This rests on
     three standard inputs:
     1. the rescaling isomorphism (20 Lemma 1.1, here over `ℚ̄` and `F̄_p`);
     2. lifting of idempotents and isomorphisms over `ℤ_p` (`E_0(s)_ℤ` free by the basis theorem; the brane's
        coefficients are integers in `{±1, ±2, ±3, 4}` times parameter monomials, so `p`-integral);
     3. correctness of the two implementations.

     Injectivity of the lift on types also follows. Two characteristic-p types with the same characteristic-0 lift
     would have equal footprints, which the certificate excludes.

     This is a computation, not a proof of a general statement. But it upgrades "one prime" to "characteristic 0" for the
     cups. For the stacks (`dim V̄ = 24`, `dim E_0` up to 4774) the exact Gram ranks are more expensive; not done.

## C. Q2 — is "linear" what is tested?

* **How it is decided.** `res[(h, a)] = (n0, mult)` per block. `offs = Counter(a − h over survivors with
  multiplicity)`, and `linear ⟺ len(offs) ≤ 1` (`21_probe.analyse`; the same rule in `missing_types`). Here
  `a = Δ_q(v) + m`, with `m` the degree relative to the probe state's normalisation of `T` (shift 0 in `P_t`, or the
  class shift for block probes). The criterion is exactly "all surviving summands of `T` in degree `h` sit at internal
  degree `h + c_T`", with `c_T` free. I recomputed it from the stored survivors: 0 non-linear in all four cases.
* **Can a free offset hide a non-linearity?** Yes, in two ways:
  1. For a type whose survivors all lie in one `h`, the test is empty. This covers 230/354 types in each stack, and
     10/449, 15/561 in the cups.
  2. The test never compares offsets *between* types. The offset is pinned by no normalisation independent of the
     complex. The probe normalisation exists, but the test ignores it, and the fitted `c_T` range over up to 9 values.
* **What Lemma 4.4 (= R21 Lemma R1) needs in addition.** `B = ⊕_{m≥0} B_m` with `B_0 = ∏κe_T`, for the basic algebra
  regraded by `P′_T = P_T⟨c_T⟩`. That is positivity:
  * `Hom(P′_T, P′_{T′})_m = 0` for `m < 0`;
  * `Hom(P′_T, P′_{T′})_0 = κδ_{TT′}`.

  With positivity, a one-offset minimal model is linear, hence the Koszul complex `B ⊗ K_•e_c` (Lemma 4.4(b)). Without
  it, Lemma 4.4 does not apply. So **one offset per type + positivity** is equivalent to linear in the §1 sense, and
  only the first half is tested for the four new cases.
* **Example: the test passes on a non-linear minimal resolution.** Take the path algebra (no relations) of the quiver
  `1 → 2 → 3` with arrows `α: 1→2` (degree 1) and `θ: 2→3` (degree 1), plus `δ: 1→3` of degree **3**. This algebra is
  non-negatively graded with `B_0` semisimple. Right modules `P_i = e_iB`.
  * The minimal resolution of `L_1` is `0 → P_2⟨1⟩ ⊕ P_3⟨3⟩ → P_1 → L_1`: `αB ≅ P_2⟨1⟩` and `δB ≅ P_3⟨3⟩` are free and
    meet in 0.
  * Every type occurs once, so the one-offset test passes, with `c_1 = 0`, `c_2 = 0`, `c_3 = 2`.
  * But the component `δ` has degree 3: the resolution is not linear.
  * No regrading by shifts repairs this. It would need `s_2 − s_1 = 0` (for `α`), `s_3 − s_1 = −2` (for `δ`) and
    `s_3 − s_2 ≥ 0` (for `θ` to stay of positive degree), which is inconsistent.
  * In the grading fitted by the test, `θ ∈ Hom(P′_3, P′_2)` has degree −1 and `αθ ∈ Hom(P′_3, P′_1)` has degree 0, so
    positivity fails.

  So the one-offset test can certify "linear" for a non-linear resolution, and positivity is what detects it.
* **Two further restrictions.**
  1. Lemma 4.4 is about a minimal resolution of a **simple** `L_c`. For the cups that is the cup module. For the
     triple-colour *stacks* (single envelopes) the complex resolves an envelope (a standard-type module, 23), not a
     simple module. There the right statement is "the envelope has a linear minimal resolution (a Koszul module)", not
     "the Koszul complex of the simple module".
  2. 21 §11.5 does not claim the latter for the stacks, but the brief of this review did.

## D. Q3 — independent recomputation (sl_4 ω_2, D_4 ω_1)

**Code.** `checks/R21c_cert.py`: plain python3 + numpy. No Sage, no klrw, no `alg.py`, no project code. The only input
is the 22-brane JSON (states, `h`, entries `[word, monomial, coefficient]`). Differences from the author's pipeline:

* **Own polynomial representation `V′` with the opposite total order of the colours** (red smallest, black colours
  decreasing). This is a different module from the author's `V`; 01 Prop. A.3 holds for every order. It is validated
  by:
  * the relations of README_FOR_PROVERS on all 2- and 3-strand states (`ψ²`, dot–crossing, braid relations with
    constants; 564 / 1248 / 2340 tests, 0 failures);
  * `d² = 0` of the brane at every source (96 / 512 / 2560 sources, 0 failures; negative control: one coefficient
    doubled gives 7 failures);
  * homogeneity of every entry and `Δ_q − h = 0` from my own crossing-degree table.
* **Own bases.**
  * Bijections enumerated directly, reduced words by bubble sort.
  * **All** dot monomials, no Artin shortcut.
  * **Every distinct state** probed; no commutation classes.
  * **Every `m`** in the window; no parity step.
* **Own coinvariant reduction** by Gröbner rewriting.
* **`dim E_0/rad` a second time from the regular representation** (`--regcheck`).
* **Two independent missing-type searches.**
  * `--blocks`: primitive idempotents of `E_0(s)` itself in the regular representation, with residue functional
    `tr_reg(gzg)/tr_reg(g)`. No `V̄` here.
  * `--vblocks`: Lemma 11.4 in my `V̄′`.
* Primes `10^9 + 7` and `2147483629` (both differ from the author's), seeds 4242 / 99.

**Results** (logs `checks/R21c_logs/`):

| run | types | brane → minimal | by h | trace certificate | regular rep = `V̄′` rank |
|---|---|---|---|---|---|
| sl_4 ω_2, vertex + distance-one states (152 probes) | **34** | **132 → 100** | `1,6,10,24,18,24,10,6,1` | **96/96** | 56/56 |
| sl_4 ω_2, vertex probes only (negative control) | 32 | 128 → 96 | — | **deficits at exactly 4 vertices, total 4** (the author's 4) | — |
| … + `--blocks` (regular representation) | 34 | 132 → 100 | as above | 96/96 | — |
| D_4 ω_1, vertex probes only (negative control) | 107 | 900 → 492 | — | **deficits at 72 vertices, total 118** (= author) | 288/288 |
| … + `--blocks` (17 new types) | **124** | **1018 → 554** | `1,9,26,35,83,76,94,76,83,35,26,9,1` | **512/512** | — |
| sl_4 ω_2 / D_4 ω_1, vertex + `--vblocks`, `p = 2147483629`, seed 99, `--compare` with the author's rows | 34 / 124 | as above | as above | 96/96, 512/512 | — |

* With `--compare`, **every one** of the 34 resp. 124 types has identical normalised spans `(v, m − m_0, rank)` and
  identical normalised survivors in my run and in the author's stored rows (34/34, 124/124; nothing only on one side).
* All types have one offset (sl_4: offsets {0: 34}; D_4: {−1: 1, 0: 112, 1: 11}; offsets are normalisation-dependent,
  R21 C7).
* In D_4 the deficit of the negative control, 118 = Σ m² over the 17 missing types, equals their 118 brane summands:
  all missing multiplicities are 0 or 1, as the author's remark implicitly assumes.

## E. Q4 — the large cases

### E.1 Logs and stored data (internal consistency)

The final runs give **both certificates at every vertex**:
* trace: 2560/2560, 3840/3840, 512/512, 512/512;
* Λ-rank: the same counts, "inconsistent 0", "undecided 0".

Every decomposition of `Ē(s)` reports "complete True" (51, 11, 46, 40 decompositions); none reports `False`. All
validations of `V̄` against `V` probes report `True`; all self-checks report 0 failures. Exception: §A.3, the first D_5
ω_1 Λ-rank line.

From the stored rows (`checks/R21c_logcheck.py`, log `R21c_logs/logcheck.log`), all four cases:
* all probe rows of one footprint have the same normalised survivors and spans;
* per-vertex spans sum to the stated brane totals;
* the minimal model by `h` is as stated and palindromic;
* 0 non-linear types when recomputed from the survivors.

Covers (from the stored survivors):
* D_5 ω_1: `[(0,1),(2,1),(4,1),(6,1),(8,2),(10,1),(12,1),(14,1),(16,1)]` = `H^*(Q⁸)` ✓.
* sl_6 ω_2: `[1,1,2,2,3,2,2,1,1]` in even degrees = `H^*(Gr(2,6))` ✓.
* Stacks: the top type once, in degree 0.

### E.2 Comparison with 23

23 obtains **124 / 449** components of the Gelfand–Tsetlin zero fibre in `T^*Q^6, T^*Q^8` and **34 / 143 / 561** in
`T^*Gr(2,n)` purely geometrically (`23_gtD.py`, `23_gt.py` / `23_rank2.py`; no KLRW input). These equal the certified
type counts 449 and 561 of 21 §11.5.

23's model (Ext = `t^{codim}·IP(K)`), matched against the round-4/5 probe types, also predicts:
* the totals **2854** and **4273**;
* the D_5 terms by `h`;
* the missing types by name: **22** for D_5 (13 P³, 6 P², 1 curve, 2 cones) and **4** for sl_6, the latter then found by
  23's targeted probes.

Round 6 reproduced these numbers exactly. This independently confirms the *counts and totals*, but not linearity, which
the model assumes. For the stacks, 23 §14.1 converts 21's stack data into predictions, so there is no independent check
there yet.

### E.3 Rerun at another prime and seed

**Full independent rerun of the D_5 ω_1 cup** with my own code. Setup: my representation `V′`, prime `p = 2147483629`
(the author used `134217689` and `268435399`), seed 99, every distinct vertex state as a probe (1408), then my `V̄′`
block search (Lemma 11.4) at the deficit states. Log `R21c_logs/D5w1_full_p2147483629_s99.log`; 915 s, 0.17 GB.
* Representation checks: relations 2340 tests, 0 failures; `d² = 0` at all 2560 sources; `Δ_q − h = 0` at all
  vertices.
* Vertex probes alone: 347 types, with deficits at 676 vertices (total 1477).
* The block search decomposed 77 states and reached **449 types, 7390 → 2854 summands**, by `h`
  `1,12,52,105,145,279,316,352,330,352,316,279,145,105,52,12,1`, one offset each, trace certificate **2560/2560**.
* `--compare` against the author's stored rows: **449/449 types with identical normalised spans
  `(v, m − m_0, rank)` and identical normalised survivors; none only on one side.**

So the D_5 ω_1 result, **including the 22 types that round 6 found at one prime only**, holds at a second prime, in a
different polynomial representation, with independently written code. My fitted offsets (`{−2: 3, −1: 7, 0: 380, 1: 50,
2: 9}`) differ from the author's (`−1…3`). This is because the probe normalisation depends on which state first reached
a type; it confirms that the offsets are not invariants and that only the one-offset property is.

**D_5 ω_5 stack (computed by the author at one prime only).**

*Setup.* `checks/R21c_dumpenv.py` (Sage, calls `13_lib.Rec` read-only, vertex order as in `21_probe.main_env`) wrote
the envelope to `R21c_logs/env_D5_w5_532143253.json.gz`: 512 vertices, 3240 entries, 0 non-divisible, as in the
author's log. On it, my `V′` passes `d² = 0` (512/512 sources), the relations and the grading check.

*Attempts.*
* A full rerun with my code (log `R21c_logs/D5w5_full_p2147483629_s99_stopped_slow.log`) was stopped by me. My
  single-process probes, with all dot monomials, did not reach 500 of 512 vertex probes in 55 min.
* A first targeted run (`…_stackcheck_linearsplit_failed.log`) exposed a weakness of *my* block splitting. It used only
  linear factors of the characteristic polynomial, so it failed on the `M_3`/`M_4` blocks of triple-colour states. The
  author's code factors completely; I added a distinct-degree factorisation. After the fix, the worst state
  `5 2 4 2 W5 5 3 1 3 3` decomposes at my prime into classes of sizes `3,3,3,3,4,4,1,1,1,1` (`rank τ = 72`), exactly
  the author's §11.5 statement. My D_5 ω_1 run above only had blocks of size ≤ 2 and is unaffected; D_4 was rerun after
  the fix, 124/124 unchanged.

*Targeted check* (`checks/R21c_stackcheck.py`, log `R21c_logs/D5w5_stackcheck_p2147483629.log`, `p = 2147483629`):
* (1) The `V̄′` trace rank equals the author's `Σ m²` **at 512/512 vertices** (5940 = 5940). The vertex level is thus
  confirmed at a second prime, in a second representation.
* (2) At the 8 states where the author found most new types (30 of his 75), I decomposed `Ē′(s)` and probed every
  summand class with Lemma 11.4 in `V̄′`. Log `R21c_logs/D5w5_stackcheck_top8_p2147483629.log`; 238 s, 1.3 GB.
  * **All 30 of the author's new types there are reproduced**, plus 2 more of his new types found at other states.
  * In all, **61 distinct types** are reached; every one is a stored type with **identical normalised survivors**; no
    class probe gives a type absent from the author's list.
  * At each of these states the decomposition is complete.
* (3) **All 46 states** at which the author found new types. Log `R21c_logs/D5w5_stackcheck_all46_p2147483629.log`;
  4446 s, 1.4 GB.
  * **75 of 75 of the author's new types reproduced.**
  * **172 distinct stored types** reached, all with identical normalised survivors.
  * 0 class probes outside his type list; every decomposition complete.

  With (1), the D_5 ω_5 stack result is thus confirmed at a second prime, in a second representation. This covers:
  * the certified vertex level: `Σ m² = rank τ` at every vertex;
  * every type that round 6 added;
  * one offset for every type reached.

  Not re-derived independently are the 354 − 172 = 182 types that only the author's round-4/5 probes reached. They are
  covered by (1) (their multiplicities enter the 512/512 equality, though only as part of the author's stored sums) and by
  the author's own two-certificate check.

Observation from the test runs: at the probe state `1 2 3 3 1 W1 2 4 5 W1` my `χ′_t` picks a type different from the
author's `χ_t`. It is one of his 449 stored types, with identical survivors, reached by him from the state
`2 1 W1 3 3 1 W1 2 5 4`. So probe-by-probe agreement between `V` and `V′` is not to be expected; type-level agreement
is.

### E.4 The triple-colour coincidence (sl_6 ω_3 `321432543` vs D_5 ω_5 `532143253`)

* **Not mislabelling or reused data.**
  * The log headers show different words, Cartan types and red colours, and different primes and seeds.
  * The probe states of the two data files are disjoint (0 common states), with the right colour content (`W5`,
    content `5²3³2²14` vs `W3`, `3³2²4²15`).
  * The brane-summand counts by `h` **differ**: `1,50,261,664,1052,1052,664,261,50,1` vs
    `1,57,258,668,1044,1044,668,258,57,1`.
  * Per-vertex counts agree at the same cube vertex for only 32 of 512 vertices. The 32 shared footprint hashes are
    tiny footprints (28 supported at one `(v, m)`, 4 at two) at the same cube index.
* **What coincides.** These are all multisets that forget `h`:
  * the per-vertex rank multisets;
  * hence `Σ m² = 5940` and 4056 brane summands;
  * the brane summands per type;
  * the minimal summands per type: {1: 230, 2: 102, 3: 2, 4: 20}, hence 354 types and 520 summands.

  The Ext shapes up to `t^z` differ (5 vs 4), and so do the terms by `h`.
* **Not explained by a combinatorial isomorphism of the words.** The heaps (commutation posets) of the two words are
  not isomorphic (27 vs 31 relations). The red strand meets a colour of multiplicity 2 (D_5) resp. 3 (sl_6), so there
  is no colour relabelling either.
* In 23's dictionary (minimal summands of a type = local IH at the fixed point), the coincidence says the two
  9-dimensional Lagrangians have the same number of components through the point (354), smooth ones (230) and total
  local IH (520), with different singularity types (`1+s²` only for D_5; 23 §14.1).
* **Unexplained but genuine.** It is a property of the multisets of vertex decompositions, not of the complexes.

## F. Q5 — status discipline in §§9–11 and the Status

* "Computed mod p" is never called "proved". The Status of round 6 says "Not proved: anything for generic parameters or
  characteristic 0". Good.
* The exceptions are §A.1–A.5:
  * the headline "linear" without the positivity caveat;
  * the misleading "can only be lower";
  * the failing log cited as passing;
  * "Λ-rank 1 or 2";
  * superseded numbers not marked where they occur, and §0 not updated.
* §11.6's "**[computed, exact: klrw arithmetic and degrees, no specialisation]**" for `Δ_q = h` on the truncated sl_8 ω_4
  cube is a vertex-level statement and correctly labelled. Its minimal model is correctly "undecided". So is `1221122`
  (§11.7: the certificate shows that most types were not tested).

## G. What I verified independently, and how

| item | how | result |
|---|---|---|
| Lemmas 9.1, 11.0–11.4, Cor. 11.2 | read line by line; 9.1(a) proof supplied (§B.1); parity step proved | correct |
| `dim E_0/rad` = trace rank of `V̄` | regular representation, no `V̄` (`R21c_cert.py --regcheck`) | 56/56, 288/288 states |
| own `V′` is a representation | relations (2/3 strands), `d² = 0` of the branes, negative control | 0 failures; control detected |
| sl_4 ω_2 numbers and negative control | own probes + trace certificate + both block searches | 34, 132 → 100, 96/96; deficits 4 vertices / total 4 |
| D_4 ω_1 numbers and negative control | same | 107 → 124 types, 1018 → 554, 512/512; deficits 72 / 118 |
| type-by-type agreement, second prime | `--compare`, `p = 2147483629`, seed 99 | 34/34, 124/124 |
| char 0 vs char p | exact ℚ-rank of the trace Gram at parameters 1 (`R21c_char0.py`) | sl_4 56/56, D_4 288/288, **D_5 ω_1 cup 1408/1408, sl_6 ω_2 cup 2272/2272** states; author's Σm² = rank at every vertex |
| large-case logs and data | `R21c_logcheck.py`; log grep | consistent (except §A.3) |
| D_5 ω_1 cup, full rerun | own code, own `V′`, third prime `2147483629` | **449/449 types identical**, 7390 → 2854, 2560/2560 |
| D_5 ω_5 stack, vertex level | own `V̄′` trace ranks at `2147483629` (`R21c_stackcheck.py`) | = author's Σm² at **512/512** vertices |
| D_5 ω_5 stack, new types | own block search at the author's 46 decomposed states | **75/75 new types**; 172 stored types matched, identical survivors, 0 unknown |
| triple-colour coincidence | `R21c_logcheck.py`, heap comparison | genuine, unexplained; not mislabelled |

## H. Repairs for a fixer

1. **Linear → one offset per type, plus positivity.**
   * In §9.1 ("Linearity test") and in the §11.5 conclusion, write "every type has a single offset `a − h`
     (necessary for linearity; linearity in the sense of §1 / Lemma 4.4 needs, in addition, positivity of the basic
     algebra regraded by these offsets — not checked)".
   * State the counts of single-term types (230/354 in each stack, 10/449, 15/561 in the cups) and the offset ranges.
   * For the stacks, replace "Koszul complex of the simple module" by "linear minimal resolution of the envelope" where
     applicable.
   * *Test to run:* for each pair of types `T, T′` of the minimal model, `dim Hom(P_T, P_{T′})_m` for
     `m ≤ c_{T′} − c_T`, and `End(P_T)_{≤0}`. Lower bounds suffice to refute; faithful truncations of `V`, as in my
     `faithful_rep`, give exact values where the corner algebras are small.
2. **Characteristic 0.**
   * Replace "Mod-p ranks at random parameters can only be lower than the generic ones" by the statement of §B.4:
     parameters irrelevant, prime relevant; transfer iff the trace-form ranks over ℚ (parameters 1) equal those mod p
     at every vertex state.
   * The test passes for both cups (§B.4), so the cups may be stated "in characteristic 0 at generic parameters
     (computed; one-offset sense)", citing the argument of §B.4.
   * For the stacks, run the same test: `dim V̄ = 24`, but `dim Ē ≤ 132`, so the exact Gram matrices are at most
     132 × 132. Select a ℚ-basis of `Ē` incrementally, as `R21c_char0.py` does, with the Artin-dot spanning set to keep
     the number of candidates small.
3. **§11.5 D_5 ω_1:**
   * say that the in-run Λ-rank check of `r6_missing_D5_w1_s23.log` was wrong (Λ-ranks of 4 block types), and cite the
     valid runs `r6_final_D5_w1_s23.log` and `_v5.log`;
   * correct "Λ-rank 1 or 2" to "1, 2 or 4 (11, 8, 3)";
   * replace "hence no probe of the form `T(t)`" by "the constant vector at the decomposed state does not see them".
4. **Mark the superseded totals in place** (§§9.3, 9.5, 9.7, 10.2, 10.3) with a pointer to §11.5.
   * Update §0 (Summary and Verdict) and the round-2 "Open" item of the Status.
   * Drop "palindromic at every stage" as evidence.
   * Replace "one specialisation each" by "one prime each". In the author's runs, sl_6 ω_3's 296 old types were seen at
     two primes, and the D_5 ω_5 stack and all new types at one. This report adds a further prime for:
     * the whole D_5 ω_1 cup, including its 22 new types;
     * the D_5 ω_5 stack's vertex level;
     * the D_5 ω_5 stack's new types (§E.3).
5. **Minor:**
   * §11.2: "spanning set of the image (Artin dots, Lemma 11.0)";
   * §11.4: window size `N_0 + 1 + d_max − d_min`; Cyrillic "е";
   * Status: "28-/27-bit primes";
   * add the five-line proof of the pairing lemma (§B.1) to Lemma 9.1.
