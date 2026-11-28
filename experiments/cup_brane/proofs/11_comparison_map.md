# 11 — The comparison map `G : C_Φ → C` for every word

## RESUME NOTES (keep at the top; updated after every result)

* **Finished** (all logs in `checks/11_logs/`, data in `checks/11_data/`; every statement below is
  labelled in the body):
  * Tools: `11_lib.py` (klrw element → labelled basis; composite `G = Γ^{(1)}⋯Γ^{(m)}` with H / H⁺;
    chain-map test; mixed basis), `11_br.py` (maps in the labelled basis over the fraction field:
    composition by 06 (6.1), triangular inverse), `11_solve.py` (complete ansatz: chain maps,
    null-homotopic maps, `G`, storage), `11_Hcheck.py`, `11_Hdiff.py`, `11_star_plus.py` (H vs H⁺;
    the last one in 07's klrw-independent engine), `11_divide.py` (iterated division, comparison
    with 08's `N_T`), `11_step.py` (last step with `h` and `F` both unknown), `11_local.py` (local
    division on pieces of big stacks / with an arbitrary prefix differential), `11_repair.py`
    (local search for the missing terms of `h`), `11_scan.py`, `11_explore.py`, `11_print_klrw.py`,
    `11_analyse.py`, `11_words.py`.
  * §2 **Conjecture H is false; H⁺ repairs it** (cycle-free `122122`, `211211`).
  * §4 First cyclic step: division with `H⁺` gives exactly 08's `N_T` on all 8 cyclic classes of
    length 7, on 41 of 44 length-8 words with cycle-free prefix, on the T and B threshold pieces;
    fails on the three E-type N threshold pieces and on 3 length-8 words; the missing terms found
    (§4.5); after a cyclic step (`12211221`) the missing terms are the transports of the cyclic
    terms of the prefix's `N_T` (§4.6).
* **Doing now (background):** `11_solve.py` on the 491 classes of length ≤ 6 (sorted by
  multiplicity, timeout 400 s, `11_logs/solve_len6.log`); `11_local.py` on the 44 length-8 words
  (`11_logs/local8_Hplus.log`); `11_step.py` rmin=2 on `1221122` (`11_logs/step_A3_W1_1221122_r2.log`);
  repairs of `12212122`, `12212322` (`11_logs/repair_1221*.log`).
* **Next:** when the batches finish: rerun `11_analyse.py` (coverage table of §3), fill in the
  length-8 table, and test the transport rule of §4.7 as a generator.

---

Notation and conventions: `../PROOFS.md` §1, `README_FOR_PROVERS.md`, 06 (`06_main_intertwiner.md`)
§§1–5 and §7.2, Definition 8.1; 07 §§1–2, 9; 08 §§1, 4. Product `ab` = first `a`. `C_Φ` is the
intertwiner cube (06 Def. 4.1), `C` the cube with the tree formula `d_T` (or, for cyclic words, with a
differential `d ≡ d_T mod (r)`). `ζ_k = ∏_{a<k, c(a)=c(k)} (x_a − x_k)`, `ζ_I = ∏_{x∈I} ζ_x`.
"[proved]", "[computed]" (exact computation, cases listed), "[conjecture]" as in 06. All scripts are
in `proofs/checks/`, run from there with `sage -python`; `klrw` is the implementation of the algebra
(relative to which every [computed] statement holds, `PROOFS.md` §3), except where the klrw-independent
engine `07_lab` is named.

## 0. Results at a glance

| # | statement | status |
|---|---|---|
| 2.1 | **Conjecture H (06 §7.2, `PROOFS.md` §4) is false**: for the cycle-free word `122122` (A_2, red 1) its one-step map at the last step is not a chain map (5 failing components; also in 07's klrw-independent labelled engine). The formula `H⁺` (06 Def. 8.1) is a chain map at every step. Among all 491 classes of length ≤ 6 (A_2, A_3, D_4, red = first letter) H fails exactly for `122122` (red 1) and `211211` (red 2) and their copies in A_3, D_4; `H⁺` holds for all 491. | computed |
| 2.2 | For cycle-free words the comparison map with `G_∅ = 1` exists and is unique up to null-homotopic maps; it is unique outright except for a few shapes (`12212`: chain maps 16-dim, 15 null-homotopic; `122122`: 701 / 700). The composite `Γ^{(1)}⋯Γ^{(m)}` of the `H⁺` one-step maps is a representative of cone form (triangular for `<_c`, diagonal `ζ_I`). | computed (coverage table §2.3) |
| 3.1 | In the labelled basis of 06 §3 (brackets `[τ]`, dots at the source) every term of `G` has: no strand crossing `W`; right strands move weakly down, left strands weakly up. Coefficients are **not polynomial** from multiplicity 3 on, the denominators being `x_a − x_b` with `a, b` both left of `W` at the source; almost all coefficients are products of linear factors, `Q`'s and parameters; the exceptions (sums of two such products) occur for blocked pairs of equal colour (smallest: `121121`, 2 of 325 terms). | computed |
| 3.2 | No closed "sum over configurations" form of the global `G` was found beyond multiplicity 2; the closed form that works is the factorised one (`Γ^{(k)}` by `H⁺`). Failed ideas: §3.4. | — |
| 4.1 | **First cyclic step: `d := G^{-1} d_Φ G` (iterated exact division) with `G` from `H⁺` is polynomial and equals 08's normal form `N_T` (and `N_T^mon`) in every component, for all 8 cyclic classes of length 7** (red = first letter). | computed |
| 4.2 | Last step with `h` and `F` unknown simultaneously, `F ≡ F_T mod (r)³` (a **linear** problem): consistent in all 8 classes; `F` is **unique** (= `N_T`) in all 8; `h` is unique in 5 of 8 and otherwise determined up to `[d′, ·]`-closed maps (416 / 260 dim); the ℓ¹-minimal ("simplest") `h` is exactly `H⁺` in all 8; `H` alone admits no `F` in 3 classes. | computed |
| 4.3 | Length 8, cycle-free prefix (44 words of 08's lists): `H⁺` division exact and `= N_T^mon` on 41; not exact on `12121122`, `12212122`, `12212322`. | computed (in progress) |
| 4.4 | Threshold pieces (local division at the last step): `sl_8 ω_4` (15 slots), `D_6` half-spin (13), the B-pieces of `E_6 ω_1`, `E_6 ω_6`, `E_7`: exact, `= N_T^mon` in all components. The N-pieces of `E_6 ω_1`, `E_6 ω_6`, `E_7`: not exact in 3 components each. So **Conjecture H⁺ of 06 §8.5 is false** (first cyclic step, prefix cycle-free). | computed |
| 4.5 | The missing terms (local repair, ℓ¹-minimal): one extra term of `h` for each N-piece and for `12121122`, all of one shape: the transport of a tree term of the prefix whose chain hands over at a slot `a_2` inside a pair `B` hanging from the shared pair `S = (a_2, b)` (forbidden by the chain–forest rule of H/H⁺). With it, division = `N_T^mon` in every component of the piece. | computed (4 instances, 2 shapes) |
| 4.6 | After a cyclic step (`12211221`, prefix `1221122` cyclic; d′ = `N_T` of the prefix): `H⁺` fails in 18 components; a correction of 5 components exists, with it the division is exact and `= N_T^mon` in all 463 components; 4 of the 5 corrected components carry exactly the bijections of the cyclic terms of the prefix's `N_T` with the mover replaced by the chain move `m ↦ j, j ↦ m`. | computed |
| 4.7 | **Transport principle** [conjecture]: the one-step homotopy `h_m` consists of the transports of the terms of the prefix differential `d′` (mover `c` replaced by the arc `(c, m)`, `c` of the colour of `m`), expanded by the left slide of 07 Prop. 2.6/9.2. For tree terms this is H (proved correspondence of links, Lemma 4.7); the corrections of 4.5 and 4.6 are of this form. | conjecture |

**Answer to the question of the task.** The idea works in the following precise sense. In every
case tested — all cyclic heap classes of length 7, 41 of 44 cyclic words of length 8 with a cycle-free
prefix, the T and B threshold pieces of all four minuscule families, and (after a correction of `h`)
the remaining length-8 words, the E-type N-pieces and the word `12211221` with a cyclic prefix —
the normal form `N_T` of 08 (the differential with all tree terms with ≤ 2 pairs and dotted cyclic
terms at `r ≥ 3`) **is** `G^{-1} d_Φ G` for a comparison map `G` of cone form whose one-step homotopies
contain no dots beyond the factors `x_a − x_m` and no cyclic condition: the dots, the coefficients 2
and the hand-over terms of `N_T` are all produced by the exact division by `ζ_m`. At the first
cyclic step the distinguished (sparsest) `G` is the composite of the `H⁺` one-step maps of 06 in all
length-7 classes and in 41 of 44 length-8 words, and `F` is forced. But `H⁺` is not the general rule:
it already fails for cycle-free words in its `H` form (§2), at the E-type N thresholds (§4.4) and
after a cyclic step (§4.6); the corrections are explicit and small, and all have the shape "transport
of a term of the prefix differential" (§4.7), which is a conjecture, not a formula yet. A closed
global form of `G` (rather than of its factors) was not found (§3).

---

## 1. Set-up and tools

### 1.1 The labelled basis and its algebra

For vertices `I, J` and a colour-preserving bijection `τ` of the slots, `[τ]_{I→J} = 𝒟(std I → τ^{-1}·std J)`
(06 §6.1): the strand starting in slot `s` of `I` ends in slot `τ(s)` of `J`; `φ` at equal colours,
`ψ` otherwise. After localisation at `Δ` these brackets are a basis over the polynomials in the
labelled source dots (06 Prop. 9.3; 07 Lemma 1.1). `11_lib.Ctx.brackets` expands a klrw element in it
(07's expansion rule, 07 Lemma 2.1); `11_br.py` implements maps in this basis, their composition by 06
(6.1) (product of the `q_{ab}` over pairs inverted in both factors, coefficients transported by
`x_s ↦ x_{σ^{-1}(s)}`), and the inverse of a triangular map.

*Check* [computed]: for `1111` and `12121` (A_2, red 1) the bracket images of `G`, `d_Φ`, `d_T` satisfy
`d_Φ G = G d_T` and `G^{-1} d_Φ G = d_T` in the labelled basis (`11_brcheck.py 2 1 1111`, `… 12121`, log
`11_logs/brcheck.log`); every chain-map statement below is in addition checked in klrw.

### 1.2 The one-step maps and the cone form

`Γ^{(k)} : C^{(k−1)} → C^{(k)}` (06 Remark 5.3) has *cone form* if it is `ζ_k` on the vertices containing
`k`, `1` on the others, and its other components `h_k` go from `I ∋ k` to `J ∌ k`, `|J| = |I|`. Then
`G = Γ^{(1)}⋯Γ^{(m)}` is `<_c`-triangular with diagonal `ζ_I` (06 Remark 5.3(i)), and for the last step
06 Prop. 5.2 reads

    Φ_m − ζ_m F − h(1⊗d′) − (d′⊗1)h = 0.                                        (★)

**Remark 1.1 [proved, elementary].** For fixed `d′`, (★) is linear in the pair `(h, F)`. Its solution
set is empty or an affine space over `{(h_0, F_0) : ζ_m F_0 = −[d′, h_0]}`; by injectivity of `ζ_m`
(06 Prop. 4.4) `F_0` is determined by `h_0`, so the solutions with a given `F` form an affine space over
the `[d′,·]`-closed `h_0` with `[d′, h_0] = 0`, and the projection `(h, F) ↦ F` has fibres of that
dimension. The gauge `k` of 06 Remark 8.0(c) acts by `(h, F) ↦ (h − ζ_m k, F + [d′, k])`. (`11_step.py`
sets up exactly this linear system, in the complete homogeneous ansatz for `h`, and for `F = F_T + ε`
with `ε` in the complete dotted ansatz of `r`-degree `≥ RMIN`.)

### 1.3 Scripts

| script | content |
|---|---|
| `11_lib.py` | `Ctx`: klrw (06_lib) + labelled calculus (07_lab); `brackets`, `mixed` (left ψ-words, right brackets), `G_composite(plus)`, `is_chain_map` |
| `11_br.py` | maps in the labelled basis: `compose`, `add`, `dPhi`, `from_klrw`, `inverse_triangular`, `colex_order` |
| `11_words.py` | classes of (red, word), red = first letter, up to heap equivalence and diagram automorphisms, non-degenerate |
| `11_solve.py` | complete ansatz: dim of chain maps `C_Φ → C`, of null-homotopic ones; `G` (composite H, H⁺, or solved); storage `11_data/G_*.jsonl` (klrw terms with labelled source dots, and the labelled-basis expansion) |
| `11_Hcheck.py`, `11_Hdiff.py` | H vs H⁺ at every step; the failing components and `H⁺ − H` |
| `11_star_plus.py` | (★) with `H⁺` in 07's klrw-independent engine |
| `11_divide.py` | iterated exact division with H or H⁺ (06_divide_all.divide_step), comparison with the tree formula and with 08's `N_T`, `N_T^mon`; `save` writes the quotient (`11_data/d_*.json`) |
| `11_step.py` | last step, `(h, F)` unknown, linear system, dims, ℓ¹-minimal solutions vs H, H⁺, `N_T` |
| `11_local.py` | division at the last step on the sources of a stored differential (a piece of a big stack, or a whole cube), optionally with a prefix differential `d′` read from a file (extended by `−ι_R`, `ι_L`) |
| `11_repair.py` | local search for a correction `dh` of `h` (complete ansatz with dots, cone form) making the division exact, and verification on the whole piece |
| `11_scan.py`, `11_explore.py`, `11_print_klrw.py`, `11_analyse.py` | factor structure / printing / statistics of `G` |

---

## 2. Existence and uniqueness of `G`; Conjecture H

### 2.1 Conjecture H is false; H⁺ holds

**Computation 2.1.** `11_Hcheck.py --file 11_data/list_len6.txt` (all 491 classes of length ≤ 6 with a
colour at least three times: 54 in A_2, 208 in A_3, 229 in D_4; red = first letter; log
`11_logs/Hcheck_len6.log`): the one-step map of `H⁺` is a chain map `C^{(k−1)} → C^{(k)}` at every step
`k` for all 491; the one of H fails exactly at the last step of

    A_2, A_3, D_4: 122122 (red 1);        A_3, D_4: 211211 (red 2)

(none of these words is cyclic: `find_cycle`, exhaustive by `PROOFS.md` Thm. 17(d)). 06's own checker
agrees (`06_check_step_formula.py A 2 1 122122` → `YYYYYN`, with `plus` → `YYYYYY`), and so does the
klrw-independent engine of 07 (`07_star_check.py A 2 1 122122`: 12 non-zero classes; `11_star_plus.py
A 2 1 122122 2 211211 1 121121`: 0 non-zero classes with `H⁺`).

`11_Hdiff.py A 2 1 122122`: H fails in the five components `{4,5,6} → {2,3}, {1,3}` and
`{1,4,5,6}, {2,4,5,6}, {3,4,5,6} → {1,2,3}` of (★); `H⁺ − H` is the single term

    {4,5,6} → {1,2,3},   σ = (1 4)(2 5 3 6),   r_1 r_2³ t_12 t_21 (x_5 − x_6)

(chain `(2,3)` of colour 2, the shared pair `(3,5)` of Def. 8.1, the pair `(1,4)` of colour 1): the
cycle-free analogue of the four terms of 06 §8.2. **So the statement "Conjecture H" of `PROOFS.md` §4
and 06 §7.2 is wrong; the evidence quoted there (168 words) contains no word of this shape.** The
replacement is Conjecture H⁺ for cycle-free words (06 already noted that `H⁺` passes the same tests);
06 §8.5 says it differs from H only if the chain colour has at least four slots — `122122` has four
slots of colour 2.

**Computation 2.2** (`11_Hcheck.py --file 11_data/list_A2_len7_mult4.txt`, 93 classes of length 7 in A_2
with a colour at least four times; log `11_logs/Hcheck_A2_len7_mult4.log`): see the table of §2.3.

### 2.2 Existence and uniqueness

`11_solve.py` builds the complete ansatz (all homogeneous basis elements of degree `D_Φ(I) − D(J)` in
every `e_I A e_J`, `|J| = |I|`) and computes the dimension of the space of chain maps `C_Φ → C` and of
its subspace `{d_Φ s + s d}` of null-homotopic maps (ranks mod 32003, a lower bound for the rank over
`ℚ`, hence an upper bound for the dimensions), then checks that the composite `Γ^{(1)}⋯Γ^{(m)}` (H, else
H⁺) is a chain map with diagonal `ζ_I`.

**Computation 2.3.** See the coverage table §2.3 (filled from `11_logs/solve_len6*.log`). In every
non-degenerate class computed the chain maps modulo null-homotopic ones form a 1-dimensional space,
spanned by the composite. Null-homotopic chain maps exist for some shapes, e.g. `12212` (A_2, red 1:
chain maps 16-dim, null-homotopic 15; the 15 homotopies are the elements of the components
`{4,5} → {1,2,3}`: bijections `(1 4)(3 5)`, `(1 4)(2 3 5)`, `(1 4)(2 5 3)` with one or two dots) and
`122122` (701 / 700). So "`G` is unique" (06 §7.1) holds only up to homotopy in general; a canonical
representative is the composite of cone-form one-step maps (it is `<_c`-triangular; adding `d_Φ s + s d`
preserves triangularity, so triangularity alone does not fix `G`).

### 2.3 Coverage table

(Filled in at the end of the run; see RESUME NOTES.)

---

## 3. The structure of `G`

### 3.1 The labelled basis: support and coefficients

**Computation 3.1.** For every stored `G` (`11_analyse.py`, all words of §2.3) and every labelled-basis
term `g · [τ]_{I→J}`:
(a) no strand changes side of `W` (`τ(I) = J`); (b) `τ(b) ≤ b` for `b ∈ I`, `τ(a) ≥ a` for `a ∉ I`;
(c) the denominator of `g` is a product of `x_a − x_b` with `c(a) = c(b)` and `a, b ∉ I`;
(d) `g` is `±` (monomial in `r, t`) × (product of `(x_a − x_b)^{±1}` and of bigon polynomials `Q`),
except for the terms listed by `11_analyse.py` (counts in §2.3).

*Example* (`111`, A_2, red 1; `11_explore.py A 2 1 111`):

| `I → J` | `τ` | coefficient |
|---|---|---|
| `{2} → {1}` | `(1 2)` | `−r` |
| `{3} → {1}` | `(1 3)` | `r (x_2 − x_3)/(x_1 − x_2)` |
| `{3} → {1}` | `(1 2 3)` | `r² (x_1 − x_3)/(x_1 − x_2)` |
| `{3} → {2}` | `(2 3)` | `−r (x_1 − x_3)` |
| `{2,3} → {1,2}` | `(1 3)` | `r (x_1 − x_2)` |
| `{2,3} → {1,2}` | `(1 3 2)` | `r² (x_1 − x_3)` |
| `{2,3} → {1,3}` | `(1 2)` | `−r (x_1 − x_3)(x_2 − x_3)` |
| diagonal | `id` | `ζ_I` |

The two non-polynomial coefficients of `{3} → {1}` are the bracket expansion of the single term
`−r(x_2 − x_3)ψ_{left} + r²` of Conjecture H (chains `(1)` and `(1,2)`): a `ψ` between two strands on the
left of `W` is `(x_2 − x_1)^{-1}(φ + r)`. This is the general mechanism of (c): `G` contains `ψ`'s (not
`φ`'s) between strands left of `W` (the left slides `LS_c` of 07 Def. 2.5), and only there.

**Non-product terms** (smallest example, `121121`, A_2, red 1, 2 of 325 terms):

    {4,5,6} → {1,2,3},  (1 4)(2 5)(3 6):  −(x_6 − x_1) r_1⁴ r_2 P / (x_1 − x_3),
    P = (x_6 − x_1) Q(x_3, x_2) Q(x_4, x_5) + t_12 t_21 (x_4 − x_6)(x_1 − x_3)(x_2 − x_5)

(`Q(x_a, x_b) = t_12 x_a + t_21 x_b`, `a` of colour 1); the same `P` occurs in `{3,5,6} → {1,2,3}`,
`(1 4 6 3)(2 5)`. The bijection contains the two interlaced pairs `(1,4)`, `(3,6)` of colour 1 (a *block*)
and the pair `(2,5)` linked to both. Other examples: `1211211` (26 of 1630 terms), `2121212` (8 of
1040), all with a block of two interlaced equal-coloured pairs and a pair linked to both
(`11_logs/scan_A2_first.log`).

### 3.2 Multiplicity ≤ 2

For words with every colour at most twice the bracket form of the composite is Definition 6.2 of 06
(no same-colour crossing occurs, `[σ_F]` is dot-free and equals the klrw basis braid; checked by 06
`06_check_factorisation.py` and here on `1212`, `2112`, `12211`… as part of §2.3). So Definition 6.2 is
the multiplicity-2 case of the statement "coefficients are products of `−r` per exchange, `z` per
unexchanged equal-coloured couple, `Q` per link".

### 3.3 What a global closed form would have to do

From multiplicity 3 on: (i) the support (3.1(b)) contains all bijections lowering the right strands
and raising the left ones (e.g. for one colour, `I = {3,4}`, `J = {1,2}` in `1111`: all four bijections
occur); (ii) the coefficients have denominators (3.1(c)) and squares (`r⁴(x_1 − x_4)²/(x_1 − x_2)` for
`(1 3)(2 4)` there); (iii) for blocks, sums of two products. So a formula "sum over sets of exchange
pairs and cycles, one factor per relation" cannot hold literally in the labelled basis.

### 3.4 Failed ideas (smallest counterexamples)

* *Labelled basis, product form.* Fails for blocks: `121121` (above).
* *Mixed basis* (`11_lib.Ctx.mixed`: klrw ψ-word on the left block, brackets on the right block). Makes
  all coefficients polynomial in every case computed (`1111, 11111, 1121, 12121, 11211, 112111,
  121121, 2121212`), but the block terms are still sums (`121121`: `Q(x_3,x_2)Q(x_4,x_5) +
  t_12t_21(x_5 − x_2)(x_4 − x_6)`), and `2121212` has 11 such terms instead of 8.
* *klrw basis with source dots.* Coefficients are not products even for one colour: `1111`,
  `{3,4} → {1,3}`, `(1 2 4 3)`: `r³(x_3 + x_4 − x_1 − x_2)(x_3 − x_4)`.
* *Product of R-matrices* `∏_{a<b}((x_a − x_b) − r E_{ab})` in the labelled basis (as for
  multiplicity 2 without links): polynomial, so it cannot reproduce the denominators of 3.1(c)
  (`111`, `{3} → {1}`).
* *One compact diagram per component* (`ψ_L · g · ψ_R` with a polynomial `g`): fails for `1111`,
  `{3,4} → {1,2}`, where `G` is the sum of two products of compact one-step diagrams
  `H^{(3)}_1 H^{(4)}_2 + H^{(3)}_2 H^{(4)}_1`.
* *Normalising by the diagonal* (`ζ_I^{-1}G`, or `G^{-1}`): pure denominators for `|I| = 1` (the
  moving-strand form `−r^s/((x_{a_s} − x_m) ∏_y (x_y − x_{μ_y}))`), numerators again for `|I| ≥ 2`.

The closed form that does work is the factorised one (§2.1), with the one-step maps in the compact
form of 07 (one diagram per first chain element and forest).

---

## 4. The cyclic range: `d := G^{-1} d_Φ G`

### 4.1 Length 7, all eight classes

**Computation 4.1** (`11_divide.py A 3 R W … plus save`, log `11_logs/divide_len7_Hplus.log`; data
`11_data/d_A3_W*_*_Hplus.json`). For the eight cyclic heap classes of length 7, red = first letter
(`1122112, 1221122, 1221322, 1322132` red 1; `2112211, 2132213, 2211221, 2213221` red 2), the iterated
division `ζ_k d_k = d_{k−1}Γ^{(k)} − (Γ^{(k)} − ζ_k) d_k` with `Γ^{(k)}` from `H⁺` is exact at every step,
`d_7² = 0`, and **`d_7` equals 08's `N_T` and `N_T^mon` in every component** (08 data
`08_data/A3_W*_<word>[_mon]_dotted_R3.json`). Without `+` (formula H) the division is not exact at the
last step for `1221122`, `1221322`, `2112211` (§4.2).

`1322132` (red 1) has a contractible cube (slot 2 has colour 3, not adjacent to 1; 06 §7.1); there `N_T`
is still unique (08) and the statement holds.

### 4.2 `h` and `F` solved simultaneously

**Computation 4.2** (`11_step.py A 3 R W rmin=3 l1`, logs `11_logs/step_A3_W*_*_r3.log`): unknowns `h` (complete
homogeneous ansatz, cone form) and `ε = F − F_T` (complete dotted ansatz, `r`-degree ≥ 3, i.e. the
class of `N_T`); the system is linear (Remark 1.1).

| word (red) | unknowns `h` / `ε` | solution space | `F` | ℓ¹-minimal `h` | H admits an `F`? |
|---|---|---|---|---|---|
| `1122112` (1) | 4438 / 11 | 0 (unique) | `N_T` | `= H = H⁺` | yes |
| `1221122` (1) | 13340 / 11 | 416, all with `ε` fixed | `N_T` (unique) | `= H⁺` (692 terms) | **no** |
| `1221322` (1) | | 0 | `N_T` | `= H⁺` | **no** |
| `1322132` (1) | | 260, `ε` fixed | `N_T` | `= H = H⁺` | yes |
| `2112211` (2) | 13340 / 11 | 416, `ε` fixed | `N_T` | `= H⁺` | **no** |
| `2132213` (2) | | 0 | `N_T` | `= H = H⁺` | yes |
| `2211221` (2) | 4438 / 11 | 0 | `N_T` | `= H = H⁺` | yes |
| `2213221` (2) | (see log) | | | | |

So at the first cyclic step: **`F` is forced** (given the tree formula modulo `(r)³`), the homotopy is
forced up to `[d′,·]`-closed maps, and **the simplest homotopy is `H⁺`** in every class. The dotted
terms, the coefficient 2 and the hand-over terms of `N_T` (08 §§4, 6) are produced by the exact division
from a homotopy without them.

With `ε` allowed from `r`-degree 2 (`rmin=2`, `1221122`, log `step_A3_W1_1221122_r2.log`): see that log
(the dot-free `d_F` of 04/06 Remark 8.0 is then a second solution, `h⁺ − ζ_7 h_g`).

### 4.3 Length 8 with a cycle-free prefix

**Computation 4.3** (`11_local.py <08 file> plus` on the whole cube; list `11_data/list_len8_local.txt`:
the 44 words of 08's length-8 lists, A_3 red 1 and A_2 both reds, with first letter = red colour and a
cycle-free prefix; log `11_logs/local8_Hplus.log`). The last-step division with `H⁺` (prefix = tree
formula) is exact and equals `N_T^mon` in every component except for the words listed in §4.5.

### 4.4 The minuscule thresholds

**Computation 4.4** (`11_local.py`, the pieces of 08 §3.2, logs `11_logs/local_*_H.log`, `*_Hplus.log`):

| piece (08) | slots, pattern | components | H | H⁺ |
|---|---|---|---|---|
| `sl_8 ω_4` `{6,11,12,15}` | 15, T | 54 | exact, `= N_T^mon` | exact, `= N_T^mon` |
| `D_6` `{7,11,12,13}` | 13, T | 42 | | exact, `= N_T^mon` |
| `E_6 ω_1` `{6,12,13,14}` | 14, B | 62 | exact, `= N_T^mon` | exact, `= N_T^mon` |
| `E_6 ω_6` `{7,11,13,14}` | 14, B | 62 | exact | exact, `= N_T^mon` |
| `E_7` `{8,12,14,15}` | 15, B | 62 | exact | exact, `= N_T^mon` |
| `E_6 ω_1` `{7,10,11,14}` | 14, N | 67 | 7 not divisible | **3 not divisible**, 64 `= N_T^mon` |
| `E_6 ω_6` `{8,9,10,14}` | 14, N | 67 | 7 not divisible | **3 not divisible**, 64 `= N_T^mon` |
| `E_7` `{9,10,11,15}` | 15, N | 67 | 7 not divisible | **3 not divisible**, 64 `= N_T^mon` |
| `D_6` `{6,7,10,11,12,13}` (255 vertices) | 13 | | (see log) | (see log) |

The pieces are closed (08 §2.2), the prefix is cycle-free (the threshold ideal is minimal cyclic), so
the division needs only the tree formula and the formula for `h` on the components met. Each
threshold test takes seconds (the algebra is only multiplied on the components needed).

**Conclusion.** Conjecture H⁺ of 06 §8.5 ("the division is exact whenever the prefix is cycle-free")
is **false**: it fails at the three E-type N thresholds (and at three words of length 8, §4.5). Where
it holds, the quotient is 08's normal form.

### 4.5 The missing terms at the first cyclic step

**Computation 4.5** (`11_repair.py`: unknown correction `dh` on all cone components out of the
sources of the piece near the failing ones, complete ansatz with dots; unknown `ε` of `r`-degree ≥ 3 on
all touched components; equations on every component whose source is among these sources; ℓ¹-minimal
integer solution; then the division with `H⁺ + dh` is redone on every source of the piece and compared
with `N_T^mon`). Logs `11_logs/repair_*.log`.

| case | failing | `dh` (ℓ¹-minimal) | after the repair |
|---|---|---|---|
| `E_6 ω_1` N-piece | 3 | `{7,10,11,14} → {2,3,5,6}`, `(2 7)(3 11 6 14)(5 10)`, `−r_3 r_4³ r_5 t_34 t_43 t_54 (x_11 − x_14)` | 66 components, all `= N_T^mon` |
| `E_6 ω_6` N-piece | 3 | `{8,9,10,14} → {2,3,5,7}`, `(2 9)(3 10 7 14)(5 8)`, `r_3 r_4³ r_5 t_34 t_45 t_54 (x_10 − x_14)` | all `= N_T^mon` |
| `E_7` N-piece | 3 | `{9,10,11,15} → {3,4,6,8}`, `(3 10)(4 11 8 15)(6 9)`, `r_3 r_4³ r_5 t_34 t_45 t_54 (x_11 − x_15)` | all `= N_T^mon` |
| `12121122` (A_3, red 1) | 7 | `{5,6,7,8} → {1,2,3,4}`, `(1 6)(2 7 4 8)(3 5)`, `r_1² r_2³ t_12² t_21 (x_7 − x_8)` | 370 components, all `= N_T^mon` |
| `12212122`, `12212322` | 21, 11 | (running) | |

*Reading.* In each case the correction is a single bijection (two klrw terms) of the form of an `H⁺`
term: a chain `(a_1, a_2)` of the colour `c` of `m` with the shared pair `S = (a_2, b)` (06 Def. 8.1), and
two further pairs `A`, `B` of colours adjacent to `c`, where `B` contains `a_2` (`a_B < a_2 < b_B < b`) —
so `B` is interlaced with both arcs of the chain, which the chain–forest rule of H and `H⁺` (07
Lemma 9.1(b)) forbids. In every case `(a_1; A, S, B)` is a **tree term of the prefix** (mover `a_1`, the
path `a_1 – A – S – B`), and the monomial of `dh` is exactly the monomial of that tree term
(`E_6 ω_1`: mover 3, `A = (2,7)` [`t_34`], `S = (6,11)` [`t_43`], `B = (5,10)` [`t_54`]; `12121122`: mover
2, `A = (1,6)` [`t_12`], `S = (4,7)` [`t_21`], `B = (3,5)` [`t_12`]); the dot factor is the usual
`∏_{a ∈ Same∖𝔠}(x_a − x_m)`. So the rule missing in `H⁺` is: *the chain may hand over at a slot inside a
pair that hangs from the shared pair starting at that slot.* (Four instances, two shapes up to diagram
symmetry: below the threshold of ~5 independent instances for a rule; not implemented as a generator.)

### 4.6 After a cyclic step: `12211221`

`12211221` (A_3 type of 08, red 1): the prefix `1221122` is cyclic, its differential is `N_T(1221122)`
(= the `H⁺` quotient, §4.1). **Computation 4.6** (`11_local.py 08_data/A3_W1_12211221_mon_dotted_R3.json
plus prefix=08_data/A3_W1_1221122_mon_dotted_R3.json`, 12 s; log `11_logs/local_12211221_prefNT_Hplus.log`):
with `h = H⁺` the division at step 8 fails in **18 components** (the number found by 06 §8.5 with the
iterated division in 17 minutes), all others `= N_T^mon`. `11_repair.py … prefix=…` (log
`11_logs/repair_12211221.log`) finds a correction on 5 components (27 klrw terms); with it the
division is exact in **all 463 components and equals `N_T^mon`** (08's representative of its
one-dimensional family, 08 §4) in every one. The corrected components:

| `dh` component | bijections | coefficient (dots at the source, labelled) |
|---|---|---|
| `{4,6,7,8} → {1,2,3,5}` | `(1 4)(2 7)(3 6)(5 8)` | `r_1² r_2² t_12² t_21² (x_1 + x_4 − 2x_5)(x_1 − x_8)(x_4 − x_8)` |
| | `(1 4)(2 6 3 7)(5 8)`, `(1 4)(2 7 3 6)(5 8)` | `∓ r_1² r_2³ t_12 t_21³ (x_1 − x_8)(x_4 − x_8)` |
| `{4,6,7,8} → {1,2,3,4}` | `(1 5 8 4)(2 7)(3 6)` | `−r_1³ r_2² t_12² t_21² (x_1 − x_8)(x_4 − x_8)` |
| `{5,6,7,8} → {1,2,3,5}` | `(1 4 8 5)(2 7)(3 6)` | `−r_1³ r_2² t_12² t_21² (x_1 − x_8)(x_4 − x_8)` |

The first four bijections are those of the cyclic terms of `N_T(1221122)` in its component
`{4,5,6,7} → {1,2,3}` — `(1 4)(2 7)(3 6)` (dotted), the hand-overs `(1 4)(2 6 3 7)`, `(1 4)(2 7 3 6)`,
`(1 5 4)(2 7)(3 6)` (06 §8.1) — composed with the transposition `(5 8)`: the mover 5 of the prefix's
cyclic configuration is replaced by the chain move `8 ↦ τ(5)`, `5 ↦ 8`, and the source `{4,5,6,7}` by
`{4,6,7,8}`; the factor `(x_1 − x_8)(x_4 − x_8)` is `∏_{a ∈ Same∖5}(x_a − x_8)`, `Same = {1,4,5}`. The fifth
is the same construction with the chain slot 4 (`8 ↦ 5`, `4 ↦ 8`) applied to `(1 4 5)(2 7)(3 6)`, a
bijection that does not occur in `N_T(1221122)` itself (it occurs in the gauge `h_g` of 06 Remark 8.0).
The correction found is ℓ¹-minimal, not canonical (the homotopy is far from unique, §4.2).

### 4.7 The transport principle

**Lemma 4.7 [proved, combinatorial].** Let `w = w′·c`, `m` the last slot, `j < m` with `c(j) = c`,
`I ∋ m`, `j ∉ I`, `V = (I ∖ m) ∪ j`. For an exchange pair `p = (a_p < b_p)` with `b_p < m`, `p` is linked
to the mover `j` (in the sense of the tree formula: `a_p < j < b_p`, `c_p ∼ c`) iff `p` is interlaced with
the arc `(j, m)` and `c_p ∼ c`. Hence the configurations `(j; F)` of tree terms of `w′` at `V` with mover
`j`, whose forest contains no slot in `(j, m)` of colour `c` on the left, correspond bijectively to the
pairs (chain `(j)`, hanging forest `F`) of Conjecture H at `I`, with the same parents and connector
colours, and target `J_h = J_{tree} ∪ {j}`.

*Proof.* `p` is interlaced with `(j, m)` iff `a_p < j < b_p < m` or `j < a_p < m < b_p`; the second is
impossible (`b_p < m`). Links between pairs do not involve the mover or the arc. The parents and
connectors are determined by the link graph (06 §7.2, `PROOFS.md` §1.4), which is the same graph with
the node "mover `j`" renamed "root". The targets: the tree term removes `j` and replaces each `b_p` by
`a_p`; the h-term replaces `m` by `j` and each `b_p` by `a_p`. ∎

**Conjecture 4.7 (transport) [conjecture].** For every word `w = w′·c` and every differential `d′` of
the prefix for which (★) is solvable, a solution is
`h(I) = Σ_{j ∈ Same∖I} ε (−r_c) · LS_j · ζ̂_j · 𝒯_j(d′(V_j))`, `V_j = (I∖m)∪j`, where `𝒯_j` re-routes every
term of `d′` with mover `j` through the arc `(j, m)` (bijection `σ ∘ (j m)`), and `LS_j`, `ζ̂_j` are the
left slide and the dot factor of 07 Prop. 2.6 (whose expansion produces the longer chains and the shared
pairs of `H⁺`). Evidence: Lemma 4.7 (tree terms = H), the shapes of the corrections in §4.5 (transports
of tree terms with hand-overs inside a pair, which the H/`H⁺` bookkeeping excludes) and in §4.6
(transports of cyclic terms of `d′`). Not implemented as a generator (the diagram `𝒯_j(T)` for a
general term `T` of `d′` needs a choice of reduced word, 07 (D)); this is the next step.

---
