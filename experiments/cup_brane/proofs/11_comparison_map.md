# 11 — The comparison map `G : C_Φ → C` for every word

## RESUME NOTES (keep at the top; updated after every result)

* **Main result (computed):** the **transport formula** (§4.5, `checks/11_transport.py`) for the
  one-step homotopy — the compact diagram `Z_j · LS_j · W_j · β_F` of 07 Prop. 9.2 summed over the tree
  terms of the prefix with mover `j` (forests of the single arc `(j, m)`), with no exclusion of chains —
  is a chain map at every step on all short cycle-free classes run, equals `H⁺` where compared, and at
  the first cyclic step its exact division gives 08's `N_T` in every component, in every case run:
  length 7 (all classes), length 8 (all failing-for-`H⁺` words and others), all eight threshold pieces
  (`sl_8 ω_4`, `D_6`, `E_6 ω_1`, `E_6 ω_6`, `E_7`; T, B and N). `H` and `H⁺` are this formula with some
  hand-overs excluded (Prop. 4.6); **Conjecture H is false** (`122122` and 7 more cycle-free words),
  **`H⁺` is false** for the cycle-free words `1221222`, `1222122` and (as Conjecture H⁺ of 06 §8.5) at
  the E-type N thresholds and six length-8 words; the transport formula holds in all these cases.
* **Finished:** §§0–6 and the appendix; the coverage table §2.3 shows the state at hand-over (the
  complete-ansatz batch had reached 247 of 491 classes, all multiplicity-3 classes of A_2, A_3 and half
  of D_4, plus 13 of A_2 with multiplicity 4). Tools: `11_lib.py`, `11_br.py`, `11_brcheck.py`, `11_words.py`, `11_solve.py`, `11_Hcheck.py`,
  `11_Hdiff.py`, `11_star_plus.py`, `11_divide.py`, `11_step.py`, `11_local.py`, `11_repair.py`,
  `11_transport.py`, `11_transport_cyc.py`, `11_scan.py`, `11_explore.py`, `11_print_klrw.py`,
  `11_analyse.py`, `11_coverage.py`, `11_refresh_doc.py`.
* **Still running in the background at hand-over** (logs in `checks/11_logs/`; nothing else depends
  on them): `solve_len6.log` + `solve_A2_rest.log` (complete ansatz, the remaining higher-multiplicity
  classes; refresh §2.3 with `python3 checks/11_refresh_doc.py`), `solve_len7.log` (`1211211`, `2132132`),
  `transport_check_A2_len7_mult4.log`, `Hcheck_A2_len7_mult4.log`. (Finished: `transport_local8.log` 44/44
  exact `= N_T^mon`; `transport_exact_new.log` 16/16 exact; `transport_check_len6.log` 491/491.)
* **Next:** a rule for the homotopy after a cyclic step (§4.7: transports of the cyclic terms of the
  prefix differential — dot polynomials and one extra component unexplained); a proof of Conjecture T
  with forests (§5, last paragraph); larger thresholds (more vertices of the `E_6`, `E_7`, `D_6` stacks,
  where 08's generator fails) with `11_transport.py local`.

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
| 2.1 | **Conjecture H (06 §7.2, `PROOFS.md` §4) is false**: for the cycle-free word `122122` (A_2, red 1) its one-step map at the last step is not a chain map (5 failing components; also in 07's klrw-independent labelled engine). Among all 491 classes of length ≤ 6 (A_2, A_3, D_4, red = first letter) H fails exactly for `122122` (red 1) and `211211` (red 2) and their copies in A_3, D_4, where `H⁺` (06 Def. 8.1) holds; but among the 91 cycle-free A_2 classes of length ≤ 7 with a colour ≥ 4 times H fails on 8 and **`H⁺` fails on `1221222`, `1222122`**. The transport formula holds on all of them. | computed |
| 2.2 | For cycle-free words the comparison map with `G_∅ = 1` exists and is unique up to null-homotopic maps; it is unique outright except for a few shapes (`12212`: chain maps 16-dim, 15 null-homotopic; `122122`: 701 / 700). The composite `Γ^{(1)}⋯Γ^{(m)}` of the `H⁺` one-step maps is a representative of cone form (triangular for `<_c`, diagonal `ζ_I`). | computed (coverage table §2.3) |
| 3.1 | In the labelled basis of 06 §3 (brackets `[τ]`, dots at the source) every term of `G` has: no strand crossing `W`; right strands move weakly down, left strands weakly up. Coefficients are **not polynomial** from multiplicity 3 on, the denominators being `x_a − x_b` with `a, b` both left of `W` at the source; almost all coefficients are products of linear factors, `Q`'s and parameters; the exceptions (sums of two such products) occur for blocked pairs of equal colour (smallest: `121121`, 2 of 325 terms). | computed |
| 3.2 | No closed "sum over configurations" form of the global `G` was found beyond multiplicity 2; the closed form that works is the factorised one, with the one-step maps given by the transport formula (row 4.5). Failed ideas: §3.4. | — |
| 4.1 | **First cyclic step: `d := G^{-1} d_Φ G` (iterated exact division) with `G` from `H⁺` is polynomial and equals 08's normal form `N_T` (and `N_T^mon`) in every component, for all 8 cyclic classes of length 7** (red = first letter). | computed |
| 4.2 | Last step with `h` and `F` unknown simultaneously, `F ≡ F_T mod (r)³` (a **linear** problem): consistent in all 8 classes; `F` is **unique** (= `N_T`) in all 8; `h` is unique in 5 of 8 and otherwise determined up to `[d′, ·]`-closed maps (416 / 260 dim); the ℓ¹-minimal ("simplest") `h` is exactly `H⁺` in all 8; `H` alone admits no `F` in 3 classes. | computed |
| 4.3 | Length 8, cycle-free prefix (44 word/type cases of 08's lists): `H⁺` division exact and `= N_T^mon` on 35; not exact on `12121122`, `12212122`, `12212322`, `12221122`, `12221322`, `12321322` (A_3; three of them also as A_2 cases). The transport formula: exact and `= N_T^mon` in every component on **all 44**. New cyclic words with cycle-free prefix not in 08's data (16 random words: 4 of A_2 length 9, 4 of A_3 length 8 with reds 2, 3, 8 of D_4 lengths 7–8): transport division exact on every component of every one. | computed |
| 4.4 | Threshold pieces (local division at the last step): `sl_8 ω_4` (15 slots), `D_6` half-spin (13), the B-pieces of `E_6 ω_1`, `E_6 ω_6`, `E_7`: exact, `= N_T^mon` in all components. The N-pieces of `E_6 ω_1`, `E_6 ω_6`, `E_7`: not exact in 3 components each. So **Conjecture H⁺ of 06 §8.5 is false** (first cyclic step, prefix cycle-free). | computed |
| 4.5 | **The transport formula** (§4.5: the one-step homotopy is the compact diagram `Z_j · LS_j · W_j · β_F` of 07 Prop. 9.2 summed over the forests of the *single* arc `(j, m)`, i.e. over the tree terms of the prefix with mover `j`, **with no exclusion of chains**): a chain map at every step for **all 491** classes of length ≤ 6 (A_2, A_3, D_4) and for the minuscule words `A_5 ω_3` (9 strands), `D_5 ω_5` (10 strands); equal to `H⁺` componentwise where compared (except `12121122`, where it differs by exactly the repair term); and it makes the last-step division **exact and equal to `N_T^mon` in every component in all cases where `H⁺` fails** (the 3 E-type N-pieces, the 6 length-8 words), as well as in all cases where `H⁺` works that were rerun. | computed |
| 4.6 | Prop. 4.6 [proved modulo 07's diagram identity (D)]: the transport formula = `H` + the terms with chain hand-overs at the slots excluded by 07 Lemma 9.1(b); these extra terms have the bijections of the shared pairs of `H⁺` and of the missing terms found by a blind ℓ¹-repair at the N-pieces (and on `12121122` transport − `H⁺` is exactly that repair term). | proved (mod (D)) |
| 4.7 | After a cyclic step (`12211221`, prefix `1221122` cyclic, `d′ = N_T(prefix)`): `H⁺` (= transport of the tree terms) fails in 18 components. A correction exists (blind ℓ¹-repair: 5 components) with which the division is exact and `= N_T^mon` in all 463 components; it can be taken to consist of the transports of the 10 cyclic terms of `N_T(prefix)` (coefficients `±1`, dot polynomial modified) plus one further component `{5,6,7,8} → {1,2,3,5}`. No rule yet. | computed |

**Answer to the question of the task.** At the level of the one-step factors of `G` there is a
uniform rule that does not see cycles, and `d := G^{-1} d_Φ G` is then the general formula in every
case tested at the first cyclic step:

> **Conjecture T (transport formula; §4.5).** Let `w = w′·c`, `m` the last slot, `w′` cycle-free. Put
> `h(I) = Σ_{j ∈ Same∖I} Σ_F ε(I;j,F)(−r_c) κ_F · Z_j · LS_j · W_j · β_F`, the sum over the forests `F`
> hanging from the single arc `(j, m)` (equivalently, by Lemma 4.5, over the tree terms of `w′` at
> `(I∖m)∪j` with mover `j`), with the left slide `LS_j`, the dot factors `Z_j` (source) and `W_j`
> (after the slide) and a reduced word `β_F` of the remaining permutation (§4.5). Then
> `Φ_m − (d_T′⊗1)h − h(1⊗d_T′)` is divisible by `ζ_m`; the quotient is the tree formula if `w` is
> cycle-free, and it is 08's normal form `N_T` if `w` is cyclic.

Evidence (all exact): chain map at every step for all short classes checked (§4.5); quotient `= N_T`
(`= N_T^mon`) in every component for the 8 cyclic classes of length 7, all 44 length-8 cases with cycle-free prefix, and the threshold pieces of
`sl_8 ω_4`, `D_6`, `E_6 ω_1`, `E_6 ω_6`, `E_7` (B and N). The formulas H (06 §7.2) and `H⁺` (06 Def. 8.1)
are the special cases of this one rule obtained by excluding chains through certain slots
(Prop. 4.6); both exclusions are wrong in some cases (§2.1, §4.4). So **the dotted terms, the
coefficients 2 and the hand-over terms of `N_T` are produced by exact division from a homotopy
built out of the tree terms of the prefix only** — the cyclic phenomena are invisible at the level of
`G`'s factors at the first cyclic step. After a cyclic step (§4.7) the homotopy also has to transport
the cyclic terms of the prefix differential; that `G^{-1}d_ΦG = N_T` still holds is computed for
`12211221`, but no rule is formulated. For the *global* `G` (rather than its factors) no closed
form was found: in the labelled basis its coefficients are almost always products of linear
factors, but not polynomial and not always products (§3).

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
| `11_transport.py` | the transport formula (Def. 4.5): `check` (chain map at every step), `compare` (vs `H⁺`), `local` (division on a stored differential); `TR_PERTURB` for negative controls |
| `11_transport_cyc.py` | after a cyclic step: transports of the non-tree terms of a stored prefix differential with free coefficients, solved together with `ε` |
| `11_brcheck.py` | check of `11_br.py` |
| `11_coverage.py` | the coverage table of §2.3 from the logs |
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
and 06 §7.2 is wrong; the evidence quoted there (168 words) contains no word of this shape.** A
replacement that holds on all 491 classes is `H⁺` (06 already noted that `H⁺` passes the same tests;
06 §8.5 says it differs from H only if the chain colour has at least four slots — `122122` has four
slots of colour 2); but `H⁺` fails at the first cyclic step (§4.4), and the rule that works in all
cases is the transport formula of §4.5, which equals `H⁺` on these words.

**Computation 2.2** (`11_Hcheck.py --file 11_data/list_A2_len7_mult4.txt`: the 93 classes of length ≤ 7 in
A_2 with a colour at least four times, 91 of them cycle-free; log `11_logs/Hcheck_A2_len7_mult4.log`).
H fails (at the last step, `1221221` at step 6) for the cycle-free words

    122122, 1122122, 1211211, 1212122, 1221212, 1221221, 1221222, 1222122      (A_2, red 1),

and **`H⁺` fails as well for the two cycle-free words `1221222` and `1222122`** (last step). The transport
formula (§4.5) is a chain map at every step for both (`11_transport.py check A 2 1 1221222 1 1222122`:
`YYYYYYY`, `YYYYYYY`); for `1221222` it differs from `H⁺` at the last step by the single term
`{4,6,7} → {1,2,3}`, `(1 4)(2 6 3 5 7)`, `−r_1 r_2⁴ t_12 t_21 (x_6 − x_7)` — the chain `(2,3,5)` with the
shared pair `(3,6)` and the pair `(1,4)`, i.e. a hand-over at the chain slot 5 *inside* the shared pair
`(3,6)`, the second kind of excluded hand-over of Prop. 4.6 (log `11_logs/transport_compare.log`). So
`H⁺` is wrong already for cycle-free words, and the transport formula is the replacement of
Conjecture H there too.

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

State at the time of writing (`python3 11_coverage.py` regenerates it from the logs; the complete-ansatz
batch `11_solve.py` was still running — "pending" = not yet reached; it goes by increasing multiplicity):

| type, max mult | classes | solved | unique outright | dim mod htpy = 1 | composite H ok | composite H+ used | diag zeta | solve timeout | solve pending | H every step | H+ every step | transport every step |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A2 3 | 25 | 25 | 21 | 25 | 25 | 0 | 25 | 0 | 0 | 25 | 25 | 25 |
| A2 4 | 21 | 18 | 17 | 18 | 17 | 1 | 18 | 0 | 3 | 20 | 21 | 21 |
| A2 5 | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 7 | 7 | 7 | 7 |
| A2 6 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 1 |
| A3 3 | 130 | 130 | 116 | 130 | 130 | 0 | 130 | 0 | 0 | 130 | 130 | 130 |
| A3 4 | 62 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 62 | 60 | 62 | 62 |
| A3 5 | 14 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 14 | 14 | 14 | 14 |
| A3 6 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2 | 2 | 2 |
| D4 3 | 151 | 108 | 99 | 108 | 108 | 0 | 108 | 0 | 43 | 151 | 151 | 151 |
| D4 4 | 62 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 62 | 60 | 62 | 62 |
| D4 5 | 14 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 14 | 14 | 14 | 14 |
| D4 6 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 2 | 2 | 2 |
| total | 491 | 281 | 253 | 281 | 280 | 1 | 281 | 0 | 210 | 486 | 491 | 491 |

"unique outright": chain maps 1-dimensional, no null-homotopic ones; "dim mod htpy = 1": chain maps
modulo null-homotopic maps 1-dimensional (every solved class); "composite H ok": the composite of the
H one-step maps is the chain map (`H⁺` used for `122122`); "diag zeta": its diagonal is `±ζ_I`. The last
three columns are the one-step checks of §2.1 and §4.5 (every step a chain map), which need no solver.
Classes with null-homotopic chain maps (chain maps / null-homotopic):

    A2 red 1 121212: 172 / 171
    A2 red 1 122112: 496 / 495
    A2 red 1 12212: 16 / 15
    A2 red 1 122121: 256 / 255
    A2 red 1 122122: 701 / 700
    A3 red 1 121212: 172 / 171
    A3 red 1 122112: 496 / 495
    A3 red 1 12212: 16 / 15
    A3 red 1 122121: 256 / 255
    A3 red 1 122123: 31 / 30
    A3 red 1 122132: 31 / 30
    A3 red 1 123212: 19 / 18
    A3 red 1 123323: 31 / 30
    A3 red 2 21121: 16 / 15
    A3 red 2 211212: 256 / 255
    A3 red 2 211213: 31 / 30
    A3 red 2 211221: 496 / 495
    A3 red 2 211321: 31 / 30
    A3 red 2 212121: 172 / 171
    D4 red 1 121212: 172 / 171
    D4 red 1 122112: 496 / 495
    D4 red 1 12212: 16 / 15
    D4 red 1 122121: 256 / 255
    D4 red 1 122123: 31 / 30
    D4 red 1 122132: 31 / 30
    D4 red 1 123212: 19 / 18
    D4 red 1 123323: 31 / 30
    D4 red 2 21121: 16 / 15

Further: `11_solve.py` on the 7-strand words `1211211` (A_2, red 1) and `2132132` (A_3, red 2), log
`11_logs/solve_len7.log` (running); labelled-basis statistics of all stored maps: `11_analyse.py`, log
`11_logs/analyse.log` (246 words, 36 766 bracket terms: no `W`-crossing, support monotone in every
term, 8 004 non-polynomial coefficients, all denominators between left strands, 36 non-product
terms, all in the block configurations of §3.1 in `121121`, `1211211`, `2121212`).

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

The closed form that does work is the factorised one, `G = Γ^{(1)}⋯Γ^{(m)}`, with the one-step maps
given by the transport formula (§4.5): one compact diagram per tree term of the prefix with a mover of
the colour of the new slot.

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
| `1122112` (1) | 4438 / 11 | 0 (unique) | `N_T` | `= H = H⁺` (297 terms) | yes |
| `1221122` (1) | 13340 / 11 | 416, all with `ε` fixed | `N_T` (unique) | `= H⁺` (692 terms) | **no** |
| `1221322` (1) | 4874 / 9 | 0 | `N_T` | `= H⁺` (590) | **no** |
| `1322132` (1, contractible) | 2628 / 11 | 260, `ε` fixed | `N_T` | `= H = H⁺` (225) | yes |
| `2112211` (2) | 13340 / 11 | 416, `ε` fixed | `N_T` | `= H⁺` (692) | **no** |
| `2132213` (2) | 106 / 9 | 0 | `N_T` | `= H = H⁺` (52) | yes |
| `2211221` (2) | 4438 / 11 | 0 | `N_T` | `= H = H⁺` (297) | yes |
| `2213221` (2) | 336 / 9 | 0 | `N_T` | `= H = H⁺` (66) | yes |

So at the first cyclic step: **`F` is forced** (given the tree formula modulo `(r)³`), the homotopy is
forced up to `[d′,·]`-closed maps, and **the simplest homotopy is `H⁺`** in every class. The dotted
terms, the coefficient 2 and the hand-over terms of `N_T` (08 §§4, 6) are produced by the exact division
from a homotopy without them.

With `ε` allowed from `r`-degree 2 (`rmin=2`, `1221122`, log `step_A3_W1_1221122_r2.log`: 13340 / 79
unknowns): solution space 418, of which 416 with `ε` fixed — the projection to `F` is **2-dimensional**,
the two directions being the dot-free gauge `h_g` of 06 Remark 8.0 (its two components); the dot-free
`d_F` is in this family (`h⁺ − ζ_7 h_g`), and the ℓ¹-minimal solution is still `(H⁺, N_T)`. So with the
`r²`-part free, `G` and `d` are determined up to exactly the gauge of 04/06, and "simplest `G`" selects
`N_T`, not `d_F`. (`H⁺` = the transport formula in all 8 classes: §4.5.)

### 4.3 Length 8 with a cycle-free prefix

**Computation 4.3** (`11_local.py <08 file> plus` on the whole cube; list `11_data/list_len8_local.txt`:
the 44 (word, type, red) cases of 08's length-8 data — A_3 red 1 from `list_ins8.txt`, A_2 both reds —
with first letter = red colour and a cycle-free prefix; log `11_logs/local8_Hplus.log`). The last-step
division with `H⁺` (prefix = tree formula) is exact and equals `N_T^mon` in every component in 35
cases. It is **not exact** for `12121122` (7 components), `12212122` (21), `12212322` (11), `12221122`
(21), `12221322` (11), `12321322` (7) (A_3; `12121122`, `12212122`, `12221122` also as A_2 cases, same
counts); every divisible component equals `N_T^mon`. All six are repaired by the transport formula
(§4.5).

### 4.4 The minuscule thresholds

**Computation 4.4** (`11_local.py`, the pieces of 08 §3.2, logs `11_logs/local_*_H.log`, `*_Hplus.log`):

| piece (08) | slots, pattern | components | H | H⁺ |
|---|---|---|---|---|
| `sl_8 ω_4` `{6,11,12,15}` | 15, T | 54 | exact, `= N_T^mon` | exact, `= N_T^mon` |
| `D_6` `{7,11,12,13}` | 13, T | 42 | exact, `= N_T^mon` | exact, `= N_T^mon` |
| `E_6 ω_1` `{6,12,13,14}` | 14, B | 62 | exact, `= N_T^mon` | exact, `= N_T^mon` |
| `E_6 ω_6` `{7,11,13,14}` | 14, B | 62 | exact | exact, `= N_T^mon` |
| `E_7` `{8,12,14,15}` | 15, B | 62 | exact | exact, `= N_T^mon` |
| `E_6 ω_1` `{7,10,11,14}` | 14, N | 67 | 7 not divisible | **3 not divisible**, 64 `= N_T^mon` |
| `E_6 ω_6` `{8,9,10,14}` | 14, N | 67 | 7 not divisible | **3 not divisible**, 64 `= N_T^mon` |
| `E_7` `{9,10,11,15}` | 15, N | 67 | 7 not divisible | **3 not divisible**, 64 `= N_T^mon` |
| `D_6` `{6,7,10,11,12,13}` (255 vertices, 08's `N_T`, unique) | 13 | 238 | exact, `= N_T` | exact, `= N_T` |

*Remark.* On the 255-vertex `D_6` piece 08's term generator (tree + cyclic elements + rule H) misses one
component ("family 1", 08 §7: a hand-over carrying its own tree pair); the division reproduces it, as
it reproduces all the terms of `N_T` on the length-8 words on which 08's generator fails (51 of 89,
08 §7; here 35 + 9 of the 44 cases with a cycle-free prefix by `H⁺`/transport). So the families that
are hard to describe at the level of `d` need no description at the level of `G`.

The pieces are closed (08 §2.2), the prefix is cycle-free (the threshold ideal is minimal cyclic), so
the division needs only the tree formula and the formula for `h` on the components met. Each
threshold test takes seconds (the algebra is only multiplied on the components needed).

With the transport formula of §4.5 (`11_transport.py local`, log `11_logs/transport_local.log`) all
eight pieces of the table are exact and `= N_T^mon` in every component (the N-pieces: 66 components
each).

**Conclusion.** Conjecture H⁺ of 06 §8.5 ("the division is exact whenever the prefix is cycle-free")
is **false**: it fails at the three E-type N thresholds and at six words of length 8. Where it holds,
the quotient is 08's normal form; where it fails, the transport formula repairs it.

### 4.5 The transport formula

**Definition 4.5 (the transport formula; complete).** Conventions: `PROOFS.md` §1 and README (product
`ab` = first `a`; `ψ_i` = crossing of the strands at positions `i, i+1`; dots are positional at the state
where they are written; `std(I)` = (slots not in `I` decreasing, `W`, slots of `I` increasing)).
Labelled states are tuples of labels; a ψ-word applied to a labelled state moves the labels with the
strands ("the dot of the label `y`" at a state = the dot at the position where `y` stands there).

*Data.* A step `k` (the last slot `m` of `w` for the last step; for `k < m` the slots `> k` are
spectators and everything below is read with `m` replaced by `k`), its colour `c = c(k)`,
`Same = {a < k : c(a) = c}`, and a vertex `I ∋ k` (if `k ∉ I`, `Γ^{(k)}_I = e_I`).

*Diagonal.* `Γ^{(k)}_{I→I} = ζ_k(I) = ∏_{a∈Same} (x_a − x_k) e_I` (dots of the labels at `std I`).

*Off-diagonal.* For every `j ∈ Same ∖ I`:

1. **Left slide.** Let `p` be the position of `j` in `std I` and `n = #{y ∉ I : j < y < k}`. Then the `n`
   positions immediately to the left of `j` are occupied by exactly these slots (the left block is
   decreasing, and the slots `> k` not in `I` are further left). `LS_j = ψ_{p−1} ψ_{p−2} ⋯ ψ_{p−n}` (in this
   order); it moves the strand of `j` past them; call the resulting labelled state `s_1`.
2. **Dots.** `Λ_j = {y ∈ Same : y ∉ I, j < y < k}`. `Z_j = ∏_{a ∈ Same, a ≠ j, a ∉ Λ_j} (x_a − x_k)`, dots of
   the labels at `std I`; `W_j = ∏_{y∈Λ_j} (x_y − x_k)`, dots of the labels at `s_1`.
3. **Forests.** `𝔓 = {(a,b) : a < b < k, c(a) = c(b), a ∉ I, b ∈ I, j ∉ {a,b}}`. A *forest* is a set `F ⊆ 𝔓` of
   pairwise disjoint pairs such that: no pair of colour `c` is interlaced with the arc `(j, k)` (interlaced:
   `a < j < b`, since `b < k`); no two pairs of equal colour are interlaced; the graph on `{root} ⊔ F` with an
   edge root–`p` when `p` is interlaced with `(j,k)` and `c(p) ∼ c`, and an edge `p`–`q` when `p, q` are
   interlaced and `c(p) ∼ c(q)`, is a tree. Root the tree at `root`; the *connector* of a child `p` of `root`
   is `j`; of a child `q` of a pair `p` with `a_p < a_q` it is `b_p`; with `a_q < a_p` it is `a_p`.
   (`F = ∅` is a forest.) Equivalently (Lemma 4.5): the tree terms of the prefix `w_{<k}` at
   `(I∖k)∪j` with mover `j`.
4. **Bijection, target, sign.** `σ = (j k)·∏_{(a,b)∈F}(a b)` (as a map of slots: `k ↦ j`, `j ↦ k`, `a ↔ b`);
   `J = σ(I)` = `I` with `k` replaced by `j` and each `b` by its `a`. `ε = ` sign of the permutation that
   sorts the list `(σ(x))_{x ∈ I, increasing}`. Coefficient
   `κ = ε · (−r_c) · ∏_{q ∈ F} r_{c(q)} t_{c(q), c(x_q)} · (−1)^{[x_q ∈ I]}`, `x_q` the connector of `q`.
5. **Remaining diagram.** `s_2 = σ^{-1}·std J` (at the position of the slot `t` of `std J` put the label
   `σ^{-1}(t)`); `β_F` = the ψ-word of the *leftmost bubble sort* from `s_1` to `s_2` (repeatedly swap the
   leftmost adjacent pair of labels standing in the wrong order relative to `s_2`).

Then `Γ^{(k)}_{I→J} = Σ κ · Z_j · LS_j · W_j · β_F` over the `(j, F)` with this target, and the transport
formula is `h_k(I) = Σ_{j,F} κ Z_j LS_j W_j β_F`, `Γ^{(k)} = (ζ_k, 1, h_k)`. Implementations:
`11_transport.transport_row` (klrw) and, from this text alone, `11_transport_text.py` (07's
klrw-independent labelled engine, its own forest enumeration).

*Reimplementation from this text* (`11_transport_text.py`, klrw-independent: 07's labelled engine over
the fraction field, own forest enumeration, own bubble sort; (★) checked class by class with `F` = the
tree formula; log `11_logs/transport_text.log`): `12121`, `1111`, `122122`, `121121`, `1221222`, `1222122`,
`1211211` (A_2, red 1), `213212`, `2132132` (A_3, red 2), `123131` (A_3, red 1): every class `(I, K, τ)`
vanishes (2 525, 2 600, 2 564 classes for the 7-strand words). This includes the two cycle-free words
where `H⁺` fails.

*Dependence on the reduced word `β_F`.* `β_F` is reduced (every pair of labels is out of order between
`s_1` and `s_2` at most once, and the bubble sort swaps each such pair once). By 06/01 (`PROOFS.md`
Thm 16(a)) the element does not depend on the reduced word if no diagram of the permutation has a bad
triple (two outer black strands of one colour, middle strand of an adjacent colour or `W`); in
general it may. Test: `11_transport.py` with a random reduced word for `β_F`
(`TR_WORD=random`, §4.5 Computation 4.7).

**Lemma 4.5 [proved, combinatorial].** For `j ∈ Same ∖ I` and `V = (I ∖ m) ∪ j`, a pair `p` with `b_p < m`
is interlaced with the arc `(j, m)` iff `a_p < j < b_p`. Hence `F ↦ (j; F)` is a bijection from `𝔉_j(I)`
onto the configurations of tree terms of `w′` at `V` with mover `j` (admissible: no block, tree), with
the same link graph (root ↔ mover), the same parents and connector colours, and target
`J = J_{tree} ∪ {j}`. *Proof.* `p` is interlaced with `(j, m)` iff `a_p < j < b_p < m` or `j < a_p < m < b_p`;
the second is impossible. "Linked to the mover" is `a_p < j < b_p` with `c_p ∼ c`, "blocked by the mover"
is the same with `c_p = c`, which is condition (1) of 06 §7.2 for the arc; links and blocks between
pairs are the same notions in both. The tree term removes `j` and replaces `b_p` by `a_p`; `J` replaces
`m` by `j` and `b_p` by `a_p`. ∎

So the transport formula is literally "every tree term of the prefix with mover `j` of the colour of
`m`, re-routed: the strand of `m` takes the place of the mover on the right, the mover's strand goes to
the far left past everything in `(j, m)`", with the dot factors of `ζ_m`.

**Proposition 4.6 [proved for the coefficient part; uses 07's diagram identity (D) to identify
diagrams].** Write `W_j = W′ · W″` with `W′` over `Λ′_j` (07 Lemma 9.1(b): `Λ_j` minus the slots of `F` and
minus the slots inside a relevant pair `q ∈ F` with `a_q > j`) and `W″` over the excluded slots. Then

    T_{j,F} = (07 Prop. 9.2: the sum of the H-terms h_{𝔠,F} over the chains 𝔠 with c_1 = j compatible with F)
              + Σ_{∅ ≠ Y ⊆ Λ_j ∖ Λ′_j} (−r_c)^{|Y|} · (terms of chain (j) ∪ Y ∪ 𝔠″, 𝔠″ ⊆ Λ′_j).

*Proof.* As in 07 Prop. 2.6: for `y ∈ Λ_j` the factor `(x_y − x_m)` read after `LS_j` equals, by (S) in
the form `ψ·(x_y − x_m)_{after} = (x_y − x_m)_{before} ψ − r` at the letter where `j` passes `y` (the other
letters do not involve the strands `y`, `m`), the factor read before that letter minus `r` times the
word with that letter omitted. Moving the factors of `W″` to the source in this way produces
`Z_j W_forb LS_j W_{Λ′} β_F` — the expression of 07 Prop. 9.2, which is the sum of the compatible H-terms
given (D) — plus, for every non-empty set `Y` of excluded slots, `(−r_c)^{|Y|}` times the same product with
the letters of `Y` omitted, i.e. with chain hand-overs at the slots of `Y`. ∎

The excluded hand-overs are of two kinds: at a slot `y = a_S` that is the left end of a pair `S ∈ F` of
colour `c` — these have the bijections of the **shared pairs of `H⁺`** (06 Def. 8.1: the strand arriving
at `a_S` continues to `b_S`) — and at a slot `y` strictly inside a relevant pair `B ∈ F` with `a_B > j` —
these are **not in `H⁺`**, and they are the terms found missing at the N-pieces (§4.6). So, as far as
the bijections go, H = transport minus both kinds, `H⁺` = transport minus the second kind; that the
coefficients agree as well is computed (transport = `H⁺` componentwise on `122122`, `121121`;
transport = H on every word where no excluded slot occurs is the content of 07 Prop. 9.2 + (D)), not
proved.

**Computation 4.7.**
* `11_transport.py compare` (log `11_logs/transport_compare.log`): the transport formula equals `H⁺` in
  every component of the last step for `122122`, `121121` (A_2) and `1221122` (A_3, cyclic); for
  `12121122` it differs from `H⁺` in exactly **one** component, by exactly the term found by the blind
  ℓ¹-repair of §4.6: `{5,6,7,8} → {1,2,3,4}`, `(1 6)(2 7 4 8)(3 5)`, `r_1² r_2³ t_12² t_21 (x_7 − x_8)`
  (same sign).
* Negative controls (`TR_PERTURB=sign`: forest terms with the opposite sign; `TR_PERTURB=W`: `W_j` read
  at the source, i.e. all hand-overs excluded; log `11_logs/transport_negctrl.log`): `12121` `YYYNN`,
  `121121` `YYYYNN` / `YYYNYN`, `1111` `YYNN`, `122122` `YYYYNN`; on the `E_6 ω_1` N-piece 83 components
  not divisible.
* `11_transport.py check` (chain map `C^{(k−1)} → C^{(k)}` at every step `k`, i.e. `d_Φ G = G d_T` for the
  composite — the decisive test that needs no solver): **all 491 classes** of length ≤ 6, every step
  (log `11_logs/transport_check_len6.log`), the minuscule words `A_5 ω_3 = 321432543` (9 strands,
  red 3) and `D_5 ω_5 = 5321432534` (10 strands, red 5), every step (log
  `11_logs/transport_check_minuscule.log`), and the A_2 words with a colour ≥ 4 times up to length 7
  (log `11_logs/transport_check_A2_len7_mult4.log`).
* `11_transport.py local` (logs `11_logs/transport_local.log`, `transport_local8.log`): the last-step
  division with the transport formula is exact and equals `N_T^mon` in **every** component for the
  three E-type N-pieces (66 components each), the three B-pieces (62 each), `sl_8 ω_4` (54), `D_6`
  (42), the six length-8 words where `H⁺` fails (`12121122`: 370, `12212122`: 386, `12212322`: 360,
  `12221122`: 450, `12221322`: 424, `12321322`: 352 components), all eight cyclic classes of length 7
  (red = first letter; `N_T` of 08 in every component), and the other length-8 cases (log
  `transport_local8.log`, counts in §0).
* `11_transport.py exact` (no reference differential: every component `I → K`, `m ∈ I ∌ K`, of the last
  step must be divisible; by 06 Prop. 5.2 this alone gives a differential of the cube of `w`): new cyclic
  words with a cycle-free prefix, chosen at random (`11_data/list_newcyclic.txt`: A_2 length 9, A_3
  length 8 with reds 2, 3, D_4 lengths 7, 8), log `11_logs/transport_exact_new.log`: **all 16 words exact
  in every component** (e.g. `212212122`, A_2 red 2: 1098 components; `121212112`: 1300; `23221322`, A_3
  red 2: 432; `31221332`, D_4 red 3: 440).

### 4.6 Independent confirmation: blind repair

Before the transport formula was written, the missing terms were found blindly (`11_repair.py`:
unknown correction `dh` on all cone components out of the sources of the piece, complete homogeneous
ansatz with dots; unknown `ε` of `r`-degree ≥ 3; equations on every component whose source is among
these sources; ℓ¹-minimal integer solution; then the division with `H⁺ + dh` is redone on every source
and compared with `N_T^mon`; logs `11_logs/repair_*.log`):

| case | failing with `H⁺` | `dh` (ℓ¹-minimal) | after the repair |
|---|---|---|---|
| `E_6 ω_1` N-piece | 3 | `{7,10,11,14} → {2,3,5,6}`, `(2 7)(3 11 6 14)(5 10)`, `−r_3 r_4³ r_5 t_34 t_43 t_54 (x_11 − x_14)` | 66 components `= N_T^mon` |
| `E_6 ω_6` N-piece | 3 | `{8,9,10,14} → {2,3,5,7}`, `(2 9)(3 10 7 14)(5 8)`, `r_3 r_4³ r_5 t_34 t_45 t_54 (x_10 − x_14)` | all `= N_T^mon` |
| `E_7` N-piece | 3 | `{9,10,11,15} → {3,4,6,8}`, `(3 10)(4 11 8 15)(6 9)`, `r_3 r_4³ r_5 t_34 t_45 t_54 (x_11 − x_15)` | all `= N_T^mon` |
| `12121122` (A_3, red 1) | 7 | `{5,6,7,8} → {1,2,3,4}`, `(1 6)(2 7 4 8)(3 5)`, `r_1² r_2³ t_12² t_21 (x_7 − x_8)` | 370 `= N_T^mon` |

(The dots are written in labelled source dots; the scripts print klrw positional names.) In each case
the correction is one bijection: a chain `(a_1, a_2)` with the shared pair `S = (a_2, b)`, a pair `A`
linked to `S` and to the arc, and a pair `B` with `a_B < a_2 < b_B < b` linked to `S` — the hand-over at a
slot inside `B` of Prop. 4.6. `(a_1; A, S, B)` is a tree term of the prefix (the path `a_1 – A – S – B`),
and the monomial of `dh` is exactly its monomial (`E_6 ω_1`: mover 3, `A = (2,7)` [`t_34`], `S = (6,11)`
[`t_43`], `B = (5,10)` [`t_54`]; `12121122`: mover 2, `A = (1,6)` [`t_12`], `S = (4,7)` [`t_21`], `B = (3,5)`
[`t_12`]). This is how the transport formula was found; the formula itself then needs no search.

### 4.7 After a cyclic step: `12211221`

`12211221` (A_3 type of 08, red 1): the prefix `1221122` is cyclic, and its differential is
`N_T(1221122)` (= the `H⁺` quotient, §4.1). **Computation 4.8** (`11_local.py
08_data/A3_W1_12211221_mon_dotted_R3.json plus prefix=08_data/A3_W1_1221122_mon_dotted_R3.json`, 12 s;
log `11_logs/local_12211221_prefNT_Hplus.log`; the prefix differential is extended by `−ι_R`, `ι_L`):
with `h = H⁺` (= transport of the tree terms of the prefix) the division at step 8 fails in **18
components** (06 §8.5 found the same number by iterated division in 17 minutes); all divisible
components equal `N_T^mon`.

(a) Blind repair (`11_repair.py … prefix=…`, log `11_logs/repair_12211221.log`): a correction on 5
components (27 klrw terms) exists; with it the division is exact in **all 463 components and equals
`N_T^mon`** (08's representative of its one-dimensional family, 08 §4):

| `dh` component | bijections | coefficient (labelled source dots) |
|---|---|---|
| `{4,6,7,8} → {1,2,3,5}` | `(1 4)(2 7)(3 6)(5 8)` | `r_1² r_2² t_12² t_21² (x_1 + x_4 − 2x_5)(x_1 − x_8)(x_4 − x_8)` |
| | `(1 4)(2 6 3 7)(5 8)`, `(1 4)(2 7 3 6)(5 8)` | `∓ r_1² r_2³ t_12 t_21³ (x_1 − x_8)(x_4 − x_8)` |
| `{4,6,7,8} → {1,2,3,4}` | `(1 5 8 4)(2 7)(3 6)` | `−r_1³ r_2² t_12² t_21² (x_1 − x_8)(x_4 − x_8)` |
| `{5,6,7,8} → {1,2,3,5}` | `(1 4 8 5)(2 7)(3 6)` | `−r_1³ r_2² t_12² t_21² (x_1 − x_8)(x_4 − x_8)` |

The first four are the bijections of the cyclic terms of `N_T(1221122)` (component `{4,5,6,7} → {1,2,3}`:
`(1 4)(2 7)(3 6)` dotted, `(1 4)(2 6 3 7)`, `(1 4)(2 7 3 6)`, `(1 5 4)(2 7)(3 6)`, 06 §8.1) re-routed as in
Definition 4.5 (`σ ∘ (5 8)`; source `{4,5,6,7}` ↦ `{4,6,7,8}`); the factor `(x_1 − x_8)(x_4 − x_8)` is
`∏_{a∈Same∖5}(x_a − x_8)`.

(b) Transport of the cyclic terms (`11_transport_cyc.py`, logs `11_logs/transport_cyc_12211221*.log`):
with `h` = transport of the tree terms + `Σ λ_T` (transport of the 10 non-tree basis terms `T` of
`N_T(1221122)`, mover dots on the label `j` [A] or `m` [B], all dots at the source) and `ε` free, the
system is **not** solvable (rank defect 1); adding the complete ansatz on the one component
`{5,6,7,8} → {1,2,3,5}` makes it solvable, with `λ_T = ±1` on the transports of all four bijections of
the cyclic component (variant A; the three monomials of the dotted term get `+1, +1, −1`, i.e. the dot
polynomial is changed) and 4 terms in the extra component; the division is then exact and `= N_T^mon`
in all 463 components. So after a cyclic step the homotopy contains the transports of the cyclic terms
of the prefix differential, but neither their dot polynomials nor the extra component are explained by
a rule yet. (The extra component carries the bijection `(1 4 8 5)(2 7)(3 6)` = the re-routing, through
the chain slot 4, of `(1 4 5)(2 7)(3 6)` — a bijection of the gauge `h_g` between `d_X = N_T` and the
dot-free `d_F` of 06 Remark 8.0. With the dot-free `d_F(1221122)` (`08_data/A3_W1_1221122.json`) as
prefix differential instead, the transports of its 12 extra terms alone again leave a rank defect 1
(with `ε` restricted to `r`-degree ≥ 3, so this is inconclusive).) The dot pattern of the λ's — the
`t_12`-part of the dotted cyclic term of `N_T` transported with the sign of the mover's dot reversed,
`(x_1 + x_4 − 2x_5)` instead of `(x_1 + x_4 + 2x_5)`, its `t_21`-part dropped — is recorded for a
successor.

---
## 5. Proofs

What is proved here is small; the computations of §§2–4 are the content.

**Remark 1.1** (linearity of (★) in `(h, F)`, the affine structure of the solution set, the gauge action)
[proved, §1.2].

**Lemma 4.5** (forests of the single arc `(j, m)` = tree terms of the prefix with mover `j`) [proved, §4.5].

**Proposition 4.6** (transport = compatible H-terms + hand-overs at the excluded slots) [proved for the
coefficients by the multilinear expansion of 07 Prop. 2.6; the identification of the first part with the
H-terms uses 07's diagram identity (D), verified there on 8 words, not proved].

**Proposition 5.1 [proved].** Let `I ∋ m` be a vertex such that `𝔉_j(I) = {∅}` for every `j ∈ Same ∖ I`
(no forest hangs from any arc `(j, m)`). Then the transport row at `I` equals the row of Conjecture H at
`I` (= `Σ_j H_j(I)` of 07 (2.1)).

*Proof.* For `F = ∅` the remaining permutation after `LS_j` moves only the strand of `m`, from `+m` to the
position of `+j`, past the right slots in `(j, m)`; a reduced word of it is unique (a single moving strand,
`PROOFS.md` Lemma 1 / 01 Lemma C.1), so `β_∅ = Seg_0^j` of 07 Def. 2.5. The factors of `Z_j` are
`x_s − x_m` with `s ∈ I` or `s < j`: the strand of `s` is not moved by `LS_j` (`LS_j` moves the strand of `j`
leftwards past the left strands of slots in `(j, m)`), and `m` is on the right; dots on strands not
involved in a crossing commute with it (R1, R2), also for crossings of equal colour (06 Lemma 1.1:
`ψ_i f = f ψ_i` if `f` does not involve `x_i, x_{i+1}`). So `Z_j` may be read after `LS_j`, and
`Z_j · LS_j · W_j = LS_j · ζ̂_j` with `ζ̂_j = ∏_{s∈Same∖j}(x_s − x_m)` read after `LS_j`. Hence
`T_{j,∅} = ε(I;j)(−r_c) LS_j ζ̂_j Seg_0^j = H_j(I)`, and `Σ_j H_j(I)` is the chain part of `h` by 07
Prop. 2.6; there is no forest part by hypothesis. ∎

**Corollary 5.2 [proved].** The transport formula satisfies (★) (with `F` the tree formula) for
`w = c^{N+1}` (any `N`, type, red colour) and for the words of 07 Theorem H1 (one colour `c` repeated,
every other colour at most once, condition (NN)).

*Proof.* In both cases no forest hangs from an arc `(j, m)`: a pair needs two slots of one colour, so
it has colour `c`; a pair of colour `c` is never linked to an arc of colour `c` or to another pair of
colour `c` (links need adjacent colours), so it cannot be in a tree hanging from the root. By Prop. 5.1
the transport formula is the formula of Conjecture H, and (★) holds by 07 Theorems H1a, H1 (proved
there; 07 is not refereed). ∎

*Not proved.* Conjecture T for words with forests; in particular the step from 07's Theorem H1 to
words in which an adjacent colour occurs twice (where 07 already stopped, its §7) — and the examples
`122122`, `12121122`, the E-type N thresholds show that exactly there the bookkeeping of H/`H⁺` breaks
down, while the transport formula, which needs no bookkeeping of chains, works. A proof along the lines
of 07 would have to handle the compact diagrams `Z_j LS_j W_j β_F` with forests directly — which is
what Prop. 4.6 suggests: prove (★) for the transport formula *without* ever expanding the left slide.

---

## 6. Status

### Proved
* Remark 1.1, Lemma 4.5, Proposition 5.1, Corollary 5.2 (relative to 07 Theorems H1a, H1, which are
  proved in 07 but not refereed); Proposition 4.6 for the coefficients (the diagram part modulo 07 (D)).

### Computed (exact; `klrw` unless stated)
* **Conjecture H is false** (`122122` red 1, `211211` red 2; cycle-free), confirmed in 07's klrw-independent
  engine; `H⁺` holds at every step on all 491 classes of length ≤ 6 (§2.1).
* Existence of `G` (cone form) for all words of §2.3; chain maps `C_Φ → C` modulo null-homotopic ones
  1-dimensional in every non-degenerate class computed; null-homotopic maps exist for some shapes (§2.2).
* Labelled-basis structure of `G` (§3.1): support, denominators only between left strands, product
  form except for blocks; the failed global forms of §3.4.
* Cyclic, first step: `G^{-1}d_ΦG = N_T` for all 8 classes of length 7 (with `H⁺` by iterated division, and with the transport formula at the last step); `F` forced
  and the ℓ¹-minimal `h` = `H⁺` in the simultaneous linear problem (§4.2); length 8: `H⁺` on 35 of 44 cases,
  the transport formula on all 44 (and exactness on 16 new random cyclic words) (§4.3, §4.5); threshold pieces of `sl_8 ω_4`, `D_6`, `E_6 ω_1`,
  `E_6 ω_6`, `E_7` (T, B, N): `H⁺` fails on the three N-pieces, the transport formula gives `N_T^mon` on
  all eight (§4.4, §4.5).
* After a cyclic step (`12211221`): a correction of the homotopy exists with which `G^{-1}d_ΦG = N_T^mon`
  on the whole cube; it can be built from the transports of the cyclic terms of the prefix's `N_T` plus
  one component (§4.7).

### Conjectured
* **Conjecture T** (transport formula, §0/§4.5) for every word with a cycle-free prefix, and hence
  (Prop. 5.2 of 06 and induction) **C1′** for cycle-free words (the transport formula replaces Conjecture H
  in 06 Theorem 13(e)); in the cyclic case its quotient is 08's `N_T`.
* After a cyclic step the homotopy is the transport of the whole prefix differential (§4.7): computed on
  one word only, and the dot polynomials and one component are not explained — no rule.

### Failed attempts (smallest counterexamples)
* Conjecture H: `122122` (A_2, red 1), last step, 5 components (§2.1).
* `H⁺` for cycle-free words: `1221222`, `1222122` (A_2, red 1), last step (§2.1, Computation 2.2).
* Conjecture H⁺ of 06 §8.5: the E-type N thresholds (`E_6 ω_1` 14 slots, piece `{7,10,11,14}`, 3
  components) and `12121122` (A_3/A_2, red 1, 7 components) (§4.4, §4.3).
* Naive transport of the cyclic terms of the prefix after a cyclic step (`12211221`): rank defect 1
  (§4.7(b)).
* Global closed forms of `G` (§3.4): labelled-basis product form (fails for blocks, `121121`); mixed
  basis (polynomial but not product form, `121121`); klrw basis (not product form already for `1111`);
  R-matrix products (no denominators, `111`); one compact diagram per component (`1111`); normalising by the
  diagonal (`|I| ≥ 2`).
* "`G` is unique" (06 §7.1): only up to null-homotopic maps (`12212`: 16 / 15; `122122`: 701 / 700).

### Corrections to other files (prominent)
* `PROOFS.md` §4 / 06 §7.2 **Conjecture H is false** (`122122`); 06's statement that H holds on all 168
  cycle-free words tested is correct for those words, but the conjecture should be replaced by Conjecture
  T (or at least by `H⁺` for cycle-free words — which is in turn not the right rule at the first cyclic
  step).
* 06 §8.5 **Conjecture H⁺ is false** (E-type N thresholds, six length-8 words), and `H⁺` is not even
  a chain map for the cycle-free words `1221222`, `1222122` (A_2, red 1).
* 06 §7.1 "`G` is unique": up to homotopy only, in general.

---

## Appendix: data

* `11_data/G_<T><n>_W<red>_<word>.jsonl` (from `11_solve.py`): header (uniqueness data), then one record
  per component `I → J`: the klrw basis terms (bijection, word, coefficient in the labelled source dots)
  and the labelled-basis expansion (bijection `τ`, cycles, coefficient factored, polynomial or not).
* `11_data/d_A3_W*_<word>_Hplus.json`: the quotient differentials of §4.1 (08's json format).
* `11_data/list_len6*.txt`, `list_A2_len7_mult4.txt`, `list_len8_local.txt`: the word lists.
* Logs: `11_logs/*.log` as cited.
